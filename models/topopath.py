"""
models/topopath.py
==================
TopoPath – full pipeline integration.

Forward pass:
  1. MultiAgentFM        → embeddings, binary logits per structure
  2. EvidentialHead      → alpha, vacuity per structure
  3. DomainHead          → Mahalanobis score per structure
  4. TopoHead            → topo confidence per structure
  5. EvidentialGating    → gated multi-class prediction
  6. (at test time only) → topological repair via APF+BiRRT

Training vs. test-time behaviour:
  - Training:  forward() returns raw logits + head outputs for loss computation.
  - Test-time: predict() runs the full pipeline including topology repair.
                No gradient is computed, no weight update occurs.
"""

from __future__ import annotations
from typing import Optional, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .foundation_models import MultiAgentFM
from .evidential_head    import EvidentialHead
from .domain_head        import DomainHead
from .topo_head          import TopoHead, TopoTeacher
from .gating             import EvidentialGating


STRUCTURE_NAMES = ["LV", "MYO", "RV"]
STRUCTURE_IDX   = {"LV": 1, "MYO": 2, "RV": 3}

# Anatomically correct Betti targets
BETTI_TARGETS = {
    "LV":  (1, 1),   # one connected region, one hole (inner boundary)
    "MYO": (1, 1),   # connected ring, one hole
    "RV":  (1, 0),   # connected crescent (no hole expected)
}


class TopoPath(nn.Module):
    """
    Full TopoPath model.

    Parameters
    ----------
    sam_ckpt     : path to SAM-Med2D checkpoint (or None for fallback)
    image_size   : spatial resolution (square)
    num_classes  : 4  (BG + LV + MYO + RV)
    ev_K         : number of Evidential categories
    ev_hidden    : evidential head hidden dim
    topo_hidden  : topo head hidden dim
    temperature  : gating softmax temperature
    vacuity_thr  : hard vacuity gate threshold
    """

    def __init__(
        self,
        sam_ckpt:     Optional[str] = None,
        image_size:   int           = 256,
        num_classes:  int           = 4,
        ev_K:         int           = 4,
        ev_hidden:    int           = 128,
        topo_hidden:  int           = 64,
        temperature:  float         = 1.0,
        vacuity_thr:  float         = 0.7,
    ):
        super().__init__()
        self.image_size  = image_size
        self.num_classes = num_classes

        # ── Block 1: Multi-agent frozen FMs ───────────────────────
        self.fm = MultiAgentFM(ckpt_path=sam_ckpt, image_size=image_size)
        emb_dim = self.fm.get_embedding_dim()

        # ── Block 2: PEFT Heads (one set per structure) ───────────
        self.ev_heads     = nn.ModuleDict()
        self.domain_heads = nn.ModuleDict()
        self.topo_heads   = nn.ModuleDict()

        for name in STRUCTURE_NAMES:
            self.ev_heads[name]     = EvidentialHead(
                in_dim=emb_dim, K=ev_K, hidden_dim=ev_hidden, target_size=image_size
            )
            self.domain_heads[name] = DomainHead(
                embedding_dim=emb_dim, num_classes=num_classes
            )
            self.topo_heads[name]   = TopoHead(
                in_dim=emb_dim, hidden_dim=topo_hidden, target_size=image_size
            )

        # ── Block 3: Gating ───────────────────────────────────────
        self.gating = EvidentialGating(
            temperature=temperature,
            vacuity_threshold=vacuity_thr,
        )

        # Topo teacher for generating soft labels during training
        self.topo_teacher = TopoTeacher()

        # Topology engine config (populated from yaml at runtime)
        self._topo_cfg: Dict = {}

    # ── Training forward ──────────────────────────────────────────

    def forward(
        self,
        x:     torch.Tensor,          # [B, 1, H, W]
        mask:  Optional[torch.Tensor] = None,   # [B, H, W] int64 GT (for teacher)
        epoch: int = 1,
        total_epochs: int = 50,
    ) -> Dict[str, torch.Tensor]:
        """
        Returns dict with all intermediate outputs needed for loss computation.
        """
        # Step 1: FM embeddings + binary logits
        embeddings, logits = self.fm(x)

        outputs = {
            "embeddings": embeddings,
            "logits":     logits,
        }

        # Step 2+3+4: Heads
        for name in STRUCTURE_NAMES:
            emb = embeddings[name]

            alpha, vacuity = self.ev_heads[name](emb)
            domain_score   = self.domain_heads[name](
                emb, class_idx=STRUCTURE_IDX[name], target_size=self.image_size
            )
            topo_score     = self.topo_heads[name](emb)

            outputs[f"alpha_{name}"]    = alpha
            outputs[f"vacuity_{name}"]  = vacuity
            outputs[f"domain_{name}"]   = domain_score
            outputs[f"topo_{name}"]     = topo_score

            # Teacher soft labels for topo distillation
            if mask is not None:
                with torch.no_grad():
                    soft_lbl = self.topo_teacher(mask, STRUCTURE_IDX[name])
                outputs[f"topo_soft_label_{name}"] = soft_lbl

        # Step 5: Gating
        probs = {n: torch.sigmoid(logits[n]) for n in STRUCTURE_NAMES}
        vacuities    = {n: outputs[f"vacuity_{n}"] for n in STRUCTURE_NAMES}
        mah_scores   = {n: outputs[f"domain_{n}"]  for n in STRUCTURE_NAMES}
        topo_scores  = {n: outputs[f"topo_{n}"]    for n in STRUCTURE_NAMES}

        pred_class, final_prob, gate_weights = self.gating(
            probs, vacuities, mah_scores, topo_scores
        )
        outputs["pred_class"]   = pred_class    # [B, H, W]
        outputs["final_prob"]   = final_prob    # [B, 4, H, W]
        outputs["gate_weights"] = gate_weights

        return outputs

    # ── Test-time prediction (full pipeline, no gradients) ────────

    @torch.no_grad()
    def predict(
        self,
        x:               torch.Tensor,          # [B, 1, H, W]
        apply_topo_repair: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Full gradient-free inference.
        Returns:
          pred_raw      [B, H, W]  – before topology repair
          pred_repaired [B, H, W]  – after topology repair
          final_prob    [B, 4, H, W]
          vacuity_*     [B, 1, H, W]  for each structure
        """
        self.eval()
        outputs = self.forward(x)

        pred_raw  = outputs["pred_class"].clone()
        pred_repr = pred_raw.cpu().numpy().copy()

        if apply_topo_repair:
            B = x.shape[0]
            for b in range(B):
                for name in STRUCTURE_NAMES:
                    c_idx     = STRUCTURE_IDX[name]
                    binary    = (pred_repr[b] == c_idx).astype(np.uint8)
                    vac_map   = outputs[f"vacuity_{name}"][b, 0].cpu().numpy()
                    b0t, b1t  = BETTI_TARGETS[name]

                    from topology.betti import compute_betti
                    b0, b1 = compute_betti(binary)
                    needs_repair = (b0 != b0t) or (b1 != b1t)

                    if needs_repair:
                        from topology.apf_birrt import repair_structure
                        repaired = repair_structure(
                            binary, vac_map,
                            target_betti=(b0t, b1t),
                            cfg=self._topo_cfg,
                        )
                        # Write repaired pixels back (only add, never remove BG)
                        newly_added = repaired & (pred_repr[b] == 0)   # was BG
                        pred_repr[b][newly_added == 1] = c_idx

        outputs["pred_repaired"] = torch.from_numpy(pred_repr).to(x.device)
        return outputs

    def set_topo_config(self, cfg: Dict):
        """Inject topology engine config from config.yaml."""
        self._topo_cfg = cfg

    def fit_domain_heads(
        self,
        embedding_batches: Dict[str, list],
        mask_batches: list,
    ):
        """Fit Mahalanobis statistics after phase-1 training."""
        for name in STRUCTURE_NAMES:
            self.domain_heads[name].fit(embedding_batches[name], mask_batches)
        print("[TopoPath] Domain heads fitted ✓")
