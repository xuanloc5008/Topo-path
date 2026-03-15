"""
models/gating.py  (v2 – dimension-safe)
Cross-Model Evidential Gating. All inputs [B,1,H,W]. Output [B,H,W].
"""
from __future__ import annotations
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

STRUCTURE_NAMES = ["LV", "MYO", "RV"]


class EvidentialGating(nn.Module):
    def __init__(self, temperature: float = 1.0, vacuity_threshold: float = 0.7):
        super().__init__()
        self.temperature       = temperature
        self.vacuity_threshold = vacuity_threshold

    @torch.no_grad()
    def forward(
        self,
        probs:       Dict[str, torch.Tensor],  # {name: [B,1,H,W]}
        vacuity:     Dict[str, torch.Tensor],  # {name: [B,1,H,W]}
        mah_scores:  Dict[str, torch.Tensor],  # {name: [B,1,H,W]}
        topo_scores: Dict[str, torch.Tensor],  # {name: [B,1,H,W]}
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:

        # Get reference shape from first prob map
        ref = next(iter(probs.values()))
        B, _, H, W = ref.shape
        device = ref.device

        # ── Compute W_c for each structure ─────────────────────────
        # All tensors must be [B,1,H,W] — enforce with view
        def to_bhw1(t):
            # Accept [B,1,H,W], [B,H,W], or [B,K,H,W] (take max)
            if t.dim() == 3:
                return t.unsqueeze(1)
            if t.dim() == 4 and t.shape[1] == 1:
                return t
            if t.dim() == 4 and t.shape[1] > 1:
                return t.max(dim=1, keepdim=True).values
            return t.view(B, 1, H, W)

        W_maps = []  # will hold [B,1,H,W] tensors for BG + LV + MYO + RV

        # Background: 1 - max structure probability
        struct_stack = torch.cat([
            to_bhw1(probs[n]) for n in STRUCTURE_NAMES
        ], dim=1)  # [B,3,H,W]
        bg_weight = 1.0 - struct_stack.max(dim=1, keepdim=True).values  # [B,1,H,W]
        W_maps.append(bg_weight)

        gate_weights = {}
        for name in STRUCTURE_NAMES:
            y_hat  = to_bhw1(probs[name])        # [B,1,H,W]
            u_c    = to_bhw1(vacuity[name])       # [B,1,H,W]
            s_mah  = to_bhw1(mah_scores[name])    # [B,1,H,W]
            t_bar  = to_bhw1(topo_scores[name])   # [B,1,H,W]

            # Hard gate: collapse to 0 if vacuity above threshold
            u_gate = (u_c < self.vacuity_threshold).float()

            W_c = y_hat * s_mah * (1.0 - u_c) * t_bar * u_gate  # [B,1,H,W]
            gate_weights[name] = W_c
            W_maps.append(W_c)

        # Stack → [B,4,H,W] (BG, LV, MYO, RV)
        W_stack  = torch.cat(W_maps, dim=1)                    # [B,4,H,W]
        W_sum    = W_stack.sum(dim=1, keepdim=True).clamp(min=1e-6)
        final_prob = W_stack / W_sum                           # [B,4,H,W]

        if self.temperature != 1.0:
            final_prob = F.softmax(
                torch.log(final_prob.clamp(min=1e-9)) / self.temperature, dim=1
            )

        pred_class = final_prob.argmax(dim=1)   # [B,H,W]
        return pred_class, final_prob, gate_weights
