"""
training/losses.py
==================
Combined loss for TopoPath training.

L_total = w_dice  * L_Dice
        + w_ce    * L_CE
        + w_ev    * L_Evidential
        + w_topo  * L_TopoDistill
        + w_cont  * L_Contrastive
"""

from __future__ import annotations
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.evidential_head import evidential_loss
from models.topo_head       import topo_distillation_loss


STRUCTURE_NAMES = ["LV", "MYO", "RV"]
STRUCTURE_IDX   = {"LV": 1, "MYO": 2, "RV": 3}
NUM_CLASSES     = 4


# ────────────────────────────────────────────────────────────────────
# Dice Loss
# ────────────────────────────────────────────────────────────────────

def soft_dice_loss(
    prob:       torch.Tensor,   # [B, C, H, W] softmax prob
    target:     torch.Tensor,   # [B, H, W]    int64
    smooth:     float = 1e-5,
    ignore_idx: int   = -1,
) -> torch.Tensor:
    """Multi-class soft Dice loss (macro average across classes)."""
    C = prob.shape[1]
    target_oh = F.one_hot(target, num_classes=C).permute(0, 3, 1, 2).float()  # [B,C,H,W]

    dice_per_class = []
    for c in range(1, C):   # skip background
        p = prob[:, c]                # [B, H, W]
        g = target_oh[:, c]           # [B, H, W]
        intersect = (p * g).sum(dim=(1, 2))
        denom     = p.sum(dim=(1, 2)) + g.sum(dim=(1, 2))
        dice_c    = (2.0 * intersect + smooth) / (denom + smooth)
        dice_per_class.append(1.0 - dice_c.mean())

    return torch.stack(dice_per_class).mean()


# ────────────────────────────────────────────────────────────────────
# Contrastive Loss (domain-invariant embedding regularisation)
# ────────────────────────────────────────────────────────────────────

def embedding_contrastive_loss(
    embedding: torch.Tensor,     # [B, D, h, w]
    mask:      torch.Tensor,     # [B, H, W]
    class_idx: int,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    SupCon-style contrastive loss on GAP embeddings:
    - Positives: samples with same class label
    - Negatives: samples with different class label
    (within the mini-batch)
    """
    B = embedding.shape[0]
    # Global Average Pool
    emb_gap = embedding.mean(dim=(2, 3))   # [B, D]
    emb_gap = F.normalize(emb_gap, dim=1)

    # Has-structure label for this class
    has_class = ((mask == class_idx).sum(dim=(1, 2)) > 0).float()  # [B]

    if has_class.sum() == 0 or (1 - has_class).sum() == 0:
        return torch.tensor(0.0, device=embedding.device)

    # Cosine similarity matrix
    sim = torch.mm(emb_gap, emb_gap.T) / temperature   # [B, B]
    exp_sim = torch.exp(sim)

    # Mask diagonal
    eye = torch.eye(B, device=embedding.device).bool()
    exp_sim = exp_sim.masked_fill(eye, 0)

    # SupCon loss
    pos_mask = (has_class.unsqueeze(1) == has_class.unsqueeze(0)) & ~eye
    loss     = torch.zeros(B, device=embedding.device)
    for i in range(B):
        pos = pos_mask[i].float()
        if pos.sum() == 0:
            continue
        denom = exp_sim[i].sum()
        if denom < 1e-9:
            continue
        loss[i] = -torch.log((exp_sim[i] * pos).sum() / denom)

    return loss.mean()


# ────────────────────────────────────────────────────────────────────
# Main combined loss
# ────────────────────────────────────────────────────────────────────

class TopoPathLoss(nn.Module):

    def __init__(
        self,
        w_dice:        float = 1.0,
        w_ce:          float = 0.5,
        w_evidential:  float = 0.3,
        w_topo:        float = 0.5,
        w_contrastive: float = 0.2,
        lambda_u:      float = 0.1,
    ):
        super().__init__()
        self.w_dice        = w_dice
        self.w_ce          = w_ce
        self.w_evidential  = w_evidential
        self.w_topo        = w_topo
        self.w_contrastive = w_contrastive
        self.lambda_u      = lambda_u

    def forward(
        self,
        outputs:       Dict,
        target:        torch.Tensor,    # [B, H, W]
        epoch:         int = 1,
        total_epochs:  int = 50,
    ) -> Dict[str, torch.Tensor]:
        final_prob = outputs["final_prob"]   # [B, 4, H, W]
        device     = final_prob.device

        # ── Pixel-wise losses ─────────────────────────────────────
        l_dice = soft_dice_loss(final_prob, target)
        l_ce   = F.cross_entropy(final_prob, target)

        # ── Evidential losses (per structure) ────────────────────
        l_ev_total = torch.tensor(0.0, device=device)
        for name in STRUCTURE_NAMES:
            alpha   = outputs[f"alpha_{name}"]   # [B, K, H, W]
            c_idx   = STRUCTURE_IDX[name]
            # Binary GT: 1 where structure present, else 0
            y_bin   = (target == c_idx).long()
            # Expand to K classes for evidential loss
            K = alpha.shape[1]
            y_oh    = F.one_hot(y_bin, num_classes=K).permute(0, 3, 1, 2).float()
            l_ev    = evidential_loss(alpha, y_oh, self.lambda_u, epoch, total_epochs)
            l_ev_total = l_ev_total + l_ev
        l_ev_total = l_ev_total / len(STRUCTURE_NAMES)

        # ── Topo distillation losses ──────────────────────────────
        l_topo_total = torch.tensor(0.0, device=device)
        for name in STRUCTURE_NAMES:
            key = f"topo_soft_label_{name}"
            if key in outputs:
                l_t = topo_distillation_loss(
                    outputs[f"topo_{name}"],
                    outputs[key],
                )
                l_topo_total = l_topo_total + l_t
        l_topo_total = l_topo_total / len(STRUCTURE_NAMES)

        # ── Contrastive losses ────────────────────────────────────
        l_cont_total = torch.tensor(0.0, device=device)
        for name in STRUCTURE_NAMES:
            emb   = outputs["embeddings"][name]
            c_idx = STRUCTURE_IDX[name]
            l_c   = embedding_contrastive_loss(emb, target, c_idx)
            l_cont_total = l_cont_total + l_c
        l_cont_total = l_cont_total / len(STRUCTURE_NAMES)

        # ── Total ─────────────────────────────────────────────────
        l_total = (
            self.w_dice        * l_dice
            + self.w_ce        * l_ce
            + self.w_evidential * l_ev_total
            + self.w_topo      * l_topo_total
            + self.w_contrastive * l_cont_total
        )

        return {
            "total":       l_total,
            "dice":        l_dice,
            "ce":          l_ce,
            "evidential":  l_ev_total,
            "topo":        l_topo_total,
            "contrastive": l_cont_total,
        }
