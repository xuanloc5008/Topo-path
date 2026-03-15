"""
models/topo_head.py
===================
Topology Confidence Head  (T̄_c).

Assigns a per-pixel score ∈ (0, 1) reflecting how likely the local
neighbourhood preserves the correct topological structure.

Training strategy: Knowledge Distillation from a "topo teacher".
  - Teacher:  persistent-homology oracle that labels each pixel in a GT
              mask as "topologically critical" (persistence > ε) or not.
  - Student:  small CNN that learns to predict these labels from the
              FM feature map alone (no GT at inference).

The head outputs T̄_c ∈ (0,1): high = topologically reliable pixel.
"""

from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ────────────────────────────────────────────────────────────────────
# Topology Teacher  (run at train-time to generate soft labels)
# ────────────────────────────────────────────────────────────────────

class TopoTeacher:
    """
    Generates per-pixel topo-criticality soft labels from a GT mask.

    Strategy:
      1. Compute binary mask for structure c.
      2. Run distance transform to get Euclidean distance from boundary.
      3. Normalise by max distance → "topological depth" proxy.
      4. Pixels near the boundary (topologically thin regions) get
         low scores; inner/outer main-body pixels get high scores.

    This is a fast proxy for true persistent homology criticality.
    For production, replace with gudhi.CubicalComplex-based labels.
    """

    def __init__(self, boundary_sigma: float = 3.0):
        self.sigma = boundary_sigma

    @torch.no_grad()
    def __call__(self, mask: torch.Tensor, class_idx: int) -> torch.Tensor:
        """
        mask:  [B, H, W]  int64
        Returns soft_labels [B, 1, H, W] ∈ [0, 1]
        """
        from scipy.ndimage import distance_transform_edt
        import numpy as np

        B, H, W = mask.shape
        labels = torch.zeros(B, 1, H, W, device=mask.device)

        for b in range(B):
            binary = (mask[b] == class_idx).cpu().numpy().astype(np.uint8)
            if binary.sum() == 0:
                continue
            # Distance from interior to boundary
            dist   = distance_transform_edt(binary).astype(np.float32)
            d_max  = dist.max()
            if d_max > 0:
                dist /= d_max
            # Also add distance for background (near boundary from outside)
            dist_bg = distance_transform_edt(1 - binary).astype(np.float32)
            bg_max  = dist_bg.max()
            if bg_max > 0:
                dist_bg /= bg_max
            # Combined: interior pixels = dist, bg pixels = dist_bg
            combined = np.where(binary, dist, dist_bg)
            # Smooth
            from scipy.ndimage import gaussian_filter
            combined = gaussian_filter(combined, sigma=self.sigma)
            labels[b, 0] = torch.from_numpy(combined).to(mask.device)

        return labels


# ────────────────────────────────────────────────────────────────────
# Topology Head (student network)
# ────────────────────────────────────────────────────────────────────

class TopoHead(nn.Module):
    """
    Lightweight CNN that maps a FM feature map to a per-pixel
    topo-confidence score.

    Input:  feat   [B, in_dim, h, w]
    Output: score  [B, 1, H, W]  ∈ (0, 1)   (sigmoid output)
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64, target_size: int = 256):
        super().__init__()
        self.target_size = target_size

        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, hidden_dim), hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, 1, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.shape[-2:] != (self.target_size, self.target_size):
            feat = F.interpolate(feat, size=(self.target_size, self.target_size),
                                 mode="bilinear", align_corners=False)
        return torch.sigmoid(self.net(feat))   # [B, 1, H, W]


# ────────────────────────────────────────────────────────────────────
# Distillation loss
# ────────────────────────────────────────────────────────────────────

def topo_distillation_loss(
    pred_score: torch.Tensor,    # [B, 1, H, W]
    soft_label: torch.Tensor,    # [B, 1, H, W]
    mask_valid: Optional[torch.Tensor] = None,  # [B, 1, H, W] bool
) -> torch.Tensor:
    """
    BCE between predicted topo score and teacher soft label.
    """
    loss = F.binary_cross_entropy(pred_score, soft_label, reduction="none")
    if mask_valid is not None:
        loss = loss * mask_valid.float()
    return loss.mean()
