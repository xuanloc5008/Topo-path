"""
models/evidential_head.py
=========================
Evidential Deep Learning head based on the Dirichlet distribution.

Theory  (Sensoy et al. 2018 – "Evidential Deep Learning to Quantify
         Classification Uncertainty"):

  Given embedding h ∈ R^D, the head outputs K evidence values e_k > 0.
  The Dirichlet parameters are  α_k = e_k + 1.
  The predictive probability for class k:  p_k = α_k / S,  S = Σ α_k.
  Epistemic uncertainty (vacuity):          u   = K / S.

Loss = NLL under expected distribution + KL regularisation
     = Σ_k [ ψ(S) - ψ(α_k) ] * y_k  +  λ_u * KL[Dir(α̃) || Dir(1)]

where α̃ = y*(1) + (α - y*α) is the "Dirichlet after removing evidence
supported by the correct label" — forces α to be uncertain when wrong.
"""

from __future__ import annotations
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ────────────────────────────────────────────────────────────────────
# Evidential Head
# ────────────────────────────────────────────────────────────────────

class EvidentialHead(nn.Module):
    """
    Small MLP that maps a per-pixel embedding to Dirichlet parameters.

    Input:  feat   [B, in_dim, h, w]   (dense feature map)
    Output: alpha  [B, K, H, W]        (Dirichlet concentration params)
            u      [B, 1, H, W]        (vacuity  ∈ (0, 1))
    """

    def __init__(self, in_dim: int, K: int = 4, hidden_dim: int = 128,
                 target_size: int = 256):
        super().__init__()
        self.K           = K
        self.target_size = target_size

        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, hidden_dim), hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 1, bias=False),
            nn.GroupNorm(min(8, hidden_dim), hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, K, 1),      # evidence logits
        )

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        feat:  [B, C, h, w]
        Returns
            alpha:   [B, K, H, W]   Dirichlet params  (≥ 1)
            vacuity: [B, 1, H, W]   ∈ (0, 1)
        """
        # Upsample feature map to target resolution
        if feat.shape[-2:] != (self.target_size, self.target_size):
            feat = F.interpolate(feat, size=(self.target_size, self.target_size),
                                 mode="bilinear", align_corners=False)

        evidence = F.softplus(self.net(feat))   # [B, K, H, W], ≥ 0
        alpha    = evidence + 1.0               # Dirichlet params ≥ 1
        S        = alpha.sum(dim=1, keepdim=True)   # [B, 1, H, W]
        vacuity  = self.K / S                       # [B, 1, H, W], ∈ (0,1)
        return alpha, vacuity


# ────────────────────────────────────────────────────────────────────
# Evidential Loss
# ────────────────────────────────────────────────────────────────────

def kl_dirichlet(alpha: torch.Tensor) -> torch.Tensor:
    """
    KL divergence  KL[ Dir(alpha) || Dir(1) ]
    Applied per pixel, then averaged.
    alpha: [B, K, H, W]
    """
    K  = alpha.shape[1]
    S  = alpha.sum(dim=1, keepdim=True)           # [B, 1, H, W]
    # Lgamma terms
    kl = (
        torch.lgamma(S)
        - torch.lgamma(torch.tensor(float(K), device=alpha.device))
        - torch.lgamma(alpha).sum(dim=1, keepdim=True)
        + ((alpha - 1) * (torch.digamma(alpha) - torch.digamma(S))).sum(dim=1, keepdim=True)
    )
    return kl.mean()


def evidential_loss(
    alpha: torch.Tensor,
    y_onehot: torch.Tensor,
    lambda_u: float = 0.1,
    epoch: int = 1,
    total_epochs: int = 50,
) -> torch.Tensor:
    """
    Evidential cross-entropy + annealed KL regularisation.

    alpha:    [B, K, H, W]  Dirichlet params
    y_onehot: [B, K, H, W]  one-hot ground truth
    """
    S    = alpha.sum(dim=1, keepdim=True)
    # Negative log-likelihood of expected distribution
    # L_nll = Σ_k y_k [ ψ(S) - ψ(α_k) ]
    l_nll = (y_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1).mean()

    # "Remove correct evidence" for KL
    alpha_tilde = y_onehot + (1 - y_onehot) * alpha

    # KL annealing: weight grows linearly up to lambda_u
    anneal   = min(1.0, epoch / total_epochs)
    l_kl     = anneal * lambda_u * kl_dirichlet(alpha_tilde)

    return l_nll + l_kl
