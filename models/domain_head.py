"""
models/domain_head.py
=====================
Domain (OOD) detection head using the Mahalanobis distance.

Theory:
  We store the class-conditional mean  μ_c  and covariance  Σ_c
  of the FM embedding h(x) ∈ R^D, estimated over the training set.

  At test time, the domain confidence score is:
    S_c^Mah(x) = exp( -½ (h(x) - μ_c)ᵀ Σ_c⁻¹ (h(x) - μ_c) )

  This is the Mahalanobis score from Lee et al. 2018
  "A Simple Unified Framework for Detecting Out-of-Distribution Samples".

  Because h(x) is a *spatial* feature map [B, D, h, w], we apply the
  scoring per pixel (pooling the channel dimension).

Usage
-----
Phase 1 – fit (called once after training):
    head.fit(embeddings_list, labels_list)   # lists of batches

Phase 2 – forward (called at inference):
    score = head(embedding)   # [B, 1, H, W]  ∈ (0, 1)
"""

from __future__ import annotations
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.covariance import EmpiricalCovariance


class DomainHead(nn.Module):
    """
    Computes per-pixel Mahalanobis-based in-distribution score.

    During training, we accumulate GAP (global-average-pooled) embeddings
    per ground-truth class and fit μ_c / Σ_c.
    At test time we project the dense feature map through a learned 1-D
    linear layer to match the stored embedding dimension, then score each pixel.
    """

    def __init__(self, embedding_dim: int, num_classes: int = 4,
                 project_dim: Optional[int] = None):
        super().__init__()
        self.D          = embedding_dim
        self.num_classes = num_classes
        self.proj_dim    = project_dim or embedding_dim

        # Optional learnable projection  (frozen at fit-time)
        if project_dim and project_dim != embedding_dim:
            self.projector = nn.Conv2d(embedding_dim, project_dim, 1, bias=False)
        else:
            self.projector = nn.Identity()

        # Buffers to hold statistics (filled by fit())
        self.register_buffer("mu",    torch.zeros(num_classes, self.proj_dim))
        self.register_buffer("prec",  torch.eye(self.proj_dim).unsqueeze(0)
                                            .expand(num_classes, -1, -1).clone())
        self._fitted = False

    # ── Statistics fitting ─────────────────────────────────────────

    @torch.no_grad()
    def fit(
        self,
        embeddings: List[torch.Tensor],   # list of [B, D, h, w]
        masks:      List[torch.Tensor],   # list of [B, H, W] int64
    ):
        """
        Estimate μ_c, Σ_c from training embeddings.
        Call once after training phase 1 (backbone + decoders).
        """
        print("[DomainHead] Fitting Mahalanobis statistics …")
        device = self.mu.device

        # Accumulate class-conditional embeddings (GAP over spatial dims)
        class_vecs: List[List[np.ndarray]] = [[] for _ in range(self.num_classes)]

        for emb_batch, mask_batch in zip(embeddings, masks):
            emb_batch = emb_batch.to(device)
            mask_batch = mask_batch.to(device)

            # Project
            proj = self.projector(emb_batch)   # [B, D', h, w]
            B, D, h, w = proj.shape

            # Downsample mask to feature resolution
            mask_ds = F.interpolate(
                mask_batch.unsqueeze(1).float(), size=(h, w),
                mode="nearest"
            ).long().squeeze(1)   # [B, h, w]

            # Gather per-class vectors
            for b in range(B):
                for c in range(self.num_classes):
                    spatial_idx = (mask_ds[b] == c).nonzero(as_tuple=True)
                    if len(spatial_idx[0]) == 0:
                        continue
                    vecs = proj[b, :, spatial_idx[0], spatial_idx[1]]  # [D, N]
                    class_vecs[c].append(vecs.T.cpu().numpy())          # [N, D]

        for c in range(self.num_classes):
            if not class_vecs[c]:
                continue
            X = np.concatenate(class_vecs[c], axis=0)   # [N, D]
            mu_c = X.mean(axis=0)
            # Use sklearn for numerically stable covariance + precision
            ec   = EmpiricalCovariance(assume_centered=False).fit(X)
            prec_c = ec.precision_

            self.mu[c]   = torch.from_numpy(mu_c).float().to(device)
            self.prec[c] = torch.from_numpy(prec_c).float().to(device)

        self._fitted = True
        print("[DomainHead] Statistics fitted ✓")

    # ── Forward (scoring) ──────────────────────────────────────────

    def forward(
        self,
        feat:    torch.Tensor,   # [B, D, h, w]
        class_idx: int = 1,      # which class statistics to use
        target_size: int = 256,
    ) -> torch.Tensor:
        """
        Returns  S_Mah ∈ (0, 1]  per pixel.
        feat:   [B, D, h, w]
        output: [B, 1, H, W]
        """
        feat_p = self.projector(feat)   # [B, D', h, w]
        B, D, h, w = feat_p.shape

        # Reshape to [B*h*w, D]
        vecs = feat_p.permute(0, 2, 3, 1).reshape(-1, D)   # [N, D]

        mu_c   = self.mu[class_idx]                        # [D]
        prec_c = self.prec[class_idx]                      # [D, D]

        diff = vecs - mu_c.unsqueeze(0)                    # [N, D]
        # Mahalanobis distance² = diff @ prec @ diff^T  (diag)
        maha2 = (diff @ prec_c * diff).sum(dim=-1)         # [N]
        score = torch.exp(-0.5 * maha2)                    # [N], ∈(0,1]

        score_map = score.reshape(B, 1, h, w)

        # Upsample to full resolution
        score_map = F.interpolate(score_map, size=(target_size, target_size),
                                  mode="bilinear", align_corners=False)
        return score_map   # [B, 1, H, W]
