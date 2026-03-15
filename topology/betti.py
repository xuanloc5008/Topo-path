"""
topology/betti.py
=================
Betti number computation for 2-D binary segmentation masks.

β₀ = number of connected components
β₁ = number of independent loops / holes

Two backends:
  1. gudhi.CubicalComplex  (preferred – true persistent homology)
  2. scikit-image + scipy  (fast fallback using labelling)

Also provides:
  - betti_error(pred, target)  → ΔΒ = Σ|β_i(ŷ) - β_i(y*)|
  - wasserstein_distance       → cost to transform persistence diagrams
"""

from __future__ import annotations
from typing import Tuple, Dict, Optional

import numpy as np
import torch


# ────────────────────────────────────────────────────────────────────
# Backend: gudhi (persistent homology)
# ────────────────────────────────────────────────────────────────────

def betti_gudhi(binary_mask: np.ndarray) -> Tuple[int, int]:
    """
    Compute (β₀, β₁) via gudhi CubicalComplex.
    binary_mask: 2-D numpy array with 0/1 values.
    """
    try:
        import gudhi
        # Cubical complex on the *distance-transform* image gives
        # richer persistence; for pure topology we use the raw binary.
        # Invert: foreground = low value (birth at filtration 0)
        im  = 1.0 - binary_mask.astype(np.float64)
        cc  = gudhi.CubicalComplex(dimensions=list(im.shape), top_dimensional_cells=im.flatten())
        cc.compute_persistence()

        b0 = len(cc.persistence_intervals_in_dimension(0))
        b1 = len(cc.persistence_intervals_in_dimension(1))
        return int(b0), int(b1)
    except ImportError:
        return betti_skimage(binary_mask)


# ────────────────────────────────────────────────────────────────────
# Backend: skimage (fast fallback)
# ────────────────────────────────────────────────────────────────────

def betti_skimage(binary_mask: np.ndarray) -> Tuple[int, int]:
    """
    β₀ via connected-component labelling (foreground).
    β₁ via Euler characteristic: β₀ - χ + 1  (2-D manifold approximation)
        or by counting holes in the background connected components.
    """
    from skimage.measure import label, euler_number

    if binary_mask.sum() == 0:
        return 0, 0

    # β₀: foreground components
    labeled_fg, b0 = label(binary_mask, connectivity=2, return_num=True)

    # β₁: holes = background components (minus the outer background)
    labeled_bg, n_bg = label(1 - binary_mask, connectivity=1, return_num=True)
    b1 = max(0, n_bg - 1)   # subtract the outer infinite region

    return int(b0), int(b1)


# ────────────────────────────────────────────────────────────────────
# Public API
# ────────────────────────────────────────────────────────────────────

def compute_betti(binary_mask: np.ndarray, use_gudhi: bool = True) -> Tuple[int, int]:
    """β₀, β₁ for a binary 2-D mask."""
    if use_gudhi:
        return betti_gudhi(binary_mask)
    return betti_skimage(binary_mask)


def betti_error(
    pred_mask:   np.ndarray,
    target_mask: np.ndarray,
    use_gudhi:   bool = True,
) -> Dict[str, int]:
    """
    ΔΒ = Σᵢ |βᵢ(ŷ) - βᵢ(y*)|  for i ∈ {0, 1}.
    Returns dict with b0_pred, b1_pred, b0_gt, b1_gt, delta_b0, delta_b1, delta_beta.
    """
    b0p, b1p = compute_betti(pred_mask,   use_gudhi)
    b0g, b1g = compute_betti(target_mask, use_gudhi)
    return {
        "b0_pred":    b0p,
        "b1_pred":    b1p,
        "b0_gt":      b0g,
        "b1_gt":      b1g,
        "delta_b0":   abs(b0p - b0g),
        "delta_b1":   abs(b1p - b1g),
        "delta_beta": abs(b0p - b0g) + abs(b1p - b1g),
    }


# ────────────────────────────────────────────────────────────────────
# Persistence diagrams & Wasserstein distance
# ────────────────────────────────────────────────────────────────────

def persistence_diagram_gudhi(
    binary_mask: np.ndarray, dim: int = 1
) -> np.ndarray:
    """
    Returns the persistence diagram for the given homology dimension.
    Shape: [N, 2]  columns = (birth, death).
    """
    try:
        import gudhi
        im = 1.0 - binary_mask.astype(np.float64)
        cc = gudhi.CubicalComplex(dimensions=list(im.shape),
                                   top_dimensional_cells=im.flatten())
        cc.compute_persistence()
        pairs = cc.persistence_intervals_in_dimension(dim)
        if not pairs:
            return np.zeros((0, 2), dtype=np.float32)
        arr = np.array(pairs, dtype=np.float32)
        # Replace inf death with 1.0 (normalised filtration)
        arr[arr == np.inf] = 1.0
        return arr
    except ImportError:
        return np.zeros((0, 2), dtype=np.float32)


def wasserstein_distance_dgms(
    dgm_pred: np.ndarray,
    dgm_gt:   np.ndarray,
    order:    int = 1,
) -> float:
    """
    Wasserstein distance between two persistence diagrams (in R²).
    Uses the diagonal projection for unpaired points.
    """
    try:
        import gudhi.wasserstein as gw
        return float(gw.wasserstein_distance(dgm_pred, dgm_gt, order=order))
    except Exception:
        # Fallback: simple L1 on sorted lifetimes
        def lifetimes(dgm):
            if len(dgm) == 0:
                return np.array([0.0])
            lt = dgm[:, 1] - dgm[:, 0]
            return np.sort(lt)[::-1]

        lp, lg = lifetimes(dgm_pred), lifetimes(dgm_gt)
        n = max(len(lp), len(lg))
        lp2 = np.pad(lp, (0, n - len(lp)))
        lg2 = np.pad(lg, (0, n - len(lg)))
        return float(np.abs(lp2 - lg2).sum())


def compute_wasserstein(
    pred_mask:   np.ndarray,
    target_mask: np.ndarray,
    dim:         int = 1,
) -> float:
    dgm_pred = persistence_diagram_gudhi(pred_mask,   dim)
    dgm_gt   = persistence_diagram_gudhi(target_mask, dim)
    return wasserstein_distance_dgms(dgm_pred, dgm_gt)


# ────────────────────────────────────────────────────────────────────
# Batch helper (Tensor → numpy → betti → dict)
# ────────────────────────────────────────────────────────────────────

def batch_betti_error(
    pred_batch:   torch.Tensor,   # [B, H, W] int64  multi-class
    target_batch: torch.Tensor,   # [B, H, W] int64
    class_indices: Tuple[int, ...] = (1, 2, 3),
    use_gudhi: bool = True,
) -> Dict[str, float]:
    """
    Compute mean ΔΒ over a batch for each structure class.
    Returns {"delta_beta_LV": ..., "delta_beta_MYO": ..., "delta_beta_RV": ..., "mean": ...}
    """
    CLASS_NAMES = {1: "LV", 2: "MYO", 3: "RV"}
    results: Dict[str, float] = {}
    pred_np   = pred_batch.cpu().numpy()
    target_np = target_batch.cpu().numpy()

    all_deltas = []
    for c in class_indices:
        name = CLASS_NAMES.get(c, str(c))
        deltas = []
        for b in range(pred_np.shape[0]):
            pm = (pred_np[b]   == c).astype(np.uint8)
            gm = (target_np[b] == c).astype(np.uint8)
            err = betti_error(pm, gm, use_gudhi)
            deltas.append(err["delta_beta"])
        mean_d = float(np.mean(deltas))
        results[f"delta_beta_{name}"] = mean_d
        all_deltas.extend(deltas)

    results["mean_delta_beta"] = float(np.mean(all_deltas)) if all_deltas else 0.0
    return results
