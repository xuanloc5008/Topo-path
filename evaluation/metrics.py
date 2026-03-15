"""
evaluation/metrics.py
=====================
All evaluation metrics for TopoPath:

Group 1 – Pixel-wise:     DSC, HD95
Group 2 – Topological:    ΔΒeta, Wasserstein
Group 3 – TTA Efficiency: Latency, Peak VRAM
Group 4 – Clinical:       EDV, ESV, EF correlation (Pearson + Bland-Altman)
"""

from __future__ import annotations
from typing import Tuple, Dict, List, Optional

import numpy as np
import torch


# ────────────────────────────────────────────────────────────────────
# Group 1: Pixel-wise
# ────────────────────────────────────────────────────────────────────

def compute_dice(pred: np.ndarray, gt: np.ndarray, smooth: float = 1e-5) -> float:
    """DSC for two binary 2-D masks."""
    inter = float((pred * gt).sum())
    denom = float(pred.sum() + gt.sum())
    return (2.0 * inter + smooth) / (denom + smooth)


def compute_hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    95th-percentile Hausdorff distance between two binary 2-D masks.
    Returns 0.0 if either mask is empty.
    """
    from scipy.ndimage import distance_transform_edt

    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0

    # Distance from pred boundary to gt boundary
    pred_b = pred ^ _erode(pred)
    gt_b   = gt   ^ _erode(gt)

    if pred_b.sum() == 0 or gt_b.sum() == 0:
        return 0.0

    dt_gt   = distance_transform_edt(1 - gt_b)
    dt_pred = distance_transform_edt(1 - pred_b)

    d_pred2gt = dt_gt[pred_b > 0]
    d_gt2pred = dt_pred[gt_b > 0]

    return float(np.percentile(np.concatenate([d_pred2gt, d_gt2pred]), 95))


def _erode(binary: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_erosion
    return binary_erosion(binary).astype(np.uint8)


# ────────────────────────────────────────────────────────────────────
# Group 2: Topological
# ────────────────────────────────────────────────────────────────────

def compute_delta_betti(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Compute ΔΒ for a single binary mask pair."""
    from topology.betti import betti_error
    return betti_error(pred, gt)


def compute_wasserstein_metric(pred: np.ndarray, gt: np.ndarray) -> float:
    from topology.betti import compute_wasserstein
    return compute_wasserstein(pred, gt, dim=1)


# ────────────────────────────────────────────────────────────────────
# Group 3: TTA Efficiency
# ────────────────────────────────────────────────────────────────────

class LatencyMeter:
    """Context manager + accumulator for per-patient inference latency."""

    def __init__(self):
        self.times: List[float] = []
        self._t0: float = 0.0

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        import time
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *args):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        import time
        self.times.append(time.perf_counter() - self._t0)

    @property
    def mean_ms(self) -> float:
        return float(np.mean(self.times)) * 1000 if self.times else 0.0

    @property
    def mean_s(self) -> float:
        return float(np.mean(self.times)) if self.times else 0.0


def get_peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 ** 2
    return 0.0


# ────────────────────────────────────────────────────────────────────
# Group 4: Clinical validation
# ────────────────────────────────────────────────────────────────────

def mask_to_volume_ml(
    mask_3d:     np.ndarray,   # [H, W, Z]  binary
    spacing_mm:  Tuple[float, float, float] = (1.5, 1.5, 8.0),
) -> float:
    """Convert voxel count to volume in millilitres."""
    voxel_vol_mm3 = spacing_mm[0] * spacing_mm[1] * spacing_mm[2]
    return float(mask_3d.sum()) * voxel_vol_mm3 / 1000.0


def compute_clinical_metrics(
    pred_ed: np.ndarray, pred_es: np.ndarray,   # [H, W, Z] binary LV masks
    gt_ed:   np.ndarray, gt_es:   np.ndarray,
    spacing: Tuple[float, float, float] = (1.5, 1.5, 8.0),
) -> Dict[str, float]:
    """
    Compute EDV, ESV, EF for one patient and return
    predicted vs. ground-truth values.
    """
    pred_edv = mask_to_volume_ml(pred_ed, spacing)
    pred_esv = mask_to_volume_ml(pred_es, spacing)
    gt_edv   = mask_to_volume_ml(gt_ed,   spacing)
    gt_esv   = mask_to_volume_ml(gt_es,   spacing)

    def ef(edv, esv):
        return (edv - esv) / edv * 100.0 if edv > 0 else 0.0

    return {
        "pred_edv": pred_edv, "gt_edv": gt_edv,
        "pred_esv": pred_esv, "gt_esv": gt_esv,
        "pred_ef":  ef(pred_edv, pred_esv),
        "gt_ef":    ef(gt_edv,   gt_esv),
    }


def bland_altman_stats(
    pred_values: List[float],
    gt_values:   List[float],
) -> Dict[str, float]:
    """
    Compute Bland-Altman limits of agreement.
    Returns: mean_diff, std_diff, loa_upper, loa_lower, pearson_r
    """
    from scipy.stats import pearsonr

    pred_arr = np.array(pred_values)
    gt_arr   = np.array(gt_values)
    diffs    = pred_arr - gt_arr
    means    = (pred_arr + gt_arr) / 2.0

    mean_d  = float(diffs.mean())
    std_d   = float(diffs.std())
    r, _    = pearsonr(gt_arr, pred_arr)

    return {
        "mean_diff":  mean_d,
        "std_diff":   std_d,
        "loa_upper":  mean_d + 1.96 * std_d,
        "loa_lower":  mean_d - 1.96 * std_d,
        "pearson_r":  float(r),
    }


# ────────────────────────────────────────────────────────────────────
# Aggregate per-structure metrics over a dataset
# ────────────────────────────────────────────────────────────────────

class MetricAccumulator:
    STRUCTURES = {1: "LV", 2: "MYO", 3: "RV"}

    def __init__(self):
        self.reset()

    def reset(self):
        self.dsc   = {n: [] for n in self.STRUCTURES.values()}
        self.hd95  = {n: [] for n in self.STRUCTURES.values()}
        self.db    = {n: [] for n in self.STRUCTURES.values()}
        self.wass  = {n: [] for n in self.STRUCTURES.values()}

    def update(
        self,
        pred: np.ndarray,   # [H, W]  multi-class int
        gt:   np.ndarray,   # [H, W]
        use_topo: bool = True,
    ):
        for c, name in self.STRUCTURES.items():
            pm = (pred == c).astype(np.uint8)
            gm = (gt   == c).astype(np.uint8)
            if gm.sum() == 0:
                continue
            self.dsc[name].append(compute_dice(pm, gm))
            self.hd95[name].append(compute_hd95(pm, gm))
            if use_topo:
                db = compute_delta_betti(pm, gm)
                self.db[name].append(db["delta_beta"])
                self.wass[name].append(compute_wasserstein_metric(pm, gm))

    def summary(self) -> Dict[str, float]:
        out = {}
        for name in self.STRUCTURES.values():
            if self.dsc[name]:
                out[f"DSC_{name}"]   = float(np.mean(self.dsc[name]))
                out[f"HD95_{name}"]  = float(np.mean(self.hd95[name]))
            if self.db[name]:
                out[f"deltaBetti_{name}"] = float(np.mean(self.db[name]))
                out[f"Wasserstein_{name}"] = float(np.mean(self.wass[name]))
        # Mean across structures
        if all(self.dsc[n] for n in self.STRUCTURES.values()):
            out["DSC_mean"]  = float(np.mean([np.mean(v) for v in self.dsc.values()  if v]))
            out["HD95_mean"] = float(np.mean([np.mean(v) for v in self.hd95.values() if v]))
            out["deltaBetti_mean"] = float(np.mean([np.mean(v) for v in self.db.values() if v]))
        return out
