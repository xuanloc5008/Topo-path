"""
evaluation/evaluate.py
======================
Full evaluation script for TopoPath.

Runs on:
  1. ACDC test set      (in-distribution)
  2. M&Ms test set      (OOD – vendors C and D)

Reports:
  - Per-structure DSC, HD95
  - Topological ΔΒ, Wasserstein
  - Inference latency, peak VRAM
  - Clinical EDV/ESV/EF with Bland-Altman stats

Run:
    python -m evaluation.evaluate \
        --config  configs/config.yaml \
        --ckpt    checkpoints/final_with_domain.pth \
        --dataset acdc          # or "mnms"
        --repair                # enable topology repair
"""

from __future__ import annotations
import argparse, json, time
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from data.dataset       import CardiacSliceDataset, get_val_transform
from models.topopath    import TopoPath
from evaluation.metrics import (
    MetricAccumulator, LatencyMeter, get_peak_vram_mb,
    compute_clinical_metrics, bland_altman_stats,
)


# ────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────

def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_model(cfg: dict, ckpt_path: str, device: torch.device) -> TopoPath:
    topo_cfg = cfg["topology"]
    apf_cfg  = {**topo_cfg["apf"], **topo_cfg["birrt"],
                "dilation_sigma": topo_cfg["dilation_sigma"]}

    model = TopoPath(
        sam_ckpt    = cfg["paths"].get("sam_ckpt"),
        image_size  = cfg["dataset"]["image_size"],
        num_classes = cfg["dataset"]["num_classes"],
        ev_K        = cfg["heads"]["evidential"]["K"],
        ev_hidden   = cfg["heads"]["evidential"]["hidden_dim"],
        topo_hidden = cfg["heads"]["topo"]["hidden_dim"],
        temperature = cfg["gating"]["temperature"],
        vacuity_thr = cfg["gating"]["vacuity_threshold"],
    ).to(device)

    model.set_topo_config(apf_cfg)

    state = torch.load(ckpt_path, map_location=device)
    if "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f"[Eval] Loaded checkpoint: {ckpt_path}")
    return model


# ────────────────────────────────────────────────────────────────────
# Per-patient clinical metric collection
# ────────────────────────────────────────────────────────────────────

class PatientCollector:
    """
    Collects 2-D slice predictions per patient, reconstructs 3-D volumes,
    and computes EDV / ESV / EF.
    """

    def __init__(self):
        # patient_id → {frame_idx → {slice_idx → pred_2d / gt_2d}}
        self.pred_slices: Dict[str, Dict[int, Dict[int, np.ndarray]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        self.gt_slices:   Dict[str, Dict[int, Dict[int, np.ndarray]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        self.spacing_map: Dict[str, float] = {}

    def add(
        self,
        pred:   np.ndarray,   # [H, W] multi-class
        gt:     np.ndarray,   # [H, W]
        meta:   dict,
    ):
        pid    = meta["patient_id"]
        f_idx  = int(meta.get("frame_idx", 0))
        s_idx  = int(meta.get("slice_idx", 0))
        self.pred_slices[pid][f_idx][s_idx] = pred
        self.gt_slices[pid][f_idx][s_idx]   = gt
        self.spacing_map[pid] = float(meta.get("spacing", 1.5))

    def _build_volume(
        self, slices_dict: Dict[int, np.ndarray]
    ) -> np.ndarray:
        """Stack sorted slices → [H, W, Z]."""
        sorted_keys = sorted(slices_dict.keys())
        vols = [slices_dict[k] for k in sorted_keys]
        return np.stack(vols, axis=-1)   # [H, W, Z]

    def compute_all(self) -> Dict[str, Dict]:
        """
        For each patient determine ED/ES frames heuristically
        (ED = max LV volume, ES = min LV volume) and compute clinical metrics.
        """
        results = {}
        for pid in self.pred_slices:
            pred_frames = self.pred_slices[pid]
            gt_frames   = self.gt_slices[pid]
            spacing     = self.spacing_map.get(pid, 1.5)

            # Heuristic: ED = frame with max LV voxels in GT
            lv_counts = {f: sum((s == 1).sum() for s in gt_frames[f].values())
                          for f in gt_frames}
            if not lv_counts:
                continue

            ed_frame = max(lv_counts, key=lv_counts.get)
            es_frame = min(lv_counts, key=lv_counts.get)
            if ed_frame == es_frame:
                continue

            pred_ed = (self._build_volume(pred_frames.get(ed_frame, {})) == 1).astype(np.uint8)
            pred_es = (self._build_volume(pred_frames.get(es_frame, {})) == 1).astype(np.uint8)
            gt_ed   = (self._build_volume(gt_frames.get(ed_frame, {}))   == 1).astype(np.uint8)
            gt_es   = (self._build_volume(gt_frames.get(es_frame, {}))   == 1).astype(np.uint8)

            if pred_ed.size == 0 or gt_ed.size == 0:
                continue

            sp3 = (spacing, spacing, 8.0)
            cm  = compute_clinical_metrics(pred_ed, pred_es, gt_ed, gt_es, sp3)
            results[pid] = cm

        return results


# ────────────────────────────────────────────────────────────────────
# Bland-Altman plot
# ────────────────────────────────────────────────────────────────────

def plot_bland_altman(
    pred_vals: List[float],
    gt_vals:   List[float],
    title:     str,
    out_path:  str,
    unit:      str = "ml",
):
    stats  = bland_altman_stats(pred_vals, gt_vals)
    means  = [(p + g) / 2 for p, g in zip(pred_vals, gt_vals)]
    diffs  = [p - g       for p, g in zip(pred_vals, gt_vals)]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(means, diffs, alpha=0.6, s=20)
    ax.axhline(stats["mean_diff"],  color="navy",   linestyle="-",  linewidth=1.5,
               label=f"Mean diff = {stats['mean_diff']:.2f} {unit}")
    ax.axhline(stats["loa_upper"], color="firebrick", linestyle="--", linewidth=1.2,
               label=f"+1.96 SD = {stats['loa_upper']:.2f}")
    ax.axhline(stats["loa_lower"], color="firebrick", linestyle="--", linewidth=1.2,
               label=f"-1.96 SD = {stats['loa_lower']:.2f}")
    ax.set_xlabel(f"Mean of prediction and GT ({unit})")
    ax.set_ylabel(f"Prediction − GT ({unit})")
    ax.set_title(f"{title}  (r = {stats['pearson_r']:.3f})")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Bland-Altman → {out_path}")
    return stats


# ────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ────────────────────────────────────────────────────────────────────

def evaluate(
    cfg_path:    str,
    ckpt_path:   str,
    dataset_key: str = "acdc",   # "acdc" or "mnms"
    apply_repair: bool = True,
    max_samples:  Optional[int] = None,
):
    cfg    = load_cfg(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = load_model(cfg, ckpt_path, device)

    # Choose dataset path
    if dataset_key == "acdc":
        data_root = cfg["paths"]["acdc_proc"]
        manifest  = str(Path(data_root) / "manifest.json")
    else:
        data_root = cfg["paths"]["mnms_proc"]
        manifest  = str(Path(data_root) / "manifest.json")

    test_ds = CardiacSliceDataset(
        data_root, split="test",
        manifest=manifest,
        transform=get_val_transform(),
        max_samples=max_samples,
    )
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False,
                         num_workers=2, pin_memory=True)
    print(f"[Eval] {dataset_key.upper()} test set: {len(test_ds)} slices")

    # Metric collectors
    accum_raw    = MetricAccumulator()
    accum_rep    = MetricAccumulator()
    latency_m    = LatencyMeter()
    patient_coll = PatientCollector()

    results_dir = Path(cfg["paths"]["results"]) / dataset_key
    results_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None

    for batch in test_dl:
        x      = batch["image"].to(device)
        target = batch["mask"].to(device)
        meta   = batch["meta"]
        meta_d = {k: v[0] if isinstance(v, list) else v for k, v in meta.items()}

        with latency_m:
            out = model.predict(x, apply_topo_repair=apply_repair)

        pred_raw = out["pred_class"].cpu().numpy()[0]       # [H, W]
        pred_rep = out["pred_repaired"].cpu().numpy()[0]    # [H, W]
        gt       = target.cpu().numpy()[0]

        accum_raw.update(pred_raw, gt)
        accum_rep.update(pred_rep, gt)

        # Parse meta dict (may be JSON string from DataLoader)
        if isinstance(meta_d, str):
            try:
                meta_d = json.loads(meta_d)
            except Exception:
                meta_d = {}

        patient_coll.add(pred_rep, gt, meta_d if isinstance(meta_d, dict) else {})

    # ── Print metric tables ───────────────────────────────────────
    sum_raw = accum_raw.summary()
    sum_rep = accum_rep.summary()
    vram_mb = get_peak_vram_mb()

    print("\n" + "=" * 60)
    print(f"RESULTS – {dataset_key.upper()}  (topology repair={'ON' if apply_repair else 'OFF'})")
    print("=" * 60)
    print(f"{'Metric':<30} {'Raw':>10} {'Repaired':>10}")
    print("-" * 52)
    for key in sorted(set(sum_raw) | set(sum_rep)):
        r = sum_raw.get(key, float("nan"))
        p = sum_rep.get(key, float("nan"))
        print(f"  {key:<28} {r:>10.4f} {p:>10.4f}")
    print(f"\n  Inference latency (mean): {latency_m.mean_s:.3f}s / slice")
    print(f"  Peak VRAM:                {vram_mb:.1f} MB")

    # ── Clinical metrics ──────────────────────────────────────────
    clin = patient_coll.compute_all()
    if clin:
        pred_edvs  = [v["pred_edv"] for v in clin.values()]
        gt_edvs    = [v["gt_edv"]   for v in clin.values()]
        pred_esvs  = [v["pred_esv"] for v in clin.values()]
        gt_esvs    = [v["gt_esv"]   for v in clin.values()]
        pred_efs   = [v["pred_ef"]  for v in clin.values()]
        gt_efs     = [v["gt_ef"]    for v in clin.values()]

        print("\n  Clinical Validation:")
        for name, pred_v, gt_v in [
            ("EDV (ml)", pred_edvs, gt_edvs),
            ("ESV (ml)", pred_esvs, gt_esvs),
            ("EF (%)",   pred_efs,  gt_efs),
        ]:
            ba = bland_altman_stats(pred_v, gt_v)
            print(f"    {name:<12}  r={ba['pearson_r']:.3f}  "
                  f"bias={ba['mean_diff']:+.2f}  "
                  f"LOA=[{ba['loa_lower']:.2f}, {ba['loa_upper']:.2f}]")

        # Bland-Altman plots
        plot_bland_altman(pred_edvs, gt_edvs, "EDV", str(results_dir / "ba_edv.png"), "ml")
        plot_bland_altman(pred_esvs, gt_esvs, "ESV", str(results_dir / "ba_esv.png"), "ml")
        plot_bland_altman(pred_efs,  gt_efs,  "EF",  str(results_dir / "ba_ef.png"),  "%")

    # ── Save full results to JSON ─────────────────────────────────
    report = {
        "dataset":        dataset_key,
        "topology_repair": apply_repair,
        "metrics_raw":    sum_raw,
        "metrics_repaired": sum_rep,
        "latency_s":      latency_m.mean_s,
        "peak_vram_mb":   vram_mb,
        "clinical":       {k: {kk: round(vv, 4) for kk, vv in v.items()}
                           for k, v in clin.items()},
    }
    report_path = results_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Full report → {report_path}")

    # ── Save CSV metrics ──────────────────────────────────────────
    df_rows = []
    for k in sorted(set(sum_raw) | set(sum_rep)):
        df_rows.append({
            "metric":   k,
            "raw":      sum_raw.get(k, float("nan")),
            "repaired": sum_rep.get(k, float("nan")),
        })
    pd.DataFrame(df_rows).to_csv(results_dir / "metrics.csv", index=False)
    print(f"  CSV metrics → {results_dir / 'metrics.csv'}")


# ────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",  default="configs/config.yaml")
    ap.add_argument("--ckpt",    required=True)
    ap.add_argument("--dataset", default="acdc", choices=["acdc", "mnms"])
    ap.add_argument("--repair",  action="store_true", default=True)
    ap.add_argument("--no-repair", dest="repair", action="store_false")
    ap.add_argument("--max-samples", type=int, default=None)
    args = ap.parse_args()

    evaluate(args.config, args.ckpt, args.dataset, args.repair, args.max_samples)
