"""
evaluation/compare_baselines.py
================================
Benchmarks TopoPath (raw + repaired) against published baselines:

  1. Vanilla FM decoder (no TTA, no gating)
  2. Tent-TTA           (entropy minimisation via backprop)
  3. TopoLoss baseline  (adds TopoLoss during training; no gradient-free TTA)
  4. TopoPath (ours)    (gradient-free, full pipeline)

Output: a summary table saved as results/comparison_table.csv and a
        bar chart results/comparison_chart.png.

IMPORTANT: This script requires pre-computed result JSON files for each
baseline in  results/baselines/<name>/report.json.
It reads TopoPath results from  results/<dataset>/report.json.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


STRUCTURE_NAMES = ["LV", "MYO", "RV"]
KEY_METRICS     = [
    "DSC_LV", "DSC_MYO", "DSC_RV", "DSC_mean",
    "HD95_LV", "HD95_MYO", "HD95_RV", "HD95_mean",
    "deltaBetti_LV", "deltaBetti_MYO", "deltaBetti_RV", "deltaBetti_mean",
]

BASELINES = {
    "Vanilla FM":   "results/baselines/vanilla_fm",
    "Tent-TTA":     "results/baselines/tent_tta",
    "TopoLoss":     "results/baselines/topo_loss",
}


def load_report(report_path: str) -> Dict:
    with open(report_path) as f:
        return json.load(f)


def extract_metrics(report: Dict, use_repaired: bool = True) -> Dict[str, float]:
    key = "metrics_repaired" if (use_repaired and "metrics_repaired" in report) else "metrics_raw"
    return report.get(key, {})


def build_comparison_table(
    topopath_report: Dict,
    baseline_reports: Dict[str, Dict],
) -> pd.DataFrame:
    rows = []

    # TopoPath
    for label, metrics_key in [
        ("TopoPath (raw)",      "metrics_raw"),
        ("TopoPath (repaired)", "metrics_repaired"),
    ]:
        row = {"Method": label}
        m   = topopath_report.get(metrics_key, {})
        for k in KEY_METRICS:
            row[k] = round(m.get(k, float("nan")), 4)
        rows.append(row)

    # Baselines
    for name, report in baseline_reports.items():
        row = {"Method": name}
        m   = extract_metrics(report, use_repaired=False)
        for k in KEY_METRICS:
            row[k] = round(m.get(k, float("nan")), 4)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Method")
    return df


def plot_comparison(df: pd.DataFrame, out_path: str, metric_group: str = "DSC"):
    cols  = [c for c in df.columns if c.startswith(metric_group) and "_mean" not in c]
    if not cols:
        return

    methods = df.index.tolist()
    x       = np.arange(len(cols))
    width   = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, method in enumerate(methods):
        vals = [df.loc[method, c] for c in cols]
        bars = ax.bar(x + i * width, vals, width, label=method, alpha=0.85)

    ax.set_xlabel("Structure", fontsize=11)
    ax.set_ylabel(metric_group, fontsize=11)
    ax.set_title(f"{metric_group} Comparison", fontsize=13)
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels([c.replace(metric_group + "_", "") for c in cols])
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    if metric_group == "DSC":
        ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Chart → {out_path}")


def run_comparison(
    cfg_path:    str = "configs/config.yaml",
    dataset_key: str = "acdc",
):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    results_root = Path(cfg["paths"]["results"])
    out_dir      = results_root / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load TopoPath results
    tp_report_path = results_root / dataset_key / "report.json"
    if not tp_report_path.exists():
        print(f"[Compare] TopoPath report not found: {tp_report_path}")
        print("          Run evaluation/evaluate.py first.")
        return

    tp_report = load_report(str(tp_report_path))

    # Load baseline reports (if they exist)
    baseline_reports = {}
    for name, bl_dir in BASELINES.items():
        report_p = Path(bl_dir) / "report.json"
        if report_p.exists():
            baseline_reports[name] = load_report(str(report_p))
        else:
            print(f"  [Compare] Baseline '{name}' report not found – skipping.")

    df = build_comparison_table(tp_report, baseline_reports)

    # Print
    print("\n" + "=" * 70)
    print(f"COMPARISON TABLE  ({dataset_key.upper()})")
    print("=" * 70)
    print(df[KEY_METRICS[:8]].to_string())    # DSC + HD95
    print()
    print(df[[c for c in KEY_METRICS if "Betti" in c]].to_string())  # topology

    # Save
    csv_path = out_dir / f"comparison_{dataset_key}.csv"
    df.to_csv(csv_path)
    print(f"\n  Saved → {csv_path}")

    # Charts
    for group in ["DSC", "HD95", "deltaBetti"]:
        plot_comparison(df, str(out_dir / f"chart_{group}_{dataset_key}.png"), group)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",  default="configs/config.yaml")
    ap.add_argument("--dataset", default="acdc", choices=["acdc", "mnms"])
    args = ap.parse_args()
    run_comparison(args.config, args.dataset)
