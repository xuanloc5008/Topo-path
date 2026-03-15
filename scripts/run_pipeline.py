#!/usr/bin/env python3
"""
scripts/run_pipeline.py
=======================
One-command end-to-end runner for TopoPath.

Steps:
  1. Pre-process ACDC  (skip if already done)
  2. Pre-process M&Ms  (skip if already done)
  3. Download SAM-Med2D checkpoint  (skip if present)
  4. Train model
  5. Evaluate on ACDC test set
  6. Evaluate on M&Ms OOD test set
  7. Produce comparison table
  8. Generate sample visualisations

Usage:
    python scripts/run_pipeline.py --config configs/config.yaml [--skip-preprocess] [--skip-train]
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def run(cmd: str, check: bool = True):
    print(f"\n>>> {cmd}")
    result = subprocess.run(cmd, shell=True)
    if check and result.returncode != 0:
        print(f"[ERROR] Command failed with code {result.returncode}")
        sys.exit(result.returncode)
    return result.returncode


def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def download_sam_ckpt(cfg: dict):
    ckpt_path = Path(cfg["paths"]["sam_ckpt"])
    if ckpt_path.exists():
        print(f"[Setup] SAM-Med2D checkpoint found: {ckpt_path}")
        return

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    print("[Setup] Downloading SAM-Med2D checkpoint …")
    # Official Google Drive link from OpenGVLab
    url = "https://drive.google.com/uc?id=1ARiB5RkSsWmAB_8mqWnwkjHVqoUIYyA9"
    try:
        run(f"pip install gdown -q", check=False)
        run(f"gdown '{url}' -O {ckpt_path}")
        print(f"[Setup] Checkpoint saved → {ckpt_path}")
    except Exception as e:
        print(f"[Setup] Auto-download failed: {e}")
        print(f"        Please manually download SAM-Med2D checkpoint to:")
        print(f"        {ckpt_path}")
        print(f"        From: https://github.com/OpenGVLab/SAM-Med2D")


def main():
    ap = argparse.ArgumentParser(description="TopoPath end-to-end pipeline")
    ap.add_argument("--config",           default="configs/config.yaml")
    ap.add_argument("--skip-preprocess",  action="store_true")
    ap.add_argument("--skip-train",       action="store_true")
    ap.add_argument("--skip-download",    action="store_true")
    ap.add_argument("--eval-only",        action="store_true",
                    help="Only run evaluation (requires trained checkpoint)")
    ap.add_argument("--ckpt",             default=None,
                    help="Checkpoint for eval-only mode")
    args = ap.parse_args()

    cfg = load_cfg(args.config)

    # ── Step 1: Pre-process ───────────────────────────────────────
    if not args.skip_preprocess and not args.eval_only:
        acdc_proc = Path(cfg["paths"]["acdc_proc"])
        if not (acdc_proc / "manifest.json").exists():
            print("\n[Step 1] Pre-processing ACDC …")
            run(f"python -m data.preprocess_acdc --config {args.config}")
        else:
            print("[Step 1] ACDC already processed – skipping.")

        mnms_proc = Path(cfg["paths"]["mnms_proc"])
        if not (mnms_proc / "manifest.json").exists():
            print("\n[Step 1] Pre-processing M&Ms …")
            run(f"python -m data.preprocess_mnms --config {args.config}")
        else:
            print("[Step 1] M&Ms already processed – skipping.")

    # ── Step 2: Download SAM-Med2D checkpoint ─────────────────────
    if not args.skip_download and not args.eval_only:
        download_sam_ckpt(cfg)

    # ── Step 3: Train ─────────────────────────────────────────────
    if not args.skip_train and not args.eval_only:
        print("\n[Step 3] Training TopoPath …")
        run(f"python -m training.train --config {args.config}")

    # ── Step 4: Evaluate ──────────────────────────────────────────
    ckpt_dir  = Path(cfg["paths"]["checkpoints"])
    ckpt_path = args.ckpt or str(ckpt_dir / "final_with_domain.pth")

    if not Path(ckpt_path).exists():
        # Fallback to best checkpoint
        ckpt_path = str(ckpt_dir / "best.pth")

    if not Path(ckpt_path).exists():
        print(f"[Error] No checkpoint found at {ckpt_path}")
        sys.exit(1)

    print(f"\n[Step 4] Evaluating on ACDC test set  (ckpt={ckpt_path}) …")
    run(
        f"python -m evaluation.evaluate "
        f"--config {args.config} "
        f"--ckpt {ckpt_path} "
        f"--dataset acdc --repair"
    )

    print(f"\n[Step 4] Evaluating on M&Ms OOD test set …")
    run(
        f"python -m evaluation.evaluate "
        f"--config {args.config} "
        f"--ckpt {ckpt_path} "
        f"--dataset mnms --repair"
    )

    # ── Step 5: Comparison table ──────────────────────────────────
    print("\n[Step 5] Building comparison table …")
    for ds in ["acdc", "mnms"]:
        run(
            f"python -m evaluation.compare_baselines "
            f"--config {args.config} --dataset {ds}",
            check=False,   # OK if baselines missing
        )

    print("\n" + "=" * 60)
    print(" TopoPath pipeline complete.")
    print(f" Results → {cfg['paths']['results']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
