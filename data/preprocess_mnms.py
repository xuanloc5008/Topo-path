"""
data/preprocess_mnms.py
=======================
M&Ms (Multi-Centre, Multi-Vendor, Multi-Disease) pre-processing.

Expected raw layout (after downloading from the official challenge page):
  <mnms_raw>/
    Training/
      Labeled/
        A/  (Siemens)
          A0S9V9/
            A0S9V9_sa_gt.nii.gz
            A0S9V9_sa.nii.gz
        B/  (Philips)
          ...
      Unlabeled/
        C/  (GE)  ← used only for OOD testing (no GT labels)
    Testing/
      A/ B/ C/ D/   ← labelled testing set

CSV metadata file (provided by challenge, optional):
  M&Ms_Dataset_Information_and_Links.csv
    columns: External code, Vendor, Centre, ED, ES, ...

Labels: 1=LV, 2=MYO, 3=RV  (same as ACDC)
"""

import os, json, glob
from pathlib import Path
from typing import Tuple, List, Optional

import numpy as np
import nibabel as nib
import pandas as pd
from skimage.transform import resize
import yaml

# Reuse helpers from ACDC preprocessor
from data.preprocess_acdc import clip_and_norm, resize_slice, load_cfg


VENDOR_MAP = {"A": "Siemens", "B": "Philips", "C": "GE", "D": "Canon"}


def get_ed_es_from_csv(csv_path: str, external_code: str) -> Tuple[Optional[int], Optional[int]]:
    """Look up ED/ES frame indices from the M&Ms info CSV."""
    try:
        df  = pd.read_csv(csv_path)
        row = df[df["External code"] == external_code]
        if len(row) == 0:
            return None, None
        ed = int(row["ED"].values[0])
        es = int(row["ES"].values[0])
        return ed, es
    except Exception:
        return None, None


def process_mnms_patient(
    img_path: str,
    gt_path:  Optional[str],
    vendor:   str,
    out_dir:  str,
    image_size: int = 256,
    clip_pct: Tuple = (1, 99),
    ed_frame: Optional[int] = None,
    es_frame: Optional[int] = None,
) -> List[str]:
    """
    Process one M&Ms patient (4-D cine volume).
    Extracts only ED and ES phases (as in ACDC convention).
    If gt_path is None (unlabelled), saves image-only npz.
    """
    patient_id = Path(img_path).parent.name
    saved = []

    nii_img  = nib.load(img_path)
    img_4d   = nii_img.get_fdata(dtype=np.float32)   # (X, Y, Z, T)
    affine   = nii_img.affine
    spacing  = float(np.abs(affine[0, 0]))

    gt_4d = None
    if gt_path and Path(gt_path).exists():
        gt_4d = nib.load(gt_path).get_fdata(dtype=np.float32)  # (X, Y, Z, T)

    n_frames = img_4d.shape[-1] if img_4d.ndim == 4 else 1

    # Default to all frames if ED/ES unknown
    frames_to_save = list(range(n_frames))
    if ed_frame is not None and es_frame is not None:
        # Clamp to valid range
        frames_to_save = [
            min(ed_frame - 1, n_frames - 1),
            min(es_frame - 1, n_frames - 1),
        ]

    for f_idx in frames_to_save:
        if img_4d.ndim == 4:
            img_3d = img_4d[..., f_idx]
            gt_3d  = gt_4d[..., f_idx]  if gt_4d is not None else None
        else:
            img_3d = img_4d
            gt_3d  = gt_4d

        img_3d = clip_and_norm(img_3d, clip_pct[0], clip_pct[1])
        n_slices = img_3d.shape[2]

        for s_idx in range(n_slices):
            img_slice  = img_3d[:, :, s_idx]
            mask_slice = (gt_3d[:, :, s_idx].astype(np.int64)
                          if gt_3d is not None else np.zeros_like(img_slice, dtype=np.int64))

            img_r, mask_r = resize_slice(img_slice, mask_slice, image_size)

            frame_tag  = f"frame{f_idx + 1:02d}"
            labeled    = gt_4d is not None
            save_name  = f"{patient_id}_{frame_tag}_slice{s_idx:03d}.npz"
            save_path  = Path(out_dir) / save_name

            np.savez_compressed(
                str(save_path),
                image  = img_r[np.newaxis, ...],
                mask   = mask_r,
                meta   = json.dumps({
                    "patient_id": patient_id,
                    "vendor":     vendor,
                    "vendor_name": VENDOR_MAP.get(vendor, vendor),
                    "frame_idx":  f_idx,
                    "slice_idx":  s_idx,
                    "spacing":    spacing,
                    "labeled":    labeled,
                }),
            )
            saved.append(str(save_path))

    return saved


def preprocess_mnms(cfg_path: str = "configs/config.yaml"):
    cfg       = load_cfg(cfg_path)
    raw_root  = Path(cfg["paths"]["mnms_raw"])
    out_root  = Path(cfg["paths"]["mnms_proc"])
    img_size  = cfg["dataset"]["image_size"]
    clip_pct  = cfg["dataset"]["clip_percentile"]
    train_vnd = cfg["dataset"]["mnms_vendors_train"]
    test_vnd  = cfg["dataset"]["mnms_vendors_test"]

    if not raw_root.exists():
        raise FileNotFoundError(f"M&Ms raw directory not found: {raw_root}")

    # Optional CSV for ED/ES
    csv_path = str(raw_root / "M&Ms_Dataset_Information_and_Links.csv")

    all_manifest: dict = {"train": [], "val": [], "test": []}

    # ── Training labelled (vendors A, B) ────────────────────────
    labeled_root = raw_root / "Training" / "Labeled"
    for vendor in sorted(labeled_root.iterdir()) if labeled_root.exists() else []:
        if not vendor.is_dir():
            continue
        vendor_id = vendor.name
        split_name = "train" if vendor_id in train_vnd else "val"

        out_dir = out_root / split_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for pat_dir in sorted(vendor.iterdir()):
            if not pat_dir.is_dir():
                continue
            pid = pat_dir.name
            img_path = str(pat_dir / f"{pid}_sa.nii.gz")
            gt_path  = str(pat_dir / f"{pid}_sa_gt.nii.gz")
            if not Path(img_path).exists():
                continue
            ed, es = get_ed_es_from_csv(csv_path, pid)
            saved  = process_mnms_patient(
                img_path, gt_path, vendor_id,
                str(out_dir), img_size, clip_pct, ed, es,
            )
            all_manifest[split_name].extend(saved)

    # ── Unlabelled (vendors C) – OOD test set ───────────────────
    unlabeled_root = raw_root / "Training" / "Unlabeled"
    for vendor in sorted(unlabeled_root.iterdir()) if unlabeled_root.exists() else []:
        if not vendor.is_dir():
            continue
        vendor_id = vendor.name
        out_dir   = out_root / "ood_unlabeled"
        out_dir.mkdir(parents=True, exist_ok=True)
        for pat_dir in sorted(vendor.iterdir()):
            if not pat_dir.is_dir():
                continue
            pid = pat_dir.name
            img_path = str(pat_dir / f"{pid}_sa.nii.gz")
            if not Path(img_path).exists():
                continue
            ed, es = get_ed_es_from_csv(csv_path, pid)
            saved  = process_mnms_patient(
                img_path, None, vendor_id,
                str(out_dir), img_size, clip_pct, ed, es,
            )

    # ── Official test set (vendors A, B, C, D with labels) ──────
    test_root = raw_root / "Testing"
    if test_root.exists():
        for vendor in sorted(test_root.iterdir()):
            if not vendor.is_dir():
                continue
            vendor_id = vendor.name
            out_dir   = out_root / "test"
            out_dir.mkdir(parents=True, exist_ok=True)
            for pat_dir in sorted(vendor.iterdir()):
                if not pat_dir.is_dir():
                    continue
                pid = pat_dir.name
                img_path = str(pat_dir / f"{pid}_sa.nii.gz")
                gt_path  = str(pat_dir / f"{pid}_sa_gt.nii.gz")
                if not Path(img_path).exists():
                    continue
                ed, es = get_ed_es_from_csv(csv_path, pid)
                saved  = process_mnms_patient(
                    img_path, gt_path, vendor_id,
                    str(out_dir), img_size, clip_pct, ed, es,
                )
                all_manifest["test"].extend(saved)

    # Print summary
    for k, v in all_manifest.items():
        print(f"  [{k}] {len(v)} slices")

    manifest_path = out_root / "manifest.json"
    out_root.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(all_manifest, f, indent=2)
    print(f"Manifest saved → {manifest_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    preprocess_mnms(args.config)
