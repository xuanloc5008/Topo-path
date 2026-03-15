"""
data/preprocess_acdc.py
=======================
ACDC pre-processing pipeline.

Structure expected on disk (after unzipping the official download):
  <acdc_raw>/
    training/
      patient001/
        patient001_frame01.nii.gz    (full 4-D or individual frames)
        patient001_frame01_gt.nii.gz
        patient001_frame12.nii.gz
        patient001_frame12_gt.nii.gz
        Info.cfg
      patient002/ ...
    testing/
      ...  (no GT in the public test set – ignored here)

Output layout written to <acdc_proc>/:
  train/
    patient001_frame01_slice04.npz   (keys: image, mask, meta)
    ...
  val/  test/

Each .npz contains:
  image : float32 [1, H, W]  intensity-normalized
  mask  : int64   [H, W]     0=BG 1=LV 2=MYO 3=RV
  meta  : dict   {patient_id, frame_idx, slice_idx, spacing}
"""

import os, glob, json, random, configparser
from pathlib import Path
from typing import Tuple, List

import numpy as np
import nibabel as nib
from scipy.ndimage import zoom
from skimage.transform import resize
import yaml


# ────────────────────────────────────────────────────────────────────
# helpers
# ────────────────────────────────────────────────────────────────────

def load_cfg(cfg_path: str) -> dict:
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def read_nifti(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (data, affine).  data shape: (X, Y, Z) or (X, Y, Z, T)."""
    nii = nib.load(path)
    return nii.get_fdata(dtype=np.float32), nii.affine


def clip_and_norm(img: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    lo, hi = np.percentile(img, lo_pct), np.percentile(img, hi_pct)
    img = np.clip(img, lo, hi)
    if hi > lo:
        img = (img - lo) / (hi - lo)
    return img.astype(np.float32)


def resize_slice(img_2d: np.ndarray, mask_2d: np.ndarray,
                 target: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    img_r  = resize(img_2d,  (target, target), order=3, anti_aliasing=True, preserve_range=True)
    mask_r = resize(mask_2d, (target, target), order=0, anti_aliasing=False, preserve_range=True)
    return img_r.astype(np.float32), mask_r.astype(np.int64)


def read_info_cfg(info_path: str) -> dict:
    """
    Parse ACDC Info.cfg to get ED/ES frame indices.
    ACDC cfg files have no section header (plain 'key: value' lines),
    so we parse them manually instead of using configparser.
    """
    result = {"ed_frame": 1, "es_frame": 1}
    try:
        with open(info_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                for sep in (":", "="):
                    if sep in line:
                        key, _, val = line.partition(sep)
                        key = key.strip().upper()
                        val = val.strip()
                        if key == "ED":
                            result["ed_frame"] = int(val)
                        elif key == "ES":
                            result["es_frame"] = int(val)
                        break
    except Exception:
        pass
    return result


# ────────────────────────────────────────────────────────────────────
# main preprocessing
# ────────────────────────────────────────────────────────────────────

def process_patient(patient_dir: str, out_dir: str, image_size: int = 256,
                    clip_pct: Tuple = (1, 99)) -> List[str]:
    """
    Process one ACDC patient folder.
    Returns list of saved .npz paths.
    """
    patient_dir = Path(patient_dir)
    patient_id  = patient_dir.name                 # e.g. "patient001"
    saved       = []

    # Find all labelled frames (have _gt.nii.gz)
    gt_files = sorted(patient_dir.glob("*_gt.nii.gz"))
    if not gt_files:
        return saved

    # Read Info.cfg for metadata (optional)
    info_path = patient_dir / "Info.cfg"
    info_meta = read_info_cfg(str(info_path)) if info_path.exists() else {}

    for gt_path in gt_files:
        # corresponding image file
        img_path = Path(str(gt_path).replace("_gt.nii.gz", ".nii.gz"))
        if not img_path.exists():
            continue

        frame_tag = img_path.stem.replace(".nii", "")   # "patient001_frame01"
        frame_idx = int(frame_tag.split("frame")[-1]) if "frame" in frame_tag else 0

        img_3d, affine = read_nifti(str(img_path))   # (X, Y, Z)
        gt_3d,  _      = read_nifti(str(gt_path))

        # Make sure shape is (H, W, Z)
        if img_3d.ndim == 4:
            img_3d = img_3d[..., 0]   # take first temporal frame if 4-D
        if gt_3d.ndim  == 4:
            gt_3d  = gt_3d[..., 0]

        # Pixel spacing from affine diagonal (in-plane)
        spacing = float(np.abs(affine[0, 0]))

        # Normalize whole volume first
        img_3d = clip_and_norm(img_3d, clip_pct[0], clip_pct[1])

        n_slices = img_3d.shape[2]
        for s_idx in range(n_slices):
            img_slice  = img_3d[:, :, s_idx]
            mask_slice = gt_3d[:, :, s_idx].astype(np.int64)

            # Skip blank slices (no annotation at all)
            if mask_slice.max() == 0 and img_slice.max() < 0.05:
                continue

            img_r, mask_r = resize_slice(img_slice, mask_slice, image_size)

            save_name = f"{patient_id}_{frame_tag}_slice{s_idx:03d}.npz"
            save_path = Path(out_dir) / save_name
            np.savez_compressed(
                str(save_path),
                image=img_r[np.newaxis, ...],        # [1, H, W]
                mask=mask_r,                          # [H, W]
                meta=json.dumps({
                    "patient_id": patient_id,
                    "frame_tag":  frame_tag,
                    "frame_idx":  frame_idx,
                    "slice_idx":  s_idx,
                    "spacing":    spacing,
                    **info_meta,
                }),
            )
            saved.append(str(save_path))

    return saved


def preprocess_acdc(cfg_path: str = "configs/config.yaml"):
    cfg     = load_cfg(cfg_path)
    raw_dir = Path(cfg["paths"]["acdc_raw"]) / "training"
    out_root = Path(cfg["paths"]["acdc_proc"])
    img_size = cfg["dataset"]["image_size"]
    clip_pct = cfg["dataset"]["clip_percentile"]
    split    = cfg["dataset"]["acdc_split"]

    if not raw_dir.exists():
        raise FileNotFoundError(f"ACDC raw directory not found: {raw_dir}")

    patient_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()])
    n_patients   = len(patient_dirs)
    print(f"Found {n_patients} ACDC patients.")

    # Deterministic split (sorted order → reproducible)
    random.seed(42)
    indices = list(range(n_patients))
    random.shuffle(indices)

    n_train = split["train"]
    n_val   = split["val"]

    train_idx = indices[:n_train]
    val_idx   = indices[n_train : n_train + n_val]
    test_idx  = indices[n_train + n_val:]

    splits = {"train": train_idx, "val": val_idx, "test": test_idx}

    all_manifest = {}
    for split_name, idx_list in splits.items():
        out_dir = out_root / split_name
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in idx_list:
            pat_dir = patient_dirs[i]
            paths   = process_patient(str(pat_dir), str(out_dir), img_size, clip_pct)
            all_manifest.setdefault(split_name, []).extend(paths)
        print(f"  [{split_name}] {len(all_manifest.get(split_name, []))} slices.")

    # Save manifest
    manifest_path = out_root / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(all_manifest, f, indent=2)
    print(f"Manifest saved → {manifest_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    preprocess_acdc(args.config)
