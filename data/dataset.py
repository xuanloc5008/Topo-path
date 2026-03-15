"""
data/dataset.py
PyTorch Dataset classes for ACDC and M&Ms.
"""

import json, random
from pathlib import Path
from typing import Optional, List
import numpy as np
import torch
from torch.utils.data import Dataset


class CardiacSliceDataset(Dataset):
    def __init__(self, root_dir, split="train", manifest=None,
                 transform=None, max_samples=None):
        self.root      = Path(root_dir)
        self.split     = split
        self.transform = transform

        if manifest and Path(manifest).exists():
            with open(manifest) as f:
                mf = json.load(f)
            self.files = [Path(p) for p in mf.get(split, [])]
        else:
            split_dir  = self.root / split
            self.files = sorted(split_dir.glob("*.npz"))

        if max_samples:
            self.files = self.files[:max_samples]

        if len(self.files) == 0:
            raise RuntimeError(
                f"No .npz files found for split='{split}' in {root_dir}"
            )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data  = np.load(self.files[idx], allow_pickle=True)
        image = torch.from_numpy(data["image"].copy())
        mask  = torch.from_numpy(data["mask"].copy()).long()
        try:
            meta = json.loads(str(data["meta"]))
        except Exception:
            meta = {"path": str(self.files[idx])}

        sample = {"image": image, "mask": mask, "meta": meta}
        if self.transform:
            sample = self.transform(sample)
        return sample


class CombinedCardiacDataset(Dataset):
    def __init__(self, datasets: List[Dataset]):
        self.datasets = datasets
        self.lengths  = [len(d) for d in datasets]
        self.offsets  = [0] + list(np.cumsum(self.lengths[:-1]))

    def __len__(self):
        return sum(self.lengths)

    def __getitem__(self, idx):
        for ds_idx, (offset, length) in enumerate(zip(self.offsets, self.lengths)):
            if idx < offset + length:
                return self.datasets[ds_idx][idx - offset]
        raise IndexError(idx)


# ── Picklable transform classes (required for num_workers > 0) ──────

class TrainTransform:
    """Random flips, rotations, gamma, and noise. Fully picklable."""

    def __call__(self, sample: dict) -> dict:
        image = sample["image"].unsqueeze(0)   # [1, 1, H, W]
        mask  = sample["mask"].unsqueeze(0).unsqueeze(0).float()
        stacked = torch.cat([image, mask], dim=1)  # [1, 2, H, W]

        if random.random() < 0.5:
            stacked = torch.flip(stacked, dims=[-1])
        if random.random() < 0.5:
            stacked = torch.flip(stacked, dims=[-2])
        k = random.randint(0, 3)
        if k > 0:
            stacked = torch.rot90(stacked, k=k, dims=[-2, -1])

        image = stacked[:, 0:1]
        mask  = stacked[:, 1:2].long().squeeze(0).squeeze(0)

        # Gamma
        gamma = random.uniform(0.7, 1.5)
        image = torch.clamp(image, 1e-6, 1.0) ** gamma

        # Noise
        if random.random() < 0.3:
            image = torch.clamp(image + torch.randn_like(image) * 0.02, 0, 1)

        sample = dict(sample)
        sample["image"] = image.squeeze(0)
        sample["mask"]  = mask
        return sample


class ValTransform:
    """Identity transform for validation."""
    def __call__(self, sample: dict) -> dict:
        return sample


def get_train_transform(image_size: int = 256):
    return TrainTransform()


def get_val_transform():
    return ValTransform()
