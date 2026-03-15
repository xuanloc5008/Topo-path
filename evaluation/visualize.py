"""
evaluation/visualize.py
=======================
Visualisation utilities for TopoPath outputs.

Produces:
  1. Overlay:  image + GT + prediction (side by side)
  2. Uncertainty map: per-structure vacuity heat-maps
  3. Gate weight map: W_c visualisation
  4. Topology repair diff: raw vs. repaired mask highlight
  5. Full grid summary figure
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional, Dict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap


# ── Color scheme (0=BG, 1=LV, 2=MYO, 3=RV) ──────────────────────
CLASS_COLORS  = np.array([
    [0.0,  0.0,  0.0,  0.0],   # BG     – transparent
    [0.2,  0.6,  1.0,  0.7],   # LV     – blue
    [1.0,  0.5,  0.1,  0.7],   # MYO    – orange
    [0.2,  0.85, 0.35, 0.7],   # RV     – green
])
CLASS_LABELS  = ["BG", "LV", "MYO", "RV"]
SEG_CMAP      = ListedColormap(CLASS_COLORS)


# ────────────────────────────────────────────────────────────────────
# Overlay: image + seg mask
# ────────────────────────────────────────────────────────────────────

def overlay_mask(
    image:   np.ndarray,   # [H, W]  float  ∈ [0, 1]
    mask:    np.ndarray,   # [H, W]  int
    alpha:   float = 0.45,
    ax:      Optional[plt.Axes] = None,
    title:   str   = "",
):
    """Draw a segmentation overlay onto a matplotlib axis."""
    if ax is None:
        _, ax = plt.subplots()
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    rgba_mask = CLASS_COLORS[mask.astype(int)]
    rgba_mask[..., 3] = np.where(mask > 0, alpha, 0)
    ax.imshow(rgba_mask)
    if title:
        ax.set_title(title, fontsize=9)
    ax.axis("off")
    return ax


# ────────────────────────────────────────────────────────────────────
# Summary grid figure
# ────────────────────────────────────────────────────────────────────

def plot_sample(
    image:        np.ndarray,             # [H, W]
    gt:           np.ndarray,             # [H, W]
    pred_raw:     np.ndarray,             # [H, W]
    pred_repaired: Optional[np.ndarray],  # [H, W]
    vacuities:    Optional[Dict[str, np.ndarray]] = None,  # {name: [H, W]}
    gate_weights: Optional[Dict[str, np.ndarray]] = None,  # {name: [H, W]}
    out_path:     Optional[str] = None,
    show:         bool = False,
) -> plt.Figure:
    """
    7-panel summary figure for one slice:
      [Image | GT | Pred Raw | Pred Repaired | Vac LV | Vac MYO | Vac RV]
    """
    n_cols   = 4 + (3 if vacuities else 0)
    fig, axs = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 3.2))

    overlay_mask(image, gt,           ax=axs[0], title="Ground Truth")
    overlay_mask(image, pred_raw,     ax=axs[1], title="Prediction (raw)")
    overlay_mask(image, pred_raw,     ax=axs[2], title="Pred (raw, no-overlay)")
    axs[2].imshow(pred_raw, cmap=SEG_CMAP, vmin=0, vmax=3, alpha=0.9)

    if pred_repaired is not None:
        overlay_mask(image, pred_repaired, ax=axs[3], title="Pred (repaired)")
    else:
        axs[3].axis("off")

    # Diff: pixels changed by repair
    if pred_repaired is not None:
        diff = (pred_repaired != pred_raw).astype(np.uint8)
        axs[3].imshow(np.ma.masked_where(diff == 0, diff),
                      cmap="Reds", vmin=0, vmax=1, alpha=0.6)

    # Vacuity maps
    if vacuities:
        for i, (name, vac) in enumerate(vacuities.items()):
            ax = axs[4 + i]
            im = ax.imshow(vac, cmap="plasma", vmin=0, vmax=1)
            ax.set_title(f"Vacuity {name}", fontsize=9)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Legend
    patches = [mpatches.Patch(color=CLASS_COLORS[i, :3], label=CLASS_LABELS[i])
               for i in range(1, 4)]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02), fontsize=8)

    plt.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig


# ────────────────────────────────────────────────────────────────────
# Batch visualisation (call from eval script)
# ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def visualize_batch(
    model,
    loader,
    device:    torch.device,
    out_dir:   str,
    n_samples: int = 16,
    apply_repair: bool = True,
):
    """
    Sample n_samples batches, run model.predict(), and save summary figures.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    saved = 0

    for batch in loader:
        if saved >= n_samples:
            break

        x      = batch["image"].to(device)
        target = batch["mask"].to(device)

        out    = model.predict(x, apply_topo_repair=apply_repair)

        for b in range(x.shape[0]):
            if saved >= n_samples:
                break

            img_np  = x[b, 0].cpu().numpy()
            gt_np   = target[b].cpu().numpy()
            raw_np  = out["pred_class"][b].cpu().numpy()
            rep_np  = out["pred_repaired"][b].cpu().numpy()

            vacs = {}
            for name in ["LV", "MYO", "RV"]:
                key = f"vacuity_{name}"
                if key in out:
                    vacs[name] = out[key][b, 0].cpu().numpy()

            plot_sample(
                img_np, gt_np, raw_np, rep_np,
                vacuities = vacs if vacs else None,
                out_path  = str(out_dir / f"sample_{saved:04d}.png"),
            )
            saved += 1

    print(f"[Viz] Saved {saved} sample figures → {out_dir}")


# ────────────────────────────────────────────────────────────────────
# Topology repair GIF (for papers / presentations)
# ────────────────────────────────────────────────────────────────────

def plot_repair_sequence(
    binary_mask:   np.ndarray,          # [H, W]  initial broken mask
    repaired_mask: np.ndarray,          # [H, W]
    path_pixels:   list,                # list of (r, c) tuples
    out_path:      str,
    title:         str = "Topology Repair",
):
    """Static 3-panel: broken | repair path | repaired."""
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.5))

    cmap_bin = plt.cm.Blues

    axs[0].imshow(binary_mask, cmap=cmap_bin, vmin=0, vmax=1)
    axs[0].set_title("Broken mask  (β₀ > 1)", fontsize=9)
    axs[0].axis("off")

    overlay = np.stack([binary_mask] * 3, axis=-1).astype(float) * 0.4
    for (r, c) in path_pixels:
        if 0 <= r < overlay.shape[0] and 0 <= c < overlay.shape[1]:
            overlay[r, c] = [1.0, 0.2, 0.2]   # red repair path
    axs[1].imshow(overlay, vmin=0, vmax=1)
    axs[1].set_title("BiRRT repair path", fontsize=9)
    axs[1].axis("off")

    axs[2].imshow(repaired_mask, cmap=cmap_bin, vmin=0, vmax=1)
    axs[2].set_title("Repaired  (β₀ = 1)", fontsize=9)
    axs[2].axis("off")

    fig.suptitle(title, fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Repair figure → {out_path}")
