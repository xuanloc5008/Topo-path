"""
training/train.py
=================
TopoPath training script.

Phase 1  (epochs 1–N):
  Train FM decoders + all PEFT heads end-to-end.
  Frozen: FM encoders.
  Trainable: decoders, EvidentialHeads, TopoHeads.
  DomainHeads are fitted separately after Phase 1.

Phase 2  (after fitting domain heads):
  Fine-tune for additional epochs with the full loss.

Run:
    python -m training.train --config configs/config.yaml
"""

from __future__ import annotations
import argparse, os, time, json, math
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import yaml

from data.dataset      import CardiacSliceDataset, get_train_transform, get_val_transform
from models.topopath   import TopoPath
from training.losses   import TopoPathLoss
from evaluation.metrics import compute_dice, compute_hd95


# ────────────────────────────────────────────────────────────────────
# Utilities
# ────────────────────────────────────────────────────────────────────

def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloaders(cfg: dict):
    img_size   = cfg["dataset"]["image_size"]
    train_t    = get_train_transform(img_size)
    val_t      = get_val_transform()
    bs         = cfg["training"]["batch_size"]

    acdc_manifest = str(Path(cfg["paths"]["acdc_proc"]) / "manifest.json")

    train_ds = CardiacSliceDataset(
        cfg["paths"]["acdc_proc"], split="train",
        manifest=acdc_manifest, transform=train_t,
    )
    val_ds   = CardiacSliceDataset(
        cfg["paths"]["acdc_proc"], split="val",
        manifest=acdc_manifest, transform=val_t,
    )

    import platform
    nw = 0 if platform.system() == 'Darwin' else 4
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,
                          num_workers=nw, pin_memory=False, drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=bs, shuffle=False,
                          num_workers=0, pin_memory=False)

    print(f"  Train: {len(train_ds)} slices, Val: {len(val_ds)} slices")
    return train_dl, val_dl


def build_model(cfg: dict, device: torch.device) -> TopoPath:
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
    return model


def build_optimizer_scheduler(model: TopoPath, cfg: dict, steps_per_epoch: int):
    lr      = cfg["training"]["lr"]
    wd      = cfg["training"]["weight_decay"]
    epochs  = cfg["training"]["epochs"]
    warmup  = cfg["training"]["warmup_epochs"]

    # Only train non-frozen parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"  Trainable params: {sum(p.numel() for p in trainable_params):,}")

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd)

    def lr_lambda(step):
        epoch    = step / steps_per_epoch
        if epoch < warmup:
            return epoch / warmup
        progress = (epoch - warmup) / (epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, scheduler


# ────────────────────────────────────────────────────────────────────
# Training epoch
# ────────────────────────────────────────────────────────────────────

def train_epoch(
    model:     TopoPath,
    loader:    DataLoader,
    loss_fn:   TopoPathLoss,
    opt:       torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler:    GradScaler,
    device:    torch.device,
    epoch:     int,
    total_epochs: int,
    grad_clip: float,
    writer:    SummaryWriter,
    global_step: int,
) -> int:
    model.train()
    total_loss = 0.0

    for batch in loader:
        x      = batch["image"].to(device, non_blocking=True)   # [B, 1, H, W]
        target = batch["mask"].to(device, non_blocking=True)    # [B, H, W]

        opt.zero_grad(set_to_none=True)

        with autocast(enabled=scaler.is_enabled()):
            outputs = model(x, mask=target, epoch=epoch, total_epochs=total_epochs)
            losses  = loss_fn(outputs, target, epoch, total_epochs)
            loss    = losses["total"]

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()
        scheduler.step()

        total_loss  += loss.item()
        global_step += 1

        # Log sub-losses
        if global_step % 50 == 0:
            for k, v in losses.items():
                writer.add_scalar(f"train/{k}", v.item(), global_step)
            writer.add_scalar("train/lr",
                              scheduler.get_last_lr()[0], global_step)

    avg_loss = total_loss / len(loader)
    print(f"  Train loss: {avg_loss:.4f}")
    return global_step


# ────────────────────────────────────────────────────────────────────
# Validation epoch
# ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def val_epoch(
    model:   TopoPath,
    loader:  DataLoader,
    loss_fn: TopoPathLoss,
    device:  torch.device,
    epoch:   int,
    writer:  SummaryWriter,
) -> Dict[str, float]:
    model.eval()
    all_dsc, all_hd95 = [], []
    total_loss = 0.0

    for batch in loader:
        x      = batch["image"].to(device)
        target = batch["mask"].to(device)

        outputs = model(x, mask=target)
        losses  = loss_fn(outputs, target)
        total_loss += losses["total"].item()

        # Compute metrics
        pred = outputs["pred_class"].cpu().numpy()
        gt   = target.cpu().numpy()

        for b in range(x.shape[0]):
            for c in [1, 2, 3]:
                pm = (pred[b] == c).astype(np.uint8)
                gm = (gt[b]   == c).astype(np.uint8)
                if gm.sum() == 0:
                    continue
                all_dsc.append(compute_dice(pm, gm))
                all_hd95.append(compute_hd95(pm, gm))

    avg_loss = total_loss / len(loader)
    avg_dsc  = float(np.mean(all_dsc))  if all_dsc  else 0.0
    avg_hd95 = float(np.mean(all_hd95)) if all_hd95 else 0.0

    writer.add_scalar("val/loss", avg_loss, epoch)
    writer.add_scalar("val/dsc",  avg_dsc,  epoch)
    writer.add_scalar("val/hd95", avg_hd95, epoch)

    print(f"  Val   loss: {avg_loss:.4f}  DSC: {avg_dsc:.4f}  HD95: {avg_hd95:.2f}")
    return {"loss": avg_loss, "dsc": avg_dsc, "hd95": avg_hd95}


# ────────────────────────────────────────────────────────────────────
# Domain head fitting
# ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def fit_domain_heads(model: TopoPath, loader: DataLoader, device: torch.device):
    """Accumulate FM embeddings and fit Mahalanobis statistics."""
    model.eval()
    emb_batches = {"LV": [], "MYO": [], "RV": []}
    mask_batches = []

    print("[Train] Fitting DomainHead statistics …")
    for batch in loader:
        x      = batch["image"].to(device)
        target = batch["mask"].to(device)
        embeddings, _ = model.fm(x)
        for name in ["LV", "MYO", "RV"]:
            emb_batches[name].append(embeddings[name].cpu())
        mask_batches.append(target.cpu())

    model.fit_domain_heads(emb_batches, mask_batches)


# ────────────────────────────────────────────────────────────────────
# Main training loop
# ────────────────────────────────────────────────────────────────────

def train(cfg_path: str = "configs/config.yaml"):
    cfg    = load_cfg(cfg_path)
    seed   = cfg["project"]["seed"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # Directories
    ckpt_dir = Path(cfg["paths"]["checkpoints"]); ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir  = Path(cfg["paths"]["logs"]);         log_dir.mkdir(parents=True, exist_ok=True)
    writer   = SummaryWriter(str(log_dir))

    # Data
    print("[Data] Building dataloaders …")
    train_dl, val_dl = build_dataloaders(cfg)

    # Model
    print("[Model] Building TopoPath …")
    model   = build_model(cfg, device)

    # Loss
    lw      = cfg["training"]["loss_weights"]
    loss_fn = TopoPathLoss(
        w_dice        = lw["dice"],
        w_ce          = lw["ce"],
        w_evidential  = lw["evidential"],
        w_topo        = lw["topo"],
        w_contrastive = lw["contrastive"],
        lambda_u      = cfg["heads"]["evidential"]["lambda_u"],
    )

    # Optimiser
    epochs     = cfg["training"]["epochs"]
    grad_clip  = cfg["training"]["grad_clip"]
    use_amp    = cfg["training"]["amp"] and torch.cuda.is_available() and str(device) != 'cpu' and str(device) != 'cpu'
    scaler     = GradScaler(enabled=use_amp)
    opt, sched = build_optimizer_scheduler(model, cfg, len(train_dl))

    best_dsc     = 0.0
    no_improve   = 0
    global_step  = 0
    save_every   = cfg["training"]["save_every"]

    print(f"[Train] Starting {epochs} epochs …")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        print(f"\nEpoch {epoch}/{epochs}")

        global_step = train_epoch(
            model, train_dl, loss_fn, opt, sched, scaler,
            device, epoch, epochs, grad_clip, writer, global_step,
        )

        val_metrics = val_epoch(model, val_dl, loss_fn, device, epoch, writer)

        # Save best checkpoint
        if val_metrics["dsc"] > best_dsc:
            best_dsc = val_metrics["dsc"]
            no_improve = 0
            torch.save(
                {"epoch": epoch, "model": model.state_dict(),
                 "opt": opt.state_dict(), "dsc": best_dsc},
                str(ckpt_dir / "best.pth"),
            )
            print(f"  ✓ Best checkpoint saved (DSC={best_dsc:.4f})")
        else:
            no_improve += 1
            print(f"  No improvement for {no_improve} epoch(s)")

        # Periodic save
        if epoch % save_every == 0:
            torch.save(
                {"epoch": epoch, "model": model.state_dict()},
                str(ckpt_dir / f"epoch{epoch:03d}.pth"),
            )

        print(f"  Epoch time: {time.time()-t0:.1f}s")

        # Early stopping
        patience = cfg["training"].get("early_stopping", 999)
        if no_improve >= patience:
            print(f"\n  Early stopping triggered after {patience} epochs without improvement.")
            print(f"  Best DSC = {best_dsc:.4f} at a previous epoch.")
            break

    # After training: fit domain heads on full training set
    fit_domain_heads(model, train_dl, device)
    torch.save({"model": model.state_dict()},
               str(ckpt_dir / "final_with_domain.pth"))
    print(f"[Train] Done.  Best DSC = {best_dsc:.4f}")
    writer.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    train(args.config)
