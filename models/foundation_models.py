"""
models/foundation_models.py (v5 - clean rewrite)
Three frozen FM encoders: SAM-Med2D (LV), MedSAM (MYO), DINOv2 (RV).
All output PROJECT_DIM=256. MPS-safe. No bicubic antialias.
"""
from __future__ import annotations
from typing import Dict, Optional, Tuple
import math, os

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_DIM = 256


def freeze(module: nn.Module):
    for p in module.parameters():
        p.requires_grad_(False)
    module.eval()


# ── Frozen projection 1x1 conv ───────────────────────────────────────
class EmbeddingProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = PROJECT_DIM):
        super().__init__()
        if in_dim != out_dim:
            self.proj = nn.Conv2d(in_dim, out_dim, 1, bias=False)
            nn.init.kaiming_normal_(self.proj.weight, mode="fan_out")
            freeze(self.proj)
        else:
            self.proj = nn.Identity()
        self.out_dim = out_dim

    def forward(self, x):
        return self.proj(x)


# ── MPS-safe timm ViT-B fallback ────────────────────────────────────
class TimmViTEncoder(nn.Module):
    OUT_DIM = 768

    def __init__(self, image_size: int = 256):
        super().__init__()
        import timm
        self.patch = 16
        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=True,
            num_classes=0,
            img_size=image_size,       # build at correct size — no dynamic resampling
            dynamic_img_size=False,
        )
        freeze(self.backbone)
        print(f"  [TimmViT] ViT-B/16 img_size={image_size} ✓")

    @property
    def out_dim(self): return self.OUT_DIM

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x3 = x.repeat(1, 3, 1, 1)
        B, _, H, W = x3.shape
        ph, pw = H // self.patch, W // self.patch
        toks = self.backbone.forward_features(x3)
        if isinstance(toks, dict):
            toks = toks.get("x_norm_patchtokens", toks.get("x", toks))
        if toks.dim() == 3:
            toks = toks[:, 1:, :]
        return toks.reshape(B, ph, pw, -1).permute(0, 3, 1, 2)  # [B,768,ph,pw]


# ── SAM pos_embed + rel_pos surgery ─────────────────────────────────
def _load_sam_ckpt(ckpt_path: str, image_size: int):
    """
    Load SAM ViT-B encoder from checkpoint, resizing positional tensors
    to match image_size. Works with any version of segment_anything.
    Uses manual state_dict copy to avoid strict= raising on size mismatch.
    """
    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=None)  # build at default 1024
    enc = sam.image_encoder

    state = torch.load(ckpt_path, map_location="cpu")
    state = state.get("model", state.get("state_dict", state))
    enc_s = {k.replace("image_encoder.", ""): v
             for k, v in state.items() if k.startswith("image_encoder.")}
    if not enc_s:
        enc_s = state  # some checkpoints store encoder keys directly

    tp = image_size // 16  # target patches per side, e.g. 16 for 256px

    # 1. Resize pos_embed [1, h, w, 768] → [1, tp, tp, 768]
    if "pos_embed" in enc_s:
        pe = enc_s["pos_embed"].float()
        if pe.shape[1] != tp or pe.shape[2] != tp:
            pe = pe.permute(0, 3, 1, 2)
            pe = F.interpolate(pe, size=(tp, tp), mode="bilinear", align_corners=False)
            enc_s["pos_embed"] = pe.permute(0, 2, 3, 1)

    # 2. Resize rel_pos tensors
    # Global blocks (2,5,8,11): rel_pos len = 2*tp - 1
    # Local  blocks (others):   rel_pos len = 2*14 - 1 = 27 (window_size=14)
    global_blocks = {2, 5, 8, 11}
    global_len = 2 * tp - 1
    local_len  = 27

    for key in list(enc_s.keys()):
        if "rel_pos_h" not in key and "rel_pos_w" not in key:
            continue
        try:
            bidx = int(key.split("blocks.")[1].split(".")[0])
        except Exception:
            continue
        tlen = global_len if bidx in global_blocks else local_len
        rp   = enc_s[key].float()
        if rp.shape[0] != tlen:
            rp = rp.T.unsqueeze(0)
            rp = F.interpolate(rp, size=tlen, mode="linear", align_corners=False)
            enc_s[key] = rp.squeeze(0).T

    # 3. Manual copy (avoids strict= raising on any residual mismatch)
    msd = enc.state_dict()
    n_loaded = 0
    for k, v in enc_s.items():
        if k in msd and msd[k].shape == v.shape:
            msd[k] = v.to(msd[k].dtype)
            n_loaded += 1
    enc.load_state_dict(msd, strict=True)
    print(f"    SAM encoder: {n_loaded}/{len(msd)} tensors loaded")

    # ── Critical: replace the runtime pos_embed buffer so forward() ──
    # uses the resized tensor, not the default 64x64 one.
    # enc.pos_embed is an nn.Parameter; reassign it directly.
    if "pos_embed" in enc_s:
        with torch.no_grad():
            enc.pos_embed = nn.Parameter(
                enc_s["pos_embed"].to(enc.pos_embed.device).to(enc.pos_embed.dtype)
            )

    return enc


# ── Encoder 1: SAM-Med2D (F_LV) ─────────────────────────────────────
class SAMMed2DEncoder(nn.Module):
    OUT_DIM = 256

    def __init__(self, ckpt_path: str = "", image_size: int = 256):
        super().__init__()
        self._mode = "timm"
        self._out  = self.OUT_DIM

        if ckpt_path and os.path.exists(ckpt_path):
            try:
                self.encoder = _load_sam_ckpt(ckpt_path, image_size)
                freeze(self.encoder)
                self._mode = "sam"
                print(f"  [SAM-Med2D] Loaded ✓")
            except Exception as e:
                print(f"  [SAM-Med2D] Failed: {e}")

        if self._mode == "timm":
            print("  [SAM-Med2D] Using TimmViT fallback")
            fb = TimmViTEncoder(image_size)
            self.encoder = fb
            self._out = fb.OUT_DIM

    @property
    def out_dim(self): return self._out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._mode == "timm":
            return self.encoder(x)
        return self.encoder(x.repeat(1, 3, 1, 1))


# ── Encoder 2: MedSAM (F_MYO) ───────────────────────────────────────
class MedSAMEncoder(nn.Module):
    OUT_DIM = 256

    def __init__(self, ckpt_path: str = "", image_size: int = 256):
        super().__init__()
        self._mode      = "timm"
        self._out       = self.OUT_DIM
        self.image_size = image_size

        # Try local checkpoint
        if ckpt_path and os.path.exists(ckpt_path):
            try:
                self.encoder = _load_sam_ckpt(ckpt_path, image_size)
                freeze(self.encoder)
                self._mode = "sam"
                print(f"  [MedSAM] Local checkpoint loaded ✓")
                return
            except Exception as e:
                print(f"  [MedSAM] Local failed: {e}")

        # Try HuggingFace
        try:
            from transformers import SamModel
            hf = SamModel.from_pretrained("flaviagiammarino/medsam-vit-base")
            self.encoder = hf.vision_encoder
            freeze(self.encoder)
            self._mode = "hf"
            print("  [MedSAM] HuggingFace weights ✓")
            return
        except Exception as e:
            print(f"  [MedSAM] HF failed: {e}")

        # TimmViT fallback
        print("  [MedSAM] Using TimmViT fallback")
        fb = TimmViTEncoder(image_size)
        self.encoder = fb
        self._out = fb.OUT_DIM

    @property
    def out_dim(self): return self._out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape

        if self._mode == "timm":
            return self.encoder(x)

        if self._mode == "sam":
            return self.encoder(x.repeat(1, 3, 1, 1))

        # HF mode: encoder expects 1024x1024
        x3   = x.repeat(1, 3, 1, 1)
        x_hf = F.interpolate(x3, size=(1024, 1024),
                             mode="bilinear", align_corners=False)
        out  = self.encoder(pixel_values=x_hf)
        # last_hidden_state: [B, 4097, 256] — index 0 is CLS
        toks = out.last_hidden_state[:, 1:, :]   # [B, 4096, 256]
        toks = toks.reshape(B, 64, 64, -1).permute(0, 3, 1, 2)  # [B,256,64,64]
        ph, pw = H // 16, W // 16
        return F.interpolate(toks, size=(ph, pw),
                             mode="bilinear", align_corners=False)


# ── Encoder 3: DINOv2 ViT-B/14 (F_RV) ──────────────────────────────
class DINOv2Encoder(nn.Module):
    NATIVE_DIM = 768
    PATCH      = 14

    def __init__(self, image_size: int = 256,
                 variant: str = "dinov2_vitb14", ckpt_path: str = ""):
        super().__init__()
        self._mode      = "timm"
        self.image_size = image_size

        try:
            self.encoder = torch.hub.load(
                "facebookresearch/dinov2", variant,
                pretrained=True, force_reload=False,
            )
            freeze(self.encoder)
            self._mode = "hub"
            print(f"  [DINOv2] {variant} ✓")
        except Exception as e:
            print(f"  [DINOv2] hub failed: {e}")
            try:
                from transformers import Dinov2Model
                self.encoder = Dinov2Model.from_pretrained("facebook/dinov2-base")
                freeze(self.encoder)
                self._mode = "hf"
                print("  [DINOv2] HuggingFace ✓")
            except Exception as e2:
                print(f"  [DINOv2] HF failed: {e2} → TimmViT")
                self.encoder = TimmViTEncoder(image_size)
                self._mode   = "timm"

        self.proj = EmbeddingProjector(
            self.NATIVE_DIM if self._mode != "timm" else self.encoder.OUT_DIM,
            PROJECT_DIM
        )

    @property
    def out_dim(self): return PROJECT_DIM

    def _tokens(self, x3: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x3.shape
        if self._mode == "hub":
            toks = self.encoder.get_intermediate_layers(x3, n=1)[0]
        elif self._mode == "hf":
            toks = self.encoder(pixel_values=x3).last_hidden_state[:, 1:, :]
        else:
            return self.encoder(x3.mean(dim=1, keepdim=True))  # timm path
        n = toks.shape[1]
        h = w = int(math.isqrt(n))
        return toks.reshape(B, h, w, -1).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape

        if self._mode == "timm":
            feat = self.encoder(x)
            return self.proj(feat)

        x3  = x.repeat(1, 3, 1, 1)
        H14 = max((H // self.PATCH) * self.PATCH, self.PATCH)
        W14 = max((W // self.PATCH) * self.PATCH, self.PATCH)
        if H14 != H or W14 != W:
            x3 = F.interpolate(x3, size=(H14, W14),
                               mode="bilinear", align_corners=False)
        feat = self._tokens(x3)
        feat = self.proj(feat)
        return F.interpolate(feat, size=(H // 16, W // 16),
                             mode="bilinear", align_corners=False)


# ── Shared trainable decoder ─────────────────────────────────────────
class LightSegDecoder(nn.Module):
    def __init__(self, in_dim: int = PROJECT_DIM, target_size: int = 256):
        super().__init__()
        mid = max(in_dim // 2, 64)
        self.target_size = target_size
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, mid, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid), nn.ReLU(True),
            nn.Conv2d(mid, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64), nn.ReLU(True),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(feat, size=(self.target_size, self.target_size),
                           mode="bilinear", align_corners=False)
        return self.net(up)


# ── Per-structure agent ──────────────────────────────────────────────
ENCODER_REGISTRY = {
    "sam_med2d": SAMMed2DEncoder,
    "medsam":    MedSAMEncoder,
    "dinov2":    DINOv2Encoder,
}

class FoundationModelAgent(nn.Module):
    def __init__(self, structure_name: str, class_idx: int,
                 encoder_type: str, encoder_cfg: dict, image_size: int = 256):
        super().__init__()
        self.structure_name = structure_name
        self.class_idx      = class_idx

        enc_cls = ENCODER_REGISTRY.get(encoder_type)
        if enc_cls is None:
            raise ValueError(f"Unknown encoder: {encoder_type}. "
                             f"Options: {list(ENCODER_REGISTRY)}")

        kw = {"image_size": image_size}
        if encoder_type == "dinov2":
            kw["variant"]   = encoder_cfg.get("variant", "dinov2_vitb14")
            kw["ckpt_path"] = encoder_cfg.get("ckpt_path", "")
        else:
            kw["ckpt_path"] = encoder_cfg.get("ckpt_path", "")

        self.encoder = enc_cls(**kw)
        enc_out = getattr(self.encoder, "out_dim", PROJECT_DIM)
        self._proj = (EmbeddingProjector(enc_out, PROJECT_DIM)
                      if enc_out != PROJECT_DIM else nn.Identity())
        self.decoder = LightSegDecoder(PROJECT_DIM, image_size)
        print(f"  Agent[{structure_name}] {encoder_type} → dim={PROJECT_DIM}")

    @property
    def out_dim(self): return PROJECT_DIM

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            emb = self.encoder(x)
            emb = self._proj(emb)
        return emb, self.decoder(emb)


# ── Public entry point ───────────────────────────────────────────────
DEFAULT_AGENT_ENCODERS = {
    "LV":  {"type": "sam_med2d", "ckpt_path": "pretrained/sam_med2d_b.pth"},
    "MYO": {"type": "medsam",    "ckpt_path": "pretrained/medsam_vit_b.pth"},
    "RV":  {"type": "dinov2",    "variant":   "dinov2_vitb14"},
}
STRUCTURE_CLASS_IDX = {"LV": 1, "MYO": 2, "RV": 3}


class MultiAgentFM(nn.Module):
    def __init__(self, cfg: Optional[dict] = None,
                 image_size: int = 256, ckpt_path: Optional[str] = None):
        super().__init__()
        agent_cfgs = dict((cfg or {}).get("agents", DEFAULT_AGENT_ENCODERS))
        if ckpt_path:
            agent_cfgs["LV"] = dict(agent_cfgs.get("LV", {}))
            agent_cfgs["LV"]["ckpt_path"] = ckpt_path

        print("[MultiAgentFM] Building three-backbone agent system …")
        self.agents = nn.ModuleDict({
            name: FoundationModelAgent(
                structure_name = name,
                class_idx      = STRUCTURE_CLASS_IDX[name],
                encoder_type   = agent_cfgs.get(name, DEFAULT_AGENT_ENCODERS[name]).get("type", "sam_med2d"),
                encoder_cfg    = agent_cfgs.get(name, DEFAULT_AGENT_ENCODERS[name]),
                image_size     = image_size,
            ) for name in ["LV", "MYO", "RV"]
        })
        print(f"[MultiAgentFM] Ready. Unified emb_dim={PROJECT_DIM}")

    def forward(self, x: torch.Tensor) -> Tuple[Dict, Dict]:
        embeddings, logits = {}, {}
        for name, agent in self.agents.items():
            emb, log         = agent(x)
            embeddings[name] = emb
            logits[name]     = log
        return embeddings, logits

    def get_embedding_dim(self) -> int:
        return PROJECT_DIM
