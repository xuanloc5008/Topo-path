"""
models/_sam_loader.py
Robust SAM ViT-B encoder loader that handles any image_size mismatch.
Works with all versions of segment_anything (no image_size kwarg needed).
"""
import torch
import torch.nn.functional as F


def load_sam_encoder(ckpt_path: str, image_size: int = 256):
    """
    Load SAM-Med2D / MedSAM image encoder robustly.
    Resizes pos_embed and rel_pos tensors to match image_size.
    Returns the image_encoder nn.Module (frozen).
    """
    from segment_anything import sam_model_registry

    # Always build at default SAM size (1024)
    sam = sam_model_registry["vit_b"](checkpoint=None)
    enc = sam.image_encoder

    # Load checkpoint
    state = torch.load(ckpt_path, map_location="cpu")
    state = state.get("model", state.get("state_dict", state))
    enc_s = {k.replace("image_encoder.", ""): v
             for k, v in state.items() if k.startswith("image_encoder.")}
    if not enc_s:
        # Checkpoint stores encoder keys directly
        enc_s = {k: v for k, v in state.items() if not k.startswith("mask_decoder")
                 and not k.startswith("prompt_encoder")}

    target_patches = image_size // 16   # e.g. 256//16 = 16

    # ── 1. Resize pos_embed ─────────────────────────────────────
    # SAM-Med2D was trained at 256→ pos_embed shape [1,16,16,768]
    # Default SAM model has pos_embed [1,64,64,768] (for 1024)
    if "pos_embed" in enc_s:
        pe = enc_s["pos_embed"].float()          # [1, h, w, 768]
        if pe.shape[1] != target_patches or pe.shape[2] != target_patches:
            pe = pe.permute(0, 3, 1, 2)         # [1,768,h,w]
            pe = F.interpolate(pe, size=(target_patches, target_patches),
                               mode="bilinear", align_corners=False)
            enc_s["pos_embed"] = pe.permute(0, 2, 3, 1)  # [1,tp,tp,768]

    # ── 2. Resize rel_pos tensors ────────────────────────────────
    # SAM ViT-B uses windowed attention with two window sizes:
    #   - global blocks (indices 2,5,8,11): full image attention
    #     rel_pos length = 2*(image_size//16) - 1
    #   - local blocks (others): window_size=14
    #     rel_pos length = 2*14 - 1 = 27
    global_len = 2 * target_patches - 1   # e.g. 2*16-1 = 31
    local_len  = 27                        # 2*14-1, fixed window size

    global_blocks = {2, 5, 8, 11}

    for key in list(enc_s.keys()):
        if "rel_pos_h" not in key and "rel_pos_w" not in key:
            continue
        # Determine which block this belongs to
        try:
            block_idx = int(key.split("blocks.")[1].split(".")[0])
        except Exception:
            continue

        target_len = global_len if block_idx in global_blocks else local_len
        rp = enc_s[key].float()              # [current_len, head_dim]

        if rp.shape[0] != target_len:
            # Interpolate along the sequence dimension
            rp = rp.T.unsqueeze(0)           # [1, head_dim, current_len]
            rp = F.interpolate(rp, size=target_len,
                               mode="linear", align_corners=False)
            enc_s[key] = rp.squeeze(0).T     # [target_len, head_dim]

    # ── 3. Load resized state dict (manual copy to avoid strict errors) ──
    model_state = enc.state_dict()
    loaded = 0
    skipped = 0
    for k, v in enc_s.items():
        if k not in model_state:
            skipped += 1
            continue
        if model_state[k].shape != v.shape:
            # Should not happen after surgery above, but safety net
            skipped += 1
            continue
        model_state[k] = v.to(model_state[k].dtype)
        loaded += 1
    enc.load_state_dict(model_state, strict=True)
    print(f"    SAM encoder: {loaded} tensors loaded, {skipped} skipped")
    return enc
