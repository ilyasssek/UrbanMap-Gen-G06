"""Inference utilities: checkpoint loading (new and legacy), tiled high-resolution inference with
overlap + Hann-window blending, road mask extraction and overlays."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import resize, to_tensor
from .hsv import HSVParams, road_mask_np, road_prob_np
from .models import build_generator

LEGACY_KEYS = ("G_ema", "G", "netG", "generator", "state_dict", "model")


def load_generator(path: str | Path, device="cpu", cfg_override: dict | None = None):
    """Returns (G, cfg). Accepts UrbanMap v3 checkpoints ({'cfg','G_ema' or 'G'}) and legacy
    checkpoints (raw state dict or a dict with netG/G/generator/state_dict). For legacy files the
    architecture is assumed to be the reference unet_256 unless cfg_override says otherwise; missing /
    unexpected keys are reported in cfg['load_report'] (never silently ignored)."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = dict(ck.get("cfg", {})) if isinstance(ck, dict) else {}
    if cfg_override:
        cfg.update(cfg_override)
    sd = None
    if isinstance(ck, dict):
        for k in LEGACY_KEYS:
            if k in ck and isinstance(ck[k], dict):
                sd = ck[k]
                break
        if sd is None and all(torch.is_tensor(v) for v in ck.values()):
            sd = ck
    elif isinstance(ck, torch.nn.Module):
        sd = ck.state_dict()
    if sd is None:
        raise ValueError(f"cannot find generator weights in {path}")
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    cfg.setdefault("generator", "unet_256")
    G = build_generator(cfg)
    res = G.load_state_dict(sd, strict=False)
    cfg["load_report"] = dict(missing=len(res.missing_keys), unexpected=len(res.unexpected_keys))
    if res.missing_keys:
        cfg["load_warning"] = f"{len(res.missing_keys)} missing keys (e.g. {res.missing_keys[:3]})"
    return G.to(device).eval(), cfg


def _hann2d(n: int) -> np.ndarray:
    w = np.hanning(n + 2)[1:-1]
    return np.outer(w, w).astype(np.float32) + 1e-3


@torch.no_grad()
def translate(G, img: np.ndarray, tile: int = 256, overlap: int = 64, device="cpu", batch: int = 8,
              amp: bool = False) -> np.ndarray:
    """img: HxWx3 uint8 at the scale the model expects. Returns generated map HxWx3 uint8.
    Images <= tile are padded (reflect); larger images are processed by overlapping tiles."""
    H, W = img.shape[:2]
    if H < tile or W < tile:
        ph, pw = max(0, tile - H), max(0, tile - W)
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    h, w = img.shape[:2]
    stride = max(1, tile - overlap)
    ys = list(range(0, max(h - tile, 0) + 1, stride))
    xs = list(range(0, max(w - tile, 0) + 1, stride))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w, 1), np.float32)
    win = _hann2d(tile)[..., None] if (len(ys) > 1 or len(xs) > 1) else np.ones((tile, tile, 1), np.float32)
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        t = torch.stack([to_tensor(img[y:y + tile, x:x + tile]) for y, x in chunk]).to(device)
        with torch.autocast(device_type="cuda", enabled=amp and str(device).startswith("cuda")):
            out = G(t).float()
        out = ((out.clamp(-1, 1) + 1) * 127.5).permute(0, 2, 3, 1).cpu().numpy()
        for (y, x), o in zip(chunk, out):
            acc[y:y + tile, x:x + tile] += o * win
            wsum[y:y + tile, x:x + tile] += win
    res = (acc / wsum).round().clip(0, 255).astype(np.uint8)
    return res[:H, :W]


def run_pipeline(G, cfg: dict, aerial: np.ndarray, hsv: HSVParams, scale: float | None = None,
                 tile: int = 256, overlap: int = 64, device="cpu", thr: float | None = None,
                 out_size=None) -> dict:
    """Full UrbanMap pipeline on one aerial image of arbitrary size.
    scale: resampling factor applied before the generator (the Maps models were trained on tiles where
    600 native px -> 256 px, i.e. scale 0.4267 for 'resize' models). Results are returned at the
    original resolution unless out_size is given."""
    H, W = aerial.shape[:2]
    if scale is None:
        scale = cfg.get("infer_scale", 256 / 600)
    if thr is None:
        thr = cfg.get("mask_thr", 0.5)
    sh, sw = max(16, int(round(H * scale))), max(16, int(round(W * scale)))
    x = resize(aerial, (sw, sh)) if (sh, sw) != (H, W) else aerial
    t0 = time.perf_counter()
    gen = translate(G, x, tile=tile, overlap=overlap, device=device)
    dt = time.perf_counter() - t0
    tgt = out_size or (W, H)
    gen_out = resize(gen, tgt)
    mask = road_mask_np(gen_out, hsv, thr=thr)
    return dict(map=gen_out, mask=mask, prob=road_prob_np(gen_out, hsv, 0.05), seconds=dt)


def overlay(aerial: np.ndarray, mask: np.ndarray, color=(255, 40, 40), alpha=0.6, ref: np.ndarray | None = None):
    out = aerial.astype(np.float32).copy()
    if ref is not None:  # TP green, FP red, FN blue
        tp, fp, fn = mask & ref, mask & ~ref, ~mask & ref
        for m, c in ((tp, (40, 220, 40)), (fp, (255, 40, 40)), (fn, (40, 120, 255))):
            out[m] = out[m] * (1 - alpha) + np.array(c) * alpha
    else:
        out[mask] = out[mask] * (1 - alpha) + np.array(color) * alpha
    return out.clip(0, 255).astype(np.uint8)


def load_registry(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))["models"]
