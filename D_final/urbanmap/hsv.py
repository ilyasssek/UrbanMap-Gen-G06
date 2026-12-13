"""Road extraction from stylised (Google-Maps-like) map tiles.

One single colour rule is implemented twice, with *identical* formulas:
  * ``road_prob_np``    — NumPy, used to build reference masks and to read generated maps;
  * ``road_prob_torch`` — PyTorch, differentiable (sigmoid soft thresholds), used inside the
                          continuity loss of variant C / final model (fiche 06, option
                          "seuillage colorimetrique doux par sigmoide").

Rule (all channels in [0, 1]):
  V = max(R,G,B), S = (max-min)/max
  white roads  : V >= v_white  and S <= s_white
  yellow/orange: R is the max channel, hue h = 60*(G-B)/(max-min) in [h_lo, h_hi] degrees,
                 S >= s_color and V >= v_color
  road = white OR coloured

A hard mask is the soft probability with a tiny temperature, thresholded at 0.5, followed by an
optional morphological clean-up (close / open / small-component removal). All parameters live in a
JSON file calibrated on manually annotated *validation* tiles (scripts/calibrate_hsv.py), never on test.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

try:  # torch is optional for pure-numpy use (e.g. data audit)
    import torch
except Exception:  # pragma: no cover
    torch = None


@dataclass
class HSVParams:
    v_white: float = 0.965      # ~246/255
    s_white: float = 0.06
    h_lo: float = 22.0          # degrees, orange
    h_hi: float = 62.0          # degrees, yellow
    s_color: float = 0.22
    v_color: float = 0.78
    tau: float = 0.02           # soft temperature (channels / saturation)
    tau_h: float = 3.0          # soft temperature (hue, degrees)
    # post-processing of the hard mask
    close_k: int = 3
    open_k: int = 0
    min_area: int = 20
    source: str = "default (not yet calibrated)"
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None) -> "HSVParams":
        if path is None or not Path(path).exists():
            return cls()
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def _sig_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def road_prob_np(rgb: np.ndarray, p: HSVParams, tau_scale: float = 1.0) -> np.ndarray:
    """rgb: HxWx3 uint8 or float in [0,1]. Returns road probability HxW float32."""
    x = rgb.astype(np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = x.max(-1)
    mn = x.min(-1)
    v = mx
    s = (mx - mn) / (mx + 1e-6)
    t, th = p.tau * tau_scale, p.tau_h * tau_scale
    white = _sig_np((v - p.v_white) / t) * _sig_np((p.s_white - s) / t)
    hue = 60.0 * (g - b) / (mx - mn + 1e-3)
    r_is_max = _sig_np((r - g + 0.01) / t) * _sig_np((r - b) / t)
    hue_ok = _sig_np((hue - p.h_lo) / th) * _sig_np((p.h_hi - hue) / th)
    color = r_is_max * hue_ok * _sig_np((s - p.s_color) / t) * _sig_np((v - p.v_color) / t)
    return (1.0 - (1.0 - white) * (1.0 - color)).astype(np.float32)


def clean_mask(mask: np.ndarray, p: HSVParams) -> np.ndarray:
    import cv2

    m = mask.astype(np.uint8)
    if p.close_k and p.close_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((p.close_k, p.close_k), np.uint8))
    if p.open_k and p.open_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((p.open_k, p.open_k), np.uint8))
    if p.min_area and p.min_area > 0:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= p.min_area
        m = keep[lab].astype(np.uint8)
    return m.astype(bool)


def road_mask_np(rgb: np.ndarray, p: HSVParams, clean: bool = True, thr: float = 0.5) -> np.ndarray:
    """Hard road mask (bool HxW). Same protocol for target maps and generated maps."""
    m = road_prob_np(rgb, p, tau_scale=0.05) > thr
    return clean_mask(m, p) if clean else m


def road_prob_torch(x, p: HSVParams):
    """Differentiable road probability. x: (B,3,H,W) in [-1,1] (generator output). Returns (B,1,H,W)."""
    x = (x.float() + 1.0) * 0.5
    x = x.clamp(0, 1)
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    mx, _ = x.max(1, keepdim=True)
    mn, _ = x.min(1, keepdim=True)
    v = mx
    s = (mx - mn) / (mx + 1e-6)
    t, th = p.tau, p.tau_h
    sig = torch.sigmoid
    white = sig((v - p.v_white) / t) * sig((p.s_white - s) / t)
    hue = 60.0 * (g - b) / (mx - mn + 1e-3)
    hue = hue.clamp(-120, 120)
    r_is_max = sig((r - g + 0.01) / t) * sig((r - b) / t)
    hue_ok = sig((hue - p.h_lo) / th) * sig((p.h_hi - hue) / th)
    color = r_is_max * hue_ok * sig((s - p.s_color) / t) * sig((v - p.v_color) / t)
    return 1.0 - (1.0 - white) * (1.0 - color)
