"""Maps (Pix2Pix) dataset: each file is a 1200x600 JPEG = [aerial | map]. Direction aerial -> map.

Two training regimes:
* ``resize``  (variants A/B/C, original Pix2Pix recipe): resize to 286, random 256 crop, horizontal flip.
* ``multiscale`` (final model): random rescale of the native 600 px tile by s in [s_min, s_max] then a
  random 256 crop, flips + 90 degree rotations (synchronised on aerial, map and mask), and photometric
  augmentation on the *aerial image only* (colour/gamma/blur/noise/JPEG). Rationale: the Maps tiles share
  one zoom level and one imagery provider; external images differ in ground sample distance and colour,
  which is the main suspected cause of the external failures of V8/V9 (see docs/DIAGNOSTIC_V8_V9.md).
"""
from __future__ import annotations

import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import torch
from torch.utils.data import Dataset

from .hsv import HSVParams, road_mask_np


def load_pair(path: str | Path):
    im = np.asarray(Image.open(path).convert("RGB"))
    w = im.shape[1] // 2
    return im[:, :w].copy(), im[:, w:].copy()


def to_tensor(im: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(im.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)


def to_uint8(t: torch.Tensor) -> np.ndarray:
    return ((t.detach().float().clamp(-1, 1).cpu().permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8)


def resize(im: np.ndarray, size: int | tuple, resample=Image.BICUBIC) -> np.ndarray:
    if isinstance(size, int):
        size = (size, size)
    return np.asarray(Image.fromarray(im).resize(size, resample))


def phash(im: np.ndarray, hash_size: int = 8) -> int:
    """Perceptual hash (DCT of 32x32 luminance) — no extra dependency."""
    from scipy.fft import dct

    g = np.asarray(Image.fromarray(im).convert("L").resize((32, 32), Image.LANCZOS), np.float32)
    d = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:hash_size, :hash_size]
    bits = (d > np.median(d[1:].ravel() if d.size > 1 else d)).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# ------------------------------------------------------------------------------- augmentation
def photometric(aerial: np.ndarray, rng: random.Random, strength: float = 1.0) -> np.ndarray:
    x = aerial.astype(np.float32) / 255.0
    # brightness / contrast / saturation / per-channel gain (sensor & season shift)
    b = 1 + rng.uniform(-0.25, 0.25) * strength
    c = 1 + rng.uniform(-0.25, 0.25) * strength
    mean = x.mean()
    x = (x - mean) * c + mean
    x = x * b
    gray = x.mean(-1, keepdims=True)
    s = 1 + rng.uniform(-0.35, 0.35) * strength
    x = gray + (x - gray) * s
    x = x * np.array([1 + rng.uniform(-0.08, 0.08) * strength for _ in range(3)], np.float32)
    if rng.random() < 0.5:
        gamma = np.exp(rng.uniform(-0.3, 0.3) * strength)
        x = np.clip(x, 0, 1) ** gamma
    x = np.clip(x, 0, 1)
    out = Image.fromarray((x * 255).astype(np.uint8))
    if rng.random() < 0.3 * strength:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.3 * strength:
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=rng.randint(35, 85))
        out = Image.open(buf).convert("RGB")
    arr = np.asarray(out).astype(np.float32)
    if rng.random() < 0.3 * strength:
        arr = arr + np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(2, 8), arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


def geometric(arrs, rng: random.Random, rot90: bool = True):
    if rng.random() < 0.5:
        arrs = [a[:, ::-1] for a in arrs]
    if rot90:
        if rng.random() < 0.5:
            arrs = [a[::-1] for a in arrs]
        k = rng.randint(0, 3)
        arrs = [np.rot90(a, k) for a in arrs]
    return [np.ascontiguousarray(a) for a in arrs]


class MapsDataset(Dataset):
    def __init__(self, files, hsv: HSVParams, mode: str = "resize", train: bool = True, crop: int = 256,
                 load_size: int = 286, scale_range=(256 / 600, 1.0), photo_strength: float = 1.0,
                 rot90: bool = True, eval_size: int = 256, seed: int = 0, cache: bool = True):
        self.files = [str(f) for f in files]
        self.hsv, self.mode, self.train = hsv, mode, train
        self.crop, self.load_size, self.scale_range = crop, load_size, scale_range
        self.photo_strength, self.rot90, self.eval_size = photo_strength, rot90, eval_size
        self.rng = random.Random(seed)
        self.cache = {} if cache else None

    def __len__(self):
        return len(self.files)

    def _get(self, i):
        if self.cache is not None and i in self.cache:
            return self.cache[i]
        a, m = load_pair(self.files[i])
        if self.cache is not None:
            self.cache[i] = (a, m)
        return a, m

    def __getitem__(self, i):
        a, m = self._get(i)
        rng = self.rng
        if not self.train:
            a, m = resize(a, self.eval_size), resize(m, self.eval_size)
        elif self.mode == "resize":
            a, m = resize(a, self.load_size), resize(m, self.load_size)
            y, x = rng.randint(0, self.load_size - self.crop), rng.randint(0, self.load_size - self.crop)
            a, m = a[y:y + self.crop, x:x + self.crop], m[y:y + self.crop, x:x + self.crop]
            if rng.random() < 0.5:
                a, m = np.ascontiguousarray(a[:, ::-1]), np.ascontiguousarray(m[:, ::-1])
        elif self.mode == "multiscale":
            s = rng.uniform(*self.scale_range)
            size = max(self.crop, int(round(a.shape[0] * s)))
            a, m = resize(a, size), resize(m, size, Image.BICUBIC)
            y, x = rng.randint(0, size - self.crop), rng.randint(0, size - self.crop)
            a, m = a[y:y + self.crop, x:x + self.crop], m[y:y + self.crop, x:x + self.crop]
            a, m = geometric([a, m], rng, self.rot90)
            if self.photo_strength > 0:
                a = photometric(a, rng, self.photo_strength)
        else:
            raise ValueError(self.mode)
        mask = road_mask_np(m, self.hsv)
        return dict(A=to_tensor(a), B=to_tensor(m), M=torch.from_numpy(mask[None].astype(np.float32)),
                    name=Path(self.files[i]).stem)


def read_splits(path: str | Path, root: str | Path):
    s = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(root)
    return {k: [root / f for f in v] for k, v in s["splits"].items()}
