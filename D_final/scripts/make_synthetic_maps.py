"""Create a tiny SYNTHETIC Maps-like dataset (1200x600 [aerial | map] JPEGs) for smoke tests ONLY.

These images are procedurally drawn and are NOT real data: they only exercise the code path (shapes,
losses, checkpoints, evaluation, app). No reported result may come from them.
Usage: python scripts/make_synthetic_maps.py --out data/synthetic_maps --n-train 24 --n-val 12
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

BG_MAP = (233, 229, 220)
PARK = (200, 223, 172)
WATER = (163, 204, 255)
ROAD_W = (255, 255, 255)
ROAD_Y = (252, 214, 120)


def one(rng: np.random.Generator):
    S = 600
    mp = Image.new("RGB", (S, S), BG_MAP)
    ae = Image.fromarray((rng.normal(0, 1, (S, S, 3)) * 12 + np.array([95, 110, 80])).clip(0, 255).astype(np.uint8))
    dm, da = ImageDraw.Draw(mp), ImageDraw.Draw(ae)
    for _ in range(rng.integers(1, 4)):
        x, y, w, h = rng.integers(0, S, 2).tolist() + rng.integers(40, 160, 2).tolist()
        if rng.random() < 0.7:
            dm.rectangle([x, y, x + w, y + h], fill=PARK); da.rectangle([x, y, x + w, y + h], fill=(60, 100, 50))
        else:
            dm.rectangle([x, y, x + w, y + h], fill=WATER); da.rectangle([x, y, x + w, y + h], fill=(40, 60, 80))
    for _ in range(rng.integers(10, 30)):
        x, y = rng.integers(0, S, 2).tolist()
        w, h = rng.integers(10, 40, 2).tolist()
        c = tuple(int(v) for v in rng.integers(120, 200, 3))
        da.rectangle([x, y, x + w, y + h], fill=c)
        dm.rectangle([x, y, x + w, y + h], fill=(225, 220, 210))
    for _ in range(rng.integers(3, 8)):
        pts = [tuple(rng.integers(0, S, 2).tolist()) for _ in range(rng.integers(2, 4))]
        hw = rng.random() < 0.25
        w = int(rng.integers(10, 16)) if hw else int(rng.integers(4, 9))
        dm.line(pts, fill=ROAD_Y if hw else ROAD_W, width=w)
        da.line(pts, fill=(105, 105, 108), width=w + 2)
    if rng.random() < 0.5:
        cx, cy, r = int(rng.integers(150, 450)), int(rng.integers(150, 450)), int(rng.integers(20, 40))
        dm.ellipse([cx - r, cy - r, cx + r, cy + r], outline=ROAD_W, width=6)
        da.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(105, 105, 108), width=8)
    ae = ae.filter(ImageFilter.GaussianBlur(0.8))
    out = Image.new("RGB", (2 * S, S))
    out.paste(ae, (0, 0)); out.paste(mp, (S, 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_maps")
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--n-val", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for split, n in (("train", a.n_train), ("val", a.n_val)):
        d = Path(a.out) / split
        d.mkdir(parents=True, exist_ok=True)
        for i in range(1, n + 1):
            one(rng).save(d / f"{i}.jpg", quality=92)
    (Path(a.out) / "README_SYNTHETIC.txt").write_text("Synthetic smoke-test data. NOT real. Never report results on it.\n")
    print("done", a.out)


if __name__ == "__main__":
    main()
