"""Prepare EXTERNAL road datasets for out-of-domain evaluation only (never for training the generator,
following the fairness rule of the course: the generator only sees Maps data).

Supported layouts (as distributed on Kaggle):
  deepglobe     : <src>/train/<id>_sat.jpg + <id>_mask.png        (1024x1024, 0.5 m/px)
                  kaggle datasets download -d balraj98/deepglobe-road-extraction-dataset
  massachusetts : <src>/tiff/{val,test}/*.tiff + <src>/tiff/{val,test}_labels/*.tif   (1500x1500, 1 m/px)
                  kaggle datasets download -d balraj98/massachusetts-roads-dataset
  folder        : <src>/images/* + <src>/masks/* (any other annotated set, e.g. your own Moroccan tiles)

Output: <out>/{val,test}/images/*.png and masks/*.png (white = road). Images with no road pixel or
with large blank (no-data) areas are discarded. 'val' is used only to choose the inference scale.
Ground-sample-distance note: Maps tiles at 256 px are approx. 2 m/px (estimate; Google zoom ~17 at
New York latitude then x600/256 downsampling), so the expected best scale is about GSD_ext / 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def pairs(kind, src: Path):
    if kind == "deepglobe":
        for s in sorted((src / "train").glob("*_sat.jpg")):
            m = s.with_name(s.name.replace("_sat.jpg", "_mask.png"))
            if m.exists():
                yield s.stem.replace("_sat", ""), s, m, "auto"
    elif kind == "massachusetts":
        for part in ("val", "test"):
            for s in sorted((src / "tiff" / part).glob("*.tif*")):
                lab = src / "tiff" / f"{part}_labels"
                m = next(iter(sorted(lab.glob(s.stem + ".*"))), None)
                if m is not None:
                    yield s.stem, s, m, part
    elif kind == "folder":
        for s in sorted((src / "images").glob("*")):
            m = next(iter(sorted((src / "masks").glob(s.stem + ".*"))), None)
            if m is not None:
                yield s.stem, s, m, "auto"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["deepglobe", "massachusetts", "folder"], required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-n", type=int, default=200)
    ap.add_argument("--val-frac", type=float, default=0.25)
    args = ap.parse_args()
    out = Path(args.out)
    kept = dict(val=0, test=0)
    log = []
    for stem, s, m, part in pairs(args.kind, Path(args.src)):
        if sum(kept.values()) >= args.max_n:
            break
        im = np.asarray(Image.open(s).convert("RGB"))
        mk = np.asarray(Image.open(m).convert("L")) > 127
        blank = (im.sum(-1) > 750).mean() + (im.sum(-1) < 5).mean()
        if mk.mean() < 0.002 or blank > 0.2:
            log.append(dict(id=stem, status="discarded", road_frac=float(mk.mean()), blank=float(blank)))
            continue
        if part == "auto":
            h = int(hashlib.md5(stem.encode()).hexdigest(), 16) % 1000 / 1000
            part = "val" if h < args.val_frac else "test"
        for sub in ("images", "masks"):
            (out / part / sub).mkdir(parents=True, exist_ok=True)
        Image.fromarray(im).save(out / part / "images" / f"{stem}.png")
        Image.fromarray(mk.astype(np.uint8) * 255).save(out / part / "masks" / f"{stem}.png")
        kept[part] += 1
        log.append(dict(id=stem, status=part, road_frac=float(mk.mean())))
    (out / "prepare_log.json").write_text(json.dumps(dict(kind=args.kind, kept=kept, items=log), indent=1))
    print(f"{args.kind}: kept {kept}")


if __name__ == "__main__":
    main()
