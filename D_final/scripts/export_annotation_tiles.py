"""Export >= 30 validation tiles for MANUAL road annotation (HSV validation required by fiche 06).

For every tile writes:  <name>_map.png (target map, 600 px), <name>_aerial.png, <name>_mask_TODO.png
(an EMPTY black mask, deliberately not pre-filled with the HSV output to avoid the anchoring bias noted
in the previous report: "29 assisted annotations remained unchanged").
Annotators paint roads in white (255) on *_mask_TODO.png in any editor (GIMP, Paint.NET, Krita, CVAT
export...), using the map AND the aerial image, then rename the file to <name>_mask.png.
Tiles are stratified by road density (low / medium / high HSV road fraction) for diversity.

Usage: python scripts/export_annotation_tiles.py --root data/maps --splits splits/splits.json --out annotations/val30 --n 30
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urbanmap.data import load_pair  # noqa: E402
from urbanmap.hsv import HSVParams, road_mask_np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", default="annotations/val30")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    s = json.loads(Path(args.splits).read_text(encoding="utf-8"))["splits"]["val"]
    hsv = HSVParams()
    dens = []
    for f in s:
        a, m = load_pair(Path(args.root) / f)
        dens.append((road_mask_np(m, hsv).mean(), f))
    dens.sort()
    k = len(dens) // 3
    strata = [dens[:k], dens[k:2 * k], dens[2 * k:]]
    rng = random.Random(args.seed)
    chosen = []
    for i, st in enumerate(strata):
        need = args.n // 3 + (1 if i < args.n % 3 else 0)
        chosen += rng.sample(st, min(need, len(st)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for d, f in chosen:
        a, m = load_pair(Path(args.root) / f)
        name = Path(f).stem
        Image.fromarray(a).save(out / f"{name}_aerial.png")
        Image.fromarray(m).save(out / f"{name}_map.png")
        Image.fromarray(np.zeros(m.shape[:2], np.uint8)).save(out / f"{name}_mask_TODO.png")
        manifest.append(dict(file=f, name=name, hsv_density=round(float(d), 4)))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (out / "INSTRUCTIONS.txt").write_text(
        "Peindre les routes en blanc (255) sur <nom>_mask_TODO.png (meme taille 600x600), fond noir.\n"
        "Inclure : routes blanches, routes jaunes/oranges, autoroutes, bretelles, ronds-points.\n"
        "Exclure : batiments, parkings, voies ferrees, rivieres, textes/labels.\n"
        "Renommer ensuite en <nom>_mask.png. Utiliser 2 annotateurs sur 10 tuiles communes pour l'accord inter-annotateurs.\n",
        encoding="utf-8")
    print(f"exported {len(chosen)} tiles to {out}")


if __name__ == "__main__":
    main()
