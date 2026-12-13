"""Qualitative test on >= 30 real satellite images (Moroccan cities, rural, agricultural, European cities,
roundabouts, interchanges, several zoom levels).

Input folder: <in>/images/*.{png,jpg,tif} ; optional <in>/masks/<same stem>.png (verified annotation) ;
optional <in>/meta.csv with columns stem,category,zoom,source,licence.
For every image a figure with: (1) original, (2) generated map of the main model, (3) extracted mask,
(4) overlay, (5) reference annotation when available (else "no reference"), (6) comparison with the
comparison models (e.g. V8, V9) — and a CSV. Metrics are computed ONLY for images that have a reference;
the others are reported as qualitative (no accuracy claim).

Usage: python scripts/external_gallery.py --in data/real30 --main D=checkpoints/D_final/best.pt \
          --compare V8=checkpoints/legacy/V8.pt V9=checkpoints/legacy/V9.pt --legacy V8:unet_256 V9:unet_256 \
          --calib results/val_calibration/calibration.json --out results/real30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urbanmap.data import resize  # noqa: E402
from urbanmap.hsv import HSVParams  # noqa: E402
from urbanmap.infer import load_generator, overlay, run_pipeline  # noqa: E402
from urbanmap.metrics import all_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--main", required=True)
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--legacy", nargs="*", default=[])
    ap.add_argument("--calib", default="")
    ap.add_argument("--scale", type=float, default=0, help="force one input scale for all images (0 = per model calibration)")
    ap.add_argument("--hsv", default="configs/hsv_params.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=1024)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hsv = HSVParams.load(args.hsv)
    legacy = dict(x.split(":", 1) for x in args.legacy)
    calib = json.loads(Path(args.calib).read_text()) if args.calib else {}
    specs = [args.main] + args.compare
    models = {}
    for sp in specs:
        n, p = sp.split("=", 1)
        G, cfg = load_generator(p, dev, {"generator": legacy[n]} if n in legacy else None)
        models[n] = (G, cfg, args.scale or calib.get(n, {}).get("scale", cfg.get("infer_scale", 256 / 600)))
    main_name = specs[0].split("=", 1)[0]
    inp, out = Path(args.inp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(inp / "meta.csv").set_index("stem") if (inp / "meta.csv").exists() else None
    rows = []
    imgs = sorted(p for p in (inp / "images").glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    if len(imgs) < 30:
        print(f"WARNING: {len(imgs)} images (< 30 requested)")
    for ip in imgs:
        a = np.asarray(Image.open(ip).convert("RGB"))
        s = min(1.0, args.max_side / max(a.shape[:2]))
        if s < 1:
            a = resize(a, (int(a.shape[1] * s), int(a.shape[0] * s)))
        mp = next(iter(sorted((inp / "masks").glob(ip.stem + ".*"))), None) if (inp / "masks").exists() else None
        gt = None
        if mp is not None:
            gt = np.asarray(Image.open(mp).convert("L").resize((a.shape[1], a.shape[0]), Image.NEAREST)) > 127
        res = {n: run_pipeline(G, cfg, a, hsv, scale=sc, device=dev) for n, (G, cfg, sc) in models.items()}
        ncols = 5 + len(args.compare)
        fig, ax = plt.subplots(1, ncols, figsize=(3.2 * ncols, 3.4))
        r = res[main_name]
        panels = [(a, "1. Original"), (r["map"], f"2. Carte {main_name}"), (r["mask"], "3. Masque extrait"),
                  (overlay(a, r["mask"], ref=gt), "4. Superposition" + (" (V/R/B)" if gt is not None else "")),
                  (gt if gt is not None else np.full(a.shape[:2], 0.5), "5. Référence" if gt is not None else "5. Pas de référence")]
        for n in [s.split("=", 1)[0] for s in args.compare]:
            panels.append((overlay(a, res[n]["mask"], ref=gt), f"6. {n}"))
        for axx, (im, t) in zip(ax, panels):
            axx.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1 if im.ndim == 2 else None)
            axx.set_title(t, fontsize=9)
            axx.axis("off")
        cat = meta.loc[ip.stem].to_dict() if meta is not None and ip.stem in meta.index else {}
        fig.suptitle(f"{ip.stem}  {cat.get('category', '')}  {cat.get('zoom', '')}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{ip.stem}.png", dpi=110)
        plt.close(fig)
        for n, rr in res.items():
            row = dict(image=ip.stem, model=n, has_reference=gt is not None, road_frac=float(rr["mask"].mean()),
                       seconds=rr["seconds"], **cat)
            if gt is not None:
                row.update({k: v for k, v in all_scores(rr["mask"], gt).items() if k in
                            ("iou", "f1", "precision", "recall", "conn_recall", "conn_precision", "false_road_len_px")})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "gallery_results.csv", index=False)
    if "iou" in df:
        print(df[df.has_reference].groupby("model")[["iou", "f1", "conn_recall"]].mean())
    print(f"{len(imgs)} images -> {out}")


if __name__ == "__main__":
    main()
