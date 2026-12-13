"""Calibrate and validate the HSV road extraction against manual annotations.

Annotated tiles are split into a calibration part (default 20) and a held-out audit part (default 10):
the grid search uses only the calibration part; precision / recall / F1 / IoU of the extraction are
reported on the audit part (pixel-pooled and per tile, with a 1-pixel tolerance variant because hand
annotations rarely align to the exact road border). Output: configs/hsv_params.json + report CSV.

Usage: python scripts/calibrate_hsv.py --ann annotations/val30 --out configs/hsv_params.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urbanmap.hsv import HSVParams, road_mask_np  # noqa: E402
from urbanmap.metrics import pixel_scores  # noqa: E402


def load(ann: Path, size: int = 256):
    """Maps and annotations are brought to the evaluation resolution (default 256 px) so that the
    calibrated morphology / min_area values are the ones used at evaluation time."""
    items = []
    for mp in sorted(ann.glob("*_mask.png")):
        name = mp.name[: -len("_mask.png")]
        m = Image.open(ann / f"{name}_map.png").convert("RGB")
        g = Image.open(mp).convert("L")
        if size:
            m, g = m.resize((size, size), Image.BICUBIC), g.resize((size, size), Image.BILINEAR)
        m = np.asarray(m)
        gt = np.asarray(g) > 127
        items.append((name, m, gt))
    return items


def score(items, p: HSVParams, tol=0):
    tp = fp = fn = 0
    rows = []
    for name, m, gt in items:
        pr = road_mask_np(m, p)
        if tol:
            gt_d = ndi.binary_dilation(gt, iterations=tol)
            pr_d = ndi.binary_dilation(pr, iterations=tol)
            t_p, f_p, f_n = (pr & gt_d).sum(), (pr & ~gt_d).sum(), (gt & ~pr_d).sum()
        else:
            t_p, f_p, f_n = (pr & gt).sum(), (pr & ~gt).sum(), (gt & ~pr).sum()
        tp, fp, fn = tp + t_p, fp + f_p, fn + f_n
        d = pixel_scores(pr, gt)
        d["name"] = name
        rows.append(d)
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    return dict(precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-9), iou=tp / max(tp + fp + fn, 1)), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", default="configs/hsv_params.json")
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=256, help="evaluation resolution (0 = native)")
    args = ap.parse_args()
    items = load(Path(args.ann), args.size)
    if len(items) < 30:
        print(f"WARNING: only {len(items)} annotated tiles (fiche requires >= 30).")
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(items))
    calib = [items[i] for i in idx[: args.n_calib]]
    audit = [items[i] for i in idx[args.n_calib:]]
    grid = dict(v_white=[0.94, 0.955, 0.965, 0.975], s_white=[0.04, 0.06, 0.09], s_color=[0.15, 0.22, 0.3],
                v_color=[0.7, 0.78, 0.86], close_k=[0, 3], min_area=[0, 20, 60])
    best, best_p = -1, None
    for vals in itertools.product(*grid.values()):
        p = HSVParams(**dict(zip(grid.keys(), vals)))
        s, _ = score(calib, p)
        if s["f1"] > best:
            best, best_p = s["f1"], p
    best_p.source = f"calibrated on {len(calib)} annotated validation tiles (grid search, F1)"
    best_p.save(args.out)
    res = {}
    default = HSVParams()
    for label, p in (("default", default), ("calibrated", best_p)):
        for part, its in (("calib", calib), ("audit", audit)):
            for tol in (0, 1):
                s, rows = score(its, p, tol)
                res[f"{label}|{part}|tol{tol}"] = s
                if label == "calibrated" and part == "audit" and tol == 0:
                    pd.DataFrame(rows).to_csv(Path(args.out).with_name("hsv_audit_per_tile.csv"), index=False)
    df = pd.DataFrame(res).T
    df.to_csv(Path(args.out).with_name("hsv_validation.csv"))
    print(df.round(4).to_string())
    print("saved", args.out)


if __name__ == "__main__":
    main()
