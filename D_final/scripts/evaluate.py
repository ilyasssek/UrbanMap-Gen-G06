"""Common evaluation protocol for all models (A, B, C, final, legacy V8/V9..., classical reference).

Same images, same resolution, same HSV extraction (configs/hsv_params.json, identical for reference and
generated maps), same tolerance, same number of sampled point pairs and same seed for every model.

Step 1 (validation only):  choose per model the inference scale (and the classical-baseline parameters)
    python scripts/evaluate.py --split val --calibrate --models A=runs/A/best.pt D=runs/D_final/best.pt --classical \
        --data-root data/maps --splits splits/splits.json --out results/val_calibration
Step 2 (test, frozen settings from step 1):
    python scripts/evaluate.py --split test --calib-file results/val_calibration/calibration.json \
        --models A=runs/A/best.pt ... --classical --data-root data/maps --splits splits/splits.json --out results/test
External datasets (real road annotations, see scripts/prepare_external.py):
    python scripts/evaluate.py --external data/external/massachusetts --calib-file ... --models ... --out results/ext_mass

Model spec: NAME=PATH  (legacy checkpoints: add --legacy NAME:unet_256 to declare their architecture).
Outputs: per_image_<model>.csv, summary.csv (mean + bootstrap 95% CI), micro.csv (pooled pixels),
paired.csv (paired bootstrap vs. --reference model), timing.csv, optional predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urbanmap.classical import ClassicalParams, classical_roads  # noqa: E402
from urbanmap.data import load_pair, read_splits, resize  # noqa: E402
from urbanmap.hsv import HSVParams, road_mask_np  # noqa: E402
from urbanmap.infer import load_generator, overlay, run_pipeline  # noqa: E402
from urbanmap.metrics import all_scores, bootstrap_ci, paired_bootstrap  # noqa: E402

METRICS = ["iou", "f1", "precision", "recall", "conn_recall", "conn_precision", "pair_rupture_rate",
           "ruptures_per_100px", "skel_completeness", "n_comp_pred", "comp_abs_diff", "false_road_len_px",
           "false_road_ratio"]


def maps_items(root, splits, split, size, limit=0):
    files = read_splits(splits, root)[split]
    if limit:
        files = files[:limit]
    for f in files:
        a, m = load_pair(f)
        yield Path(f).stem, a, road_mask_np(resize(m, size), HSV), (size, size)


def external_items(folder, max_side=1024, limit=0):
    folder = Path(folder)
    imgs = sorted((folder / "images").glob("*"))
    if limit:
        imgs = imgs[:limit]
    for ip in imgs:
        mp = next((folder / "masks").glob(ip.stem + ".*"), None)
        if mp is None:
            continue
        a = np.asarray(Image.open(ip).convert("RGB"))
        gt = np.asarray(Image.open(mp).convert("L")) > 127
        h, w = gt.shape
        s = min(1.0, max_side / max(h, w))
        size = (int(round(w * s)), int(round(h * s)))
        if s < 1:
            gt = np.asarray(Image.fromarray(gt.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127
        yield ip.stem, a, gt, size


def evaluate_model(name, predict, items, args, save_dir=None):
    rows, times = [], []
    for k, (stem, a, gt, size) in enumerate(items):
        t0 = time.perf_counter()
        out = predict(a, size)
        times.append(time.perf_counter() - t0)
        d = all_scores(out["mask"], gt, tol=args.tol, n_pairs=args.n_pairs, seed=k)
        d["image"] = stem
        rows.append(d)
        if save_dir is not None and (args.save_n == 0 or k < args.save_n):
            sd = Path(save_dir) / name
            sd.mkdir(parents=True, exist_ok=True)
            if "map" in out:
                Image.fromarray(out["map"]).save(sd / f"{stem}_map.png")
            Image.fromarray(out["mask"].astype(np.uint8) * 255).save(sd / f"{stem}_mask.png")
            Image.fromarray(overlay(resize(a, size), out["mask"], ref=gt)).save(sd / f"{stem}_overlay.png")
    return pd.DataFrame(rows), float(np.mean(times)) if times else np.nan


def summarise(name, df, t):
    rec = dict(model=name, n_images=len(df), sec_per_image=t)
    for m in METRICS:
        if m in df:
            mean, lo, hi = bootstrap_ci(df[m].values, seed=1)
            rec[m] = mean
            rec[m + "_lo"] = lo
            rec[m + "_hi"] = hi
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    micro = dict(model=name, iou=tp / max(tp + fp + fn, 1), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))
    micro["f1"] = 2 * tp / max(2 * tp + fp + fn, 1)
    return rec, micro


def main():
    global HSV
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--legacy", nargs="*", default=[], help="NAME:arch for checkpoints without config")
    ap.add_argument("--classical", action="store_true")
    ap.add_argument("--data-root")
    ap.add_argument("--splits")
    ap.add_argument("--split", default="test")
    ap.add_argument("--external", default="")
    ap.add_argument("--hsv", default="configs/hsv_params.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--calib-file", default="")
    ap.add_argument("--scales", default="0.4267,0.55,0.7,0.85,1.0")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--tol", type=float, default=3.0)
    ap.add_argument("--n-pairs", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--calib-limit", type=int, default=60)
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--save-n", type=int, default=50)
    ap.add_argument("--reference", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.calibrate and ((args.split == "test" and not args.external) or "test" in Path(args.external).name.lower()):
        sys.exit("refusing to calibrate on the test split (fiche: thresholds are fixed on validation)")
    HSV = HSVParams.load(args.hsv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    legacy = dict(x.split(":", 1) for x in args.legacy)
    calib = json.loads(Path(args.calib_file).read_text(encoding="utf-8")) if args.calib_file else {}

    def items(limit=args.limit):
        if args.external:
            return list(external_items(args.external, limit=limit))
        return list(maps_items(args.data_root, args.splits, args.split, args.size, limit))

    data = items()
    print(f"{len(data)} images ({args.external or args.split})")
    predictors = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        G, cfg = load_generator(path, args.device, {"generator": legacy[name]} if name in legacy else None)
        if cfg.get("load_warning"):
            print(f"WARNING {name}: {cfg['load_warning']}")
        predictors[name] = (G, cfg)
    cal_out = dict(calib)
    if args.calibrate:
        sub = data[: args.calib_limit]
        for name, (G, cfg) in predictors.items():
            best = None
            for s in [float(x) for x in args.scales.split(",")]:
                df, _ = evaluate_model(name, lambda a, size: run_pipeline(G, cfg, a, HSV, scale=s, device=args.device, out_size=size), sub, args)
                sc = 0.4 * df.iou.mean() + 0.3 * np.nan_to_num(df.conn_recall.mean()) + 0.3 * np.nan_to_num(df.conn_precision.mean())
                print(f"  {name} scale={s:.3f} select={sc:.4f} IoU={df.iou.mean():.4f}")
                if best is None or sc > best[0]:
                    best = (sc, s)
            cal_out[name] = dict(scale=best[1], select_val=best[0])
        if args.classical:
            best = None
            for sat in (0.2, 0.3, 0.45):
                for ll in (9, 15, 25):
                    for me in (1.5, 2.5, 4.0):
                        p = ClassicalParams(sat_max=sat, line_len=ll, min_elong=me)
                        df, _ = evaluate_model("classical", lambda a, size: dict(mask=classical_roads(resize(a, size), p)), sub, args)
                        sc = 0.4 * df.iou.mean() + 0.3 * np.nan_to_num(df.conn_recall.mean()) + 0.3 * np.nan_to_num(df.conn_precision.mean())
                        if best is None or sc > best[0]:
                            best = (sc, p.as_dict())
            cal_out["classical"] = dict(params=best[1], select_val=best[0])
            print("  classical", cal_out["classical"])
        (out / "calibration.json").write_text(json.dumps(cal_out, indent=1), encoding="utf-8")
    summary, micro, per = [], [], {}
    save_dir = out / "preds" if args.save_preds else None
    for name, (G, cfg) in predictors.items():
        s = cal_out.get(name, {}).get("scale", cfg.get("infer_scale", 256 / 600))
        df, t = evaluate_model(name, lambda a, size: run_pipeline(G, cfg, a, HSV, scale=s, device=args.device, out_size=size), data, args, save_dir)
        df.to_csv(out / f"per_image_{name}.csv", index=False)
        r, m = summarise(name, df, t)
        r["infer_scale"] = s
        summary.append(r); micro.append(m); per[name] = df
        print(f"{name}: IoU={r['iou']:.4f} [{r['iou_lo']:.4f},{r['iou_hi']:.4f}] F1={r['f1']:.4f} connR={r['conn_recall']:.3f}")
    if args.classical:
        p = ClassicalParams(**cal_out.get("classical", {}).get("params", {}))
        df, t = evaluate_model("classical", lambda a, size: dict(mask=classical_roads(resize(a, size), p)), data, args, save_dir)
        df.to_csv(out / "per_image_classical.csv", index=False)
        r, m = summarise("classical", df, t)
        summary.append(r); micro.append(m); per["classical"] = df
        print(f"classical: IoU={r['iou']:.4f} F1={r['f1']:.4f}")
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(micro).to_csv(out / "micro.csv", index=False)
    ref = args.reference if args.reference in per else (next(iter(per)) if per else "")
    rows = []
    for name, df in per.items():
        if name == ref:
            continue
        for m in ("iou", "f1", "conn_recall", "conn_precision", "false_road_len_px", "ruptures_per_100px"):
            r = paired_bootstrap(df[m].values, per[ref][m].values)
            rows.append(dict(model=name, reference=ref, metric=m, **r))
    pd.DataFrame(rows).to_csv(out / "paired.csv", index=False)
    meta = dict(split=args.split, external=args.external, n_images=len(data), size=args.size, tol=args.tol,
                n_pairs=args.n_pairs, hsv=HSV.__dict__, calibration=cal_out, device=args.device)
    (out / "eval_meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print("saved to", out)


if __name__ == "__main__":
    main()
