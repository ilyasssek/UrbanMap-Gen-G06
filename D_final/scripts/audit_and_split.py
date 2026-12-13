"""Audit the Maps dataset and freeze train / val / test file lists BEFORE any training (fiche: common rules).

Checks: file count, decodability, size (1200x600), translation direction (left = aerial: many distinct
colours / high texture; right = map: few flat colours), aerial-map alignment (edge correlation at zero
shift vs. shifted), exact and perceptual near-duplicates (pHash, Hamming <= --dup-thr) inside train and
between train and the official val (= our test). Validation = a contiguous block of the official train
numbering (tiles are numbered along the scraping grid, so a contiguous block is spatially grouped and
limits leakage from overlapping neighbours), minus a guard band of --guard tiles removed from train.

Usage:  python scripts/audit_and_split.py --root data/maps --out splits/splits.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urbanmap.data import load_pair, phash  # noqa: E402


def num_key(p: Path):
    m = re.findall(r"\d+", p.stem)
    return (int(m[-1]) if m else 0, p.name)


def n_colours(im):
    q = (im[::4, ::4] // 8).reshape(-1, 3)
    return len(np.unique(q[:, 0].astype(np.int32) * 1024 + q[:, 1] * 32 + q[:, 2]))


def edge(im):
    g = np.asarray(Image.fromarray(im).convert("L").resize((150, 150)), np.float32)
    gx = np.abs(np.diff(g, axis=1))[:-1]
    gy = np.abs(np.diff(g, axis=0))[:, :-1]
    e = gx + gy
    return (e - e.mean()) / (e.std() + 1e-6)


def alignment(a, m):
    ea, em = edge(a), edge(m)
    c0 = float((ea * em).mean())
    cs = [float((np.roll(ea, s, axis=ax) * em).mean()) for s in (8, -8) for ax in (0, 1)]
    return c0, max(cs)


def popcount64(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder containing train/ and val/ of the Maps dataset")
    ap.add_argument("--out", default="splits/splits.json")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--guard", type=int, default=10)
    ap.add_argument("--dup-thr", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N files per split")
    args = ap.parse_args()
    root = Path(args.root)
    report = dict(root=str(root), checks={}, removed=[])
    files = {}
    for split in ("train", "val"):
        fs = sorted([p for p in (root / split).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")], key=num_key)
        if args.limit:
            fs = fs[: args.limit]
        files[split] = fs
    info = {}
    for split, fs in files.items():
        bad, wrong_size, swapped, misaligned = [], [], [], []
        for p in fs:
            try:
                im = Image.open(p)
                im.load()
                size = im.size
            except Exception as e:  # corrupted
                bad.append((p.name, str(e)))
                continue
            if size != (1200, 600):
                wrong_size.append((p.name, size))
            a, m = load_pair(p)
            na, nm = n_colours(a), n_colours(m)
            c0, cs = alignment(a, m)
            if na < nm:
                swapped.append(p.name)
            if c0 <= cs:
                misaligned.append(p.name)
            md5 = hashlib.md5(a.tobytes()).hexdigest()
            info[f"{split}/{p.name}"] = dict(split=split, ph=phash(a), md5=md5, ncol_a=na, ncol_m=nm,
                                             align0=round(c0, 4), align_shift=round(cs, 4))
        report["checks"][split] = dict(n=len(fs), corrupted=bad, wrong_size=wrong_size, possibly_swapped=swapped,
                                       possibly_misaligned=misaligned)
        print(f"[{split}] n={len(fs)} corrupted={len(bad)} wrong_size={len(wrong_size)} "
              f"swapped?={len(swapped)} misaligned?={len(misaligned)}")
    keys = list(info)
    ph = np.array([info[k]["ph"] for k in keys], dtype=np.uint64)
    dist = popcount64(ph[:, None] ^ ph[None, :])
    np.fill_diagonal(dist, 99)
    md5s = [info[k]["md5"] for k in keys]
    is_test = np.array([k.startswith("val/") for k in keys])
    exact = [(keys[i], keys[j]) for i in range(len(keys)) for j in range(i + 1, len(keys)) if md5s[i] == md5s[j]]
    near = np.argwhere(np.triu(dist <= args.dup_thr, 1))
    near_pairs = [(keys[i], keys[j], int(dist[i, j])) for i, j in near]
    report["checks"]["exact_duplicates"] = exact
    report["checks"]["near_duplicates"] = near_pairs
    print(f"exact duplicates: {len(exact)}  near duplicates (pHash<= {args.dup_thr}): {len(near_pairs)}")
    # removal policy: the test set (official val) is never modified; a train tile duplicated with a
    # test tile is removed from train; within train, the later tile of a duplicate pair is removed.
    drop = set()
    for i, j in near:
        ki, kj = keys[i], keys[j]
        if is_test[i] and is_test[j]:
            continue
        if is_test[i] or is_test[j]:
            drop.add(kj if is_test[i] else ki)
            report["removed"].append(dict(file=kj if is_test[i] else ki, reason="near-duplicate of test", other=ki if is_test[i] else kj))
        elif kj not in drop and ki not in drop:
            drop.add(kj)
            report["removed"].append(dict(file=kj, reason="near-duplicate inside train", other=ki))
    for name in report["checks"]["train"]["corrupted"]:
        drop.add(f"train/{name[0]}")
    train = [f"train/{p.name}" for p in files["train"] if f"train/{p.name}" not in drop]
    n_val = int(round(len(train) * args.val_frac))
    val = train[-n_val:]
    guard = train[-n_val - args.guard:-n_val] if args.guard else []
    train_final = train[: len(train) - n_val - len(guard)]
    test = [f"val/{p.name}" for p in files["val"]]
    for g in guard:
        report["removed"].append(dict(file=g, reason="guard band between train and validation"))
    out = dict(
        description="UrbanMap frozen splits. test = official Maps val (never used for training, model selection or thresholds).",
        protocol=dict(val="last contiguous block of official train (by tile number)", guard=args.guard,
                      dup_thr=args.dup_thr, phash="DCT 8x8 of aerial half"),
        splits=dict(train=train_final, val=val, test=test),
        counts=dict(train=len(train_final), val=len(val), test=len(test), removed=len(report["removed"])),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    Path(args.out).with_name("audit_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out["counts"]))


if __name__ == "__main__":
    main()
