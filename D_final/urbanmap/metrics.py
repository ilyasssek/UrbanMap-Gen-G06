"""Evaluation metrics (fiche 06): pixel IoU/F1/precision/recall, skeleton components, ruptures,
connection precision/recall between point pairs sampled on skeletons (spatial tolerance), false road
length, bootstrap confidence intervals. All functions take boolean HxW masks.

Conventions (documented in the article):
* per-image scores are averaged over images ("macro"); pooled pixel scores ("micro") are also reported;
* empty reference AND empty prediction -> IoU = F1 = P = R = 1; empty reference, non-empty prediction ->
  IoU = F1 = P = 0, R = NaN (excluded from the recall mean);
* connectivity: two reference-skeleton points that lie in the same reference component are "connected
  in the prediction" if both snap (distance <= tol) to predicted-skeleton pixels of the same predicted
  component (= a path exists in the predicted skeleton). Precision is the symmetric quantity.
* rupture: a reference skeleton component whose matched pixels (distance <= tol) fall into k distinct
  predicted skeleton components contributes k-1 ruptures. Reported as count and per 100 px of reference
  skeleton; skel_completeness = share of reference skeleton within tol of the predicted mask.
* false road length: predicted-skeleton pixels farther than tol from the reference mask (px).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

EIGHT = np.ones((3, 3), bool)


def pixel_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    if gt.sum() == 0:
        if pred.sum() == 0:
            return dict(iou=1.0, f1=1.0, precision=1.0, recall=1.0, tp=0, fp=0, fn=0)
        return dict(iou=0.0, f1=0.0, precision=0.0, recall=np.nan, tp=int(tp), fp=int(fp), fn=0)
    iou = tp / (tp + fp + fn)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn)
    f1 = 2 * tp / (2 * tp + fp + fn)
    return dict(iou=float(iou), f1=float(f1), precision=float(p), recall=float(r), tp=int(tp), fp=int(fp), fn=int(fn))


def skel(mask: np.ndarray) -> np.ndarray:
    return skeletonize(mask.astype(bool)) if mask.any() else np.zeros_like(mask, bool)


def _snap(target_skel: np.ndarray):
    """distance + index of nearest target-skeleton pixel for every pixel."""
    if not target_skel.any():
        return None, None
    dist, idx = ndi.distance_transform_edt(~target_skel, return_indices=True)
    return dist, idx


def _conn_rate(src_skel, dst_skel, tol, n_pairs, rng):
    """Fraction of connected point pairs on src_skel that stay connected in dst_skel."""
    src_lab, n_src = ndi.label(src_skel, EIGHT)
    if n_src == 0:
        return np.nan
    pts = np.argwhere(src_skel)
    if len(pts) < 2:
        return np.nan
    dist, idx = _snap(dst_skel)
    if dist is None:
        return 0.0
    dst_lab, _ = ndi.label(dst_skel, EIGHT)
    comp = src_lab[pts[:, 0], pts[:, 1]]
    order = np.argsort(comp, kind="stable")
    comp_sorted = comp[order]
    starts = np.searchsorted(comp_sorted, np.arange(1, n_src + 1), "left")
    ends = np.searchsorted(comp_sorted, np.arange(1, n_src + 1), "right")
    ok = 0
    total = 0
    a_idx = rng.integers(0, len(pts), size=n_pairs)
    for ai in a_idx:
        c = comp[ai]
        s, e = starts[c - 1], ends[c - 1]
        if e - s < 2:
            continue
        bi = order[rng.integers(s, e)]
        if bi == ai:
            continue
        total += 1
        (ya, xa), (yb, xb) = pts[ai], pts[bi]
        if dist[ya, xa] > tol or dist[yb, xb] > tol:
            continue
        la = dst_lab[idx[0][ya, xa], idx[1][ya, xa]]
        lb = dst_lab[idx[0][yb, xb], idx[1][yb, xb]]
        ok += int(la == lb and la > 0)
    return ok / total if total else np.nan


def topology_scores(pred: np.ndarray, gt: np.ndarray, tol: float = 3.0, n_pairs: int = 200,
                    min_gap: int = 3, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    sp, sg = skel(pred), skel(gt)
    _, ncomp_p = ndi.label(sp, EIGHT)
    _, ncomp_g = ndi.label(sg, EIGHT)
    out = dict(n_comp_pred=int(ncomp_p), n_comp_gt=int(ncomp_g), comp_abs_diff=int(abs(ncomp_p - ncomp_g)),
               skel_len_pred=int(sp.sum()), skel_len_gt=int(sg.sum()))
    # connectivity
    out["conn_recall"] = _conn_rate(sg, sp, tol, n_pairs, rng)
    out["conn_precision"] = _conn_rate(sp, sg, tol, n_pairs, rng)
    # ruptures
    if sg.any():
        d_pred = ndi.distance_transform_edt(~pred.astype(bool)) if pred.any() else np.full(gt.shape, np.inf)
        uncovered = sg & (d_pred > tol)
        # topological ruptures: each reference skeleton component whose matched pixels fall into k distinct
        # predicted skeleton components counts k-1 ruptures (a road split into k pieces).
        n_rupt = 0
        if sp.any():
            dist, idx = _snap(sp)
            lab_p, _ = ndi.label(sp, EIGHT)
            lab_g, ng = ndi.label(sg, EIGHT)
            ys, xs = np.nonzero(sg & (dist <= tol))
            if len(ys):
                pl = lab_p[idx[0][ys, xs], idx[1][ys, xs]]
                gl = lab_g[ys, xs]
                pairs = np.unique(np.stack([gl, pl], 1), axis=0)
                n_rupt = int(len(pairs) - len(np.unique(pairs[:, 0])))
        out["ruptures"] = n_rupt
        out["ruptures_per_100px"] = 100.0 * n_rupt / sg.sum()
        out["skel_completeness"] = float(1 - uncovered.sum() / sg.sum())
    else:
        out.update(ruptures=0, ruptures_per_100px=np.nan, skel_completeness=np.nan)
    # false roads
    if sp.any():
        d_gt = ndi.distance_transform_edt(~gt.astype(bool)) if gt.any() else np.full(gt.shape, np.inf)
        false_px = sp & (d_gt > tol)
        out["false_road_len_px"] = int(false_px.sum())
        out["false_road_ratio"] = float(false_px.sum() / sp.sum())
    else:
        out.update(false_road_len_px=0, false_road_ratio=0.0)
    out["pair_rupture_rate"] = (1 - out["conn_recall"]) if not np.isnan(out["conn_recall"]) else np.nan
    return out


def all_scores(pred, gt, tol=3.0, n_pairs=200, seed=0) -> dict:
    d = pixel_scores(pred, gt)
    d.update(topology_scores(pred, gt, tol=tol, n_pairs=n_pairs, seed=seed))
    return d


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a, b, n_boot: int = 2000, seed: int = 0):
    """Mean difference (a - b) over the same images, 95% CI and two-sided bootstrap p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    if len(d) == 0:
        return dict(diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return dict(diff=float(d.mean()), lo=float(np.quantile(means, 0.025)), hi=float(np.quantile(means, 0.975)),
                p=float(min(p, 1.0)))
