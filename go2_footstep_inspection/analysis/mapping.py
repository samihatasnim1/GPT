"""Fuse per-footstep defect probabilities with the robot's pose estimate into a defect map,
and score localisation against ground truth.

Map: 2.5 cm grid. Each footstep spreads its probability over a Gaussian footprint
(sigma = 3 cm, ~ foot radius + pose uncertainty) centred at the *estimated* foot position.
Cell score = weighted mean probability; cells with too little evidence are "unobserved".
Predicted defects = connected regions of observed cells with score >= threshold.

Defect-level scoring (per test layout, all lateral passes of one speed fused):
  * observable defect: at least one footstep truly landed on it
  * true positive:  a predicted region overlaps the void footprint dilated by 5 cm
  * false positive: a predicted region overlapping no dilated void
  * localisation error: distance between region centroid and void centre (TPs)
  Localisation accuracy (headline) = TP / (TP + FN + FP) over observable defects
  (a strict "critical success index"); precision, recall and F1 are reported too.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

CELL = 0.025
SIGMA = 0.03
X_RANGE = (-0.2, 8.2)
Y_RANGE = (-0.4, 0.4)
DILATE = 0.05
MIN_W = 0.5


def make_grid():
    xs = np.arange(X_RANGE[0], X_RANGE[1], CELL) + CELL / 2
    ys = np.arange(Y_RANGE[0], Y_RANGE[1], CELL) + CELL / 2
    return xs, ys


def build_map(ex, ey, p):
    xs, ys = make_grid()
    W = np.zeros((len(xs), len(ys)))
    WP = np.zeros_like(W)
    r = int(np.ceil(3 * SIGMA / CELL))
    for x, y, pi in zip(ex, ey, p):
        i, j = int((x - X_RANGE[0]) / CELL), int((y - Y_RANGE[0]) / CELL)
        i0, i1, j0, j1 = max(i - r, 0), min(i + r + 1, len(xs)), max(j - r, 0), min(j + r + 1, len(ys))
        if i0 >= i1 or j0 >= j1:
            continue
        gx = np.exp(-0.5 * ((xs[i0:i1] - x) / SIGMA) ** 2)
        gy = np.exp(-0.5 * ((ys[j0:j1] - y) / SIGMA) ** 2)
        w = np.outer(gx, gy)
        W[i0:i1, j0:j1] += w
        WP[i0:i1, j0:j1] += w * pi
    score = np.where(W > MIN_W, WP / np.maximum(W, 1e-9), np.nan)
    return xs, ys, score, W


def score_map(xs, ys, score, defects, stepped_ids, thr):
    pred = np.nan_to_num(score, nan=0.0) >= thr
    lab, n = ndimage.label(pred)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    regions = []
    for k in range(1, n + 1):
        msk = lab == k
        wts = score[msk]
        regions.append(dict(cx=float((X[msk] * wts).sum() / wts.sum()), cy=float((Y[msk] * wts).sum() / wts.sum()),
                            mask=msk, area=float(msk.sum() * CELL * CELL)))
    obs = [i for i in range(len(defects)) if i in stepped_ids]
    matched_region = set()
    tp, errs, per_def = 0, [], []
    for i, d in enumerate(defects):
        h = d["size"] / 2 + DILATE
        inside = (np.abs(X - d["cx"]) <= h) & (np.abs(Y - d["cy"]) <= h)
        hit = [r_i for r_i, r in enumerate(regions) if (r["mask"] & inside).any()]
        detected = len(hit) > 0
        err = None
        if detected:
            matched_region.update(hit)
            err = min(np.hypot(regions[r_i]["cx"] - d["cx"], regions[r_i]["cy"] - d["cy"]) for r_i in hit)
        per_def.append(dict(size=d["size"], depth=d["depth"], k_raw=d["k_raw"], observable=i in stepped_ids,
                            detected=detected, err=err))
        if i in stepped_ids and detected:
            tp += 1
            errs.append(err)
    fp = sum(1 for r_i in range(len(regions)) if r_i not in matched_region)
    fn = len(obs) - tp
    # cell-level IoU against the true void mask
    gt = np.zeros_like(pred)
    for d in defects:
        h = d["size"] / 2
        gt |= (np.abs(X - d["cx"]) <= h) & (np.abs(Y - d["cy"]) <= h)
    observed = ~np.isnan(score)
    inter = (pred & gt & observed).sum()
    union = ((pred | gt) & observed).sum()
    return dict(tp=tp, fp=fp, fn=fn, n_obs=len(obs), n_all=len(defects), errs=errs, per_defect=per_def,
                iou_num=int(inter), iou_den=int(union))


def summarise(results):
    tp = sum(r["tp"] for r in results)
    fp = sum(r["fp"] for r in results)
    fn = sum(r["fn"] for r in results)
    n_obs = sum(r["n_obs"] for r in results)
    n_all = sum(r["n_all"] for r in results)
    errs = [e for r in results for e in r["errs"]]
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return dict(tp=tp, fp=fp, fn=fn, n_observable=n_obs, n_defects=n_all,
                coverage=n_obs / max(n_all, 1),
                localization_accuracy_csi=tp / max(tp + fn + fp, 1),
                precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9),
                recall_all_defects=tp / max(n_all, 1),
                median_loc_err_cm=float(np.median(errs) * 100) if errs else None,
                p90_loc_err_cm=float(np.percentile(errs, 90) * 100) if errs else None,
                cell_iou=sum(r["iou_num"] for r in results) / max(sum(r["iou_den"] for r in results), 1),
                false_alarms_per_10m2=fp / (len(results) * 8.0 * 0.8) * 10)
