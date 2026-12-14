"""Train / evaluate footstep classifiers.

Splits are by *layout* (a layout = one set of panels walked at every speed and
lateral pass), so no footstep of a test panel is ever seen in training.

Examples:
    python ml/train.py main --models cnn lstm transformer gbm --seeds 0 1 2
    python ml/train.py ablation
    python ml/train.py sweep
    python ml/train.py unseen_speed
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS  # noqa: E402
from footsteps import CHANNEL_GROUPS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
torch.set_num_threads(os.cpu_count())

SPLITS = {
    "main": dict(train=range(0, 35), val=range(35, 40), test=range(40, 50)),
    "sweep": dict(train=range(100, 118), val=range(118, 121), test=range(121, 130)),
}


def load(regime):
    z = np.load(os.path.join(ROOT, "data", f"footsteps_{regime}.npz"))
    return {k: z[k] for k in z.files}


def baseline_reference(D, K=20):
    """Subtract, per trial and leg, the mean of the previous K footsteps (causal, usable online).

    Removes slow drifts (payload, battery, temperature, sensor offsets) that differ between runs.
    """
    X = D["X"].astype(np.float32)
    out = np.empty_like(X)
    key = np.stack([D["layout"], D["speed"] * 10, D["y_offset"] * 100, D["leg"]], 1).round().astype(int)
    _, grp = np.unique(key, axis=0, return_inverse=True)
    for g in np.unique(grp):
        idx = np.where(grp == g)[0]
        idx = idx[np.argsort(D["td_idx"][idx])]
        cs = np.cumsum(X[idx], 0)
        for j, i in enumerate(idx):
            if j == 0:
                out[i] = 0.0
            else:
                lo = max(0, j - K)
                s = cs[j - 1] - (cs[lo - 1] if lo > 0 else 0)
                out[i] = X[i] - s / (j - lo)
    return out


FOOT_R = 0.022


def boundary_mask(D):
    """True for footsteps whose centre lies within one foot radius of any void boundary (either side).

    In the rigid-patch simulation these footsteps straddle the cover edge and pick up an unphysical
    step-edge contact; on the real robot their labels are ambiguous. They are excluded from training
    and from footstep-level metrics, but still used (predicted) when building defect maps.
    """
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    from world import make_layout
    near = np.zeros(len(D["label"]), bool)
    for L in np.unique(D["layout"]):
        i = np.where(D["layout"] == L)[0]
        lam = float(D["lam"][i[0]])
        x, y = D["true_x"][i], D["true_y"][i]
        for d in make_layout(int(L), lam).defects:
            cheb = np.maximum(np.abs(x - d.cx), np.abs(y - d.cy))
            near[i] |= np.abs(cheb - d.size / 2) < FOOT_R
    return near


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return dict(accuracy=accuracy_score(y, yhat), balanced_accuracy=balanced_accuracy_score(y, yhat),
                precision=precision_score(y, yhat, zero_division=0), recall=recall_score(y, yhat),
                f1=f1_score(y, yhat), auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                threshold=float(thr), n=int(len(y)), pos_rate=float(y.mean()))


def best_threshold(y, p):
    ts = np.linspace(0.05, 0.95, 91)
    f = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in ts]
    return float(ts[int(np.argmax(f))])


def gbm_features(X):
    X = X.astype(np.float32)
    feats = [X.mean(1), X.std(1), X.min(1), X.max(1), X.argmax(1) / X.shape[1],
             np.abs(np.diff(X, axis=1)).mean(1), X[:, 20:45].mean(1) - X[:, :20].mean(1)]
    return np.concatenate(feats, 1)


def train_nn(name, Xtr, Str, ytr, Xva, Sva, yva, seed, epochs=10, bs=512, patience=4, verbose=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MODELS[name](Xtr.shape[2], Str.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    pw = torch.tensor((1 - ytr.mean()) / ytr.mean(), dtype=torch.float32).clamp(max=20)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt, St, yt = map(lambda a: torch.tensor(a, dtype=torch.float32), (Xtr, Str, ytr))
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        t0, tot = time.time(), 0.0
        for b in range(0, len(perm), bs):
            i = perm[b:b + bs]
            xb = Xt[i] * (1 + 0.05 * torch.randn(len(i), 1, Xt.shape[2]))   # per-channel gain augmentation
            loss = lossf(model(xb, St[i]), yt[i])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(i)
        sched.step()
        pva = predict(model, Xva, Sva)
        ap = average_precision_score(yva, pva)
        hist.append(dict(epoch=ep, loss=tot / len(Xt), val_auprc=ap, sec=time.time() - t0))
        if verbose:
            print(f"  {name} s{seed} ep{ep:02d} loss {tot / len(Xt):.4f} val AUPRC {ap:.4f} ({time.time() - t0:.1f}s)", flush=True)
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict(model, X, S, bs=2048):
    model.eval()
    out = []
    for b in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.tensor(X[b:b + bs], dtype=torch.float32),
                                       torch.tensor(S[b:b + bs], dtype=torch.float32))).numpy())
    return np.concatenate(out)


def prepare(D, split, channels=None, ref=False, train_mask_extra=None, test_mask_extra=None):
    X = baseline_reference(D) if ref else D["X"].astype(np.float32)
    if channels is not None:
        X = X[:, :, channels]
    S = D["S"].astype(np.float32)
    lay = D["layout"]
    m = {k: np.isin(lay, list(v)) for k, v in split.items()}
    m["test_all"] = m["test"].copy()           # every footstep of the test layouts (for maps)
    interior = ~boundary_mask(D)
    for k in ("train", "val", "test"):
        m[k] &= interior
    if train_mask_extra is not None:
        m["train"] &= train_mask_extra
        m["val"] &= train_mask_extra
    if test_mask_extra is not None:
        m["test"] &= test_mask_extra
        m["test_all"] &= test_mask_extra
    mu = X[m["train"]].mean((0, 1), keepdims=True)
    sd = X[m["train"]].std((0, 1), keepdims=True) + 1e-6
    X = (X - mu) / sd
    return X, S, D["label"].astype(np.float32), m


def run_one(tag, D, split, model_name, seed, channels=None, ref=False, trm=None, tem=None, save_preds=True,
            epochs=10, patience=4):
    X, S, y, m = prepare(D, split, channels, ref, trm, tem)
    t0 = time.time()
    if model_name == "gbm":
        F = np.concatenate([gbm_features(X), S], 1)
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, class_weight="balanced", random_state=seed)
        clf.fit(F[m["train"]], y[m["train"]])
        pva, pte = clf.predict_proba(F[m["val"]])[:, 1], clf.predict_proba(F[m["test"]])[:, 1]
        pall = clf.predict_proba(F[m["test_all"]])[:, 1]
        hist, n_params = [], None
    else:
        model, hist = train_nn(model_name, X[m["train"]], S[m["train"]], y[m["train"]],
                               X[m["val"]], S[m["val"]], y[m["val"]], seed, epochs=epochs, patience=patience)
        pva, pte = predict(model, X[m["val"]], S[m["val"]]), predict(model, X[m["test"]], S[m["test"]])
        pall = predict(model, X[m["test_all"]], S[m["test_all"]])
        n_params = sum(p.numel() for p in model.parameters())
    thr = best_threshold(y[m["val"]], pva)
    res = dict(tag=tag, model=model_name, seed=seed, train_sec=time.time() - t0, n_params=n_params,
               n_train=int(m["train"].sum()), test=metrics(y[m["test"]], pte, thr),
               test_at_0p5=metrics(y[m["test"]], pte, 0.5),
               test_incl_boundary=metrics(y[m["test_all"]], pall, thr), history=hist)
    print(f"[{tag}] {model_name} s{seed}: acc {res['test']['accuracy']:.4f} bal {res['test']['balanced_accuracy']:.4f} "
          f"F1 {res['test']['f1']:.4f} AUROC {res['test']['auroc']:.4f} AUPRC {res['test']['auprc']:.4f} "
          f"({res['train_sec']:.0f}s)", flush=True)
    if save_preds:
        os.makedirs(os.path.join(RES, "preds"), exist_ok=True)
        np.savez_compressed(os.path.join(RES, "preds", f"{tag}_{model_name}_s{seed}.npz"),
                            idx=np.where(m["test"])[0], p=pte, thr=thr,
                            idx_all=np.where(m["test_all"])[0], p_all=pall)
    return res


def save(name, results):
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, f"metrics_{name}.json"), "w") as f:
        json.dump(results, f, indent=1, default=float)


def best_nn_model():
    """Neural model with the highest mean best-validation AUPRC in the main experiment (test set never used)."""
    res = json.load(open(os.path.join(RES, "metrics_main.json")))
    score = {}
    for r in res:
        if r["history"]:
            score.setdefault(r["model"], []).append(max(h["val_auprc"] for h in r["history"]))
    return max(score, key=lambda k: np.mean(score[k]))


class Store:
    """Incremental results file: finished runs are kept and skipped on restart."""

    def __init__(self, name):
        self.name = name
        p = os.path.join(RES, f"metrics_{name}.json")
        self.res = json.load(open(p)) if os.path.exists(p) else []

    def has(self, tag, model, seed):
        return any(r["tag"] == tag and r["model"] == model and r["seed"] == seed for r in self.res)

    def add(self, r):
        self.res.append(r)
        save(self.name, self.res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["main", "ablation", "sweep", "unseen_speed", "long_budget"])
    ap.add_argument("--models", nargs="+", default=["cnn", "lstm", "transformer", "gbm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    if a.exp == "main":
        D, st = load("main"), Store("main")
        for mn in a.models:
            for s in a.seeds:
                if not st.has("main", mn, s):
                    st.add(run_one("main", D, SPLITS["main"], mn, s))
    elif a.exp == "long_budget":
        # sensitivity: does the model ranking depend on the training budget? (30 epochs, patience 8)
        D, st = load("main"), Store("long_budget")
        for mn in ["cnn", "transformer", "lstm"]:
            for s in a.seeds:
                if not st.has("long", mn, s):
                    st.add(run_one("long", D, SPLITS["main"], mn, s, epochs=30, patience=8))
    elif a.exp == "ablation":
        D, st, BM = load("main"), Store("ablation"), best_nn_model()
        allc = list(range(D["X"].shape[2]))
        for g, ch in CHANNEL_GROUPS.items():
            if not st.has(f"abl_only_{g}", BM, 0):
                st.add(run_one(f"abl_only_{g}", D, SPLITS["main"], BM, 0, channels=ch, save_preds=False))
        if not st.has("abl_all_baseline_ref", BM, 0):
            st.add(run_one("abl_all_baseline_ref", D, SPLITS["main"], BM, 0, channels=allc, ref=True,
                           save_preds=False))
    elif a.exp == "sweep":
        st, BM = Store("sweep"), best_nn_model()
        models = [BM if mn == "best" else mn for mn in a.models]
        for lam in ["1.0", "0.1", "0.01", "0.001", "0.0003", "1.0_rigid"]:
            if not os.path.exists(os.path.join(ROOT, "data", f"footsteps_sweep_lam{lam}.npz")):
                print("missing dataset, skipped:", lam)
                continue
            D = load(f"sweep_lam{lam}")
            for mn in models:
                for s in a.seeds:
                    if not st.has(f"sweep_lam{lam}", mn, s):
                        r = run_one(f"sweep_lam{lam}", D, SPLITS["sweep"], mn, s)
                        r["lam"] = float(lam.split("_")[0])
                        r["control"] = "rigid" if lam.endswith("rigid") else "cap"
                        st.add(r)
    elif a.exp == "unseen_speed":
        D, st, BM = load("main"), Store("unseen_speed"), best_nn_model()
        for held in [0.3, 0.7]:
            if st.has(f"unseen_speed_{held}", BM, 0):
                continue
            trm = ~np.isclose(D["speed"], held)
            tem = np.isclose(D["speed"], held)
            r = run_one(f"unseen_speed_{held}", D, SPLITS["main"], BM, 0, trm=trm, tem=tem)
            r["held_out_speed"] = held
            st.add(r)

if __name__ == "__main__":
    main()
