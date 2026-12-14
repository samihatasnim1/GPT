"""Turn metrics + test predictions into the tables (results/tables.md, results/summary.json) and figures."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, balanced_accuracy_score  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "ml"))
from mapping import build_map, score_map, summarise  # noqa: E402
from world import make_layout, plate_stiffness  # noqa: E402
from footsteps import CHANNEL_NAMES  # noqa: E402
from train import best_nn_model  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)
MODELS = ["cnn", "lstm", "transformer", "gbm"]
NAMES = {"cnn": "1D-CNN", "lstm": "LSTM", "transformer": "Transformer", "gbm": "Feature+GBM (baseline)"}
COL = {"cnn": "#2a6fdb", "lstm": "#e0892b", "transformer": "#1f9e6e", "gbm": "#8a8a8a"}
SEEDS = [0, 1, 2]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
md = []
summary = {}


def mean_sd(v, pct=True, dec=None):
    v = np.asarray(v, float) * (100 if pct else 1)
    d = dec if dec is not None else 1
    return f"{v.mean():.{d}f} ± {v.std(ddof=0):.{d}f}"


def load_ds(regime):
    z = np.load(os.path.join(ROOT, "data", f"footsteps_{regime}.npz"))
    return {k: z[k] for k in z.files}


def preds(tag, model, seed, all_steps=False):
    """Interior test footsteps (default, used for footstep metrics) or all test footsteps (for maps)."""
    z = np.load(os.path.join(RES, "preds", f"{tag}_{model}_s{seed}.npz"))
    if all_steps:
        return z["idx_all"], z["p_all"], float(z["thr"])
    return z["idx"], z["p"], float(z["thr"])


# ------------------------------------------------------------------ 1. physics table
md.append("## Table 1 – Expected static deflection of the void cover under a 100 N footstep\n")
md.append("| void size | depth | real concrete (λ=1) | λ=0.01 | mock-up λ=0.001 (main) |\n|---|---|---|---|---|")
defl = {}
for s in (0.10, 0.20, 0.30):
    for t in (0.02, 0.04, 0.06):
        vals = [100.0 / plate_stiffness(s, t, lam) * 1e6 for lam in (1.0, 0.01, 0.001)]
        defl[f"{s}_{t}"] = vals
        md.append(f"| {s * 100:.0f} cm | {t * 100:.0f} cm | {vals[0]:.3g} µm | {vals[1]:.3g} µm | {vals[2]:.3g} µm |")
summary["deflection_um"] = defl

# ------------------------------------------------------------------ 2. dataset table
D = load_ds("main")
lab = D["label"]
md.append("\n## Table 2 – Main dataset (λ = 0.001)\n")
splits = {"train": range(0, 35), "val": range(35, 40), "test": range(40, 50)}
md.append("| split | layouts | trials | footsteps | defective footsteps |\n|---|---|---|---|---|")
for k, r in splits.items():
    m = np.isin(D["layout"], list(r))
    ntr = len(np.unique(np.stack([D["layout"][m], D["speed"][m] * 10, D["y_offset"][m] * 100], 1).round(), axis=0))
    md.append(f"| {k} | {len(r)} | {ntr} | {m.sum()} | {lab[m].sum()} ({lab[m].mean() * 100:.1f}%) |")
summary["dataset"] = dict(n=int(len(lab)), pos=int(lab.sum()))

# ------------------------------------------------------------------ 3. model comparison
M = json.load(open(os.path.join(RES, "metrics_main.json")))
md.append("\n## Table 3 – Footstep classification on held-out test layouts (mean ± SD over 3 seeds)\n")
keys = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "auroc", "auprc"]
md.append("| model | params | " + " | ".join(keys) + " | train time (s) |\n|---|---|" + "---|" * len(keys) + "---|")
summary["main"] = {}
for mn in MODELS:
    rs = [r for r in M if r["model"] == mn]
    if not rs:
        continue
    row = [mean_sd([r["test"][k] for r in rs]) for k in keys]
    summary["main"][mn] = {k: float(np.mean([r["test"][k] for r in rs])) for k in keys}
    summary["main"][mn].update({k + "_sd": float(np.std([r["test"][k] for r in rs])) for k in keys})
    npar = rs[0]["n_params"] or "–"
    md.append(f"| {NAMES[mn]} | {npar} | " + " | ".join(row) + f" | {np.mean([r['train_sec'] for r in rs]):.0f} |")
_ti, _, _ = preds("main", "cnn", 0)
md.append("\nThreshold per model/seed chosen on validation layouts (max F1). Footsteps within one foot radius of a void "
          "boundary are excluded (Table 3b scores them too). Accuracy alone is inflated by class imbalance: always predicting "
          f"'sound' scores {100 * (1 - lab[_ti].mean()):.1f}% on these test footsteps.")

BEST = best_nn_model()   # chosen on validation layouts only
md.append(f"\nModel used for secondary analyses (highest mean validation AUPRC): **{NAMES[BEST]}**.")
summary["best_model"] = BEST

# ------------------------------------------------------------------ 4. layout-bootstrap CIs on seed-ensembled probabilities
test_idx, _, _ = preds("main", BEST, 0)
P = {mn: np.mean([preds("main", mn, s)[1] for s in SEEDS], 0) for mn in MODELS}
y = lab[test_idx].astype(int)
lay_t = D["layout"][test_idx]
rng = np.random.default_rng(0)
ul = np.unique(lay_t)
boot = {mn: [] for mn in MODELS}
for b in range(1000):
    pick = rng.choice(ul, len(ul), replace=True)
    ii = np.concatenate([np.where(lay_t == L)[0] for L in pick])
    for mn in MODELS:
        boot[mn].append(roc_auc_score(y[ii], P[mn][ii]))
md.append("\n## Table 4 – AUROC of seed-ensembled models, 95% CI from layout-level bootstrap (1000 resamples)\n")
md.append("| model | AUROC | 95% CI | Δ vs best model | 95% CI of Δ |\n|---|---|---|---|---|")
summary["bootstrap"] = {}
for mn in MODELS:
    a = np.array(boot[mn])
    dlt = np.array(boot[mn]) - np.array(boot[BEST])
    auc = roc_auc_score(y, P[mn])
    summary["bootstrap"][mn] = dict(auroc=auc, ci=[float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
                                    delta_ci=[float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))])
    md.append(f"| {NAMES[mn]} | {auc:.3f} | [{np.percentile(a, 2.5):.3f}, {np.percentile(a, 97.5):.3f}] | "
              f"{auc - roc_auc_score(y, P[BEST]):+.3f} | [{np.percentile(dlt, 2.5):+.3f}, {np.percentile(dlt, 97.5):+.3f}] |")

# ------------------------------------------------------------------ 5. by size / depth / speed
sz, dp, spd = D["def_size"][test_idx], D["def_depth"][test_idx], D["speed"][test_idx]
md.append("\n## Table 5 – Recall (detection rate of defective footsteps) by void size and depth, per model "
          "(seeds averaged, each seed at its own threshold); specificity on sound footsteps in last column\n")
hdr = [f"{int(s * 100)}cm/{int(t * 100)}cm" for s in (0.1, 0.2, 0.3) for t in (0.02, 0.04, 0.06)]
md.append("| model | " + " | ".join(hdr) + " | specificity |\n|---|" + "---|" * (len(hdr) + 1))
summary["recall_size_depth"] = {}
for mn in MODELS:
    cells = []
    rec_cells = {}
    for s in (0.1, 0.2, 0.3):
        for t in (0.02, 0.04, 0.06):
            msk = (y == 1) & np.isclose(sz, s) & np.isclose(dp, t)
            vals = []
            for sd_ in SEEDS:
                _, p, thr = preds("main", mn, sd_)
                vals.append((p[msk] >= thr).mean())
            rec_cells[f"{s}_{t}"] = (float(np.mean(vals)), int(msk.sum()))
            cells.append(f"{np.mean(vals) * 100:.1f}")
    spec = np.mean([((preds("main", mn, sd_)[1][y == 0]) < preds("main", mn, sd_)[2]).mean() for sd_ in SEEDS])
    summary["recall_size_depth"][mn] = dict(cells=rec_cells, specificity=float(spec))
    md.append(f"| {NAMES[mn]} | " + " | ".join(cells) + f" | {spec * 100:.1f} |")
md.append("\nn (defective test footsteps per cell): " + ", ".join(
    f"{h}: {summary['recall_size_depth'][BEST]['cells'][k][1]}" for h, k in
    zip(hdr, [f"{s}_{t}" for s in (0.1, 0.2, 0.3) for t in (0.02, 0.04, 0.06)])))

md.append("\n## Table 6 – Classification by walking speed (mean ± SD over seeds)\n")
md.append("| model | speed (m/s) | accuracy | balanced acc. | F1 | AUROC |\n|---|---|---|---|---|---|")
summary["by_speed"] = {}
for mn in MODELS:
    for v in (0.3, 0.5, 0.7):
        msk = np.isclose(spd, v)
        acc, bal, f1, auc = [], [], [], []
        for sd_ in SEEDS:
            _, p, thr = preds("main", mn, sd_)
            yh = (p[msk] >= thr).astype(int)
            yy = y[msk]
            acc.append((yh == yy).mean())
            bal.append(balanced_accuracy_score(yy, yh))
            tp = ((yh == 1) & (yy == 1)).sum()
            f1.append(2 * tp / max(yh.sum() + yy.sum(), 1))
            auc.append(roc_auc_score(yy, p[msk]))
        summary["by_speed"][f"{mn}_{v}"] = dict(accuracy=float(np.mean(acc)), balanced_accuracy=float(np.mean(bal)),
                                                f1=float(np.mean(f1)), auroc=float(np.mean(auc)))
        md.append(f"| {NAMES[mn]} | {v} | {mean_sd(acc)} | {mean_sd(bal)} | {mean_sd(f1)} | {mean_sd(auc, False, 3)} |")

# ------------------------------------------------------------------ 6. localisation
def localise(tag, Dd, mn, seed, layouts, lam, speeds=(0.3, 0.5, 0.7)):
    idx, p, thr = preds(tag, mn, seed, all_steps=True)
    out = {}
    per_def = []
    for v in speeds:
        rs = []
        for L in layouts:
            m = (Dd["layout"][idx] == L) & np.isclose(Dd["speed"][idx], v)
            if m.sum() == 0:
                continue
            ii = idx[m]
            xs, ys, score, W = build_map(Dd["est_x"][ii], Dd["est_y"][ii], p[m])
            lay = make_layout(int(L), lam)
            defects = [dict(cx=d.cx, cy=d.cy, size=d.size, depth=d.depth, k_raw=d.k_raw) for d in lay.defects]
            stepped = set(int(k) for k in Dd["def_id"][ii][Dd["label"][ii] == 1])
            r = score_map(xs, ys, score, defects, stepped, thr)
            rs.append(r)
            per_def += [dict(pd_, speed=v) for pd_ in r["per_defect"]]
        out[v] = summarise(rs)
    out["all"] = summarise_all = None
    return out, per_def


md.append("\n## Table 7 – Defect localisation on test layouts (3 lateral passes fused per speed; mean ± SD over seeds)\n")
md.append("| model | speed | coverage (stepped-on defects) | localisation accuracy (CSI) | precision | recall | F1 | "
          "median centroid error (cm) | false alarms / 10 m² | cell IoU |\n|---|---|---|---|---|---|---|---|---|---|")
summary["localisation"] = {}
loc_store = {}
for mn in MODELS:
    agg = {v: [] for v in (0.3, 0.5, 0.7)}
    for sd_ in SEEDS:
        out, per_def = localise("main", D, mn, sd_, range(40, 50), 0.001)
        for v in (0.3, 0.5, 0.7):
            agg[v].append(out[v])
        loc_store[(mn, sd_)] = per_def
    for v in (0.3, 0.5, 0.7):
        a = agg[v]
        f = lambda k, pct=True: mean_sd([x[k] for x in a], pct)  # noqa: E731
        summary["localisation"][f"{mn}_{v}"] = {k: float(np.mean([x[k] for x in a])) for k in
                                                ["coverage", "localization_accuracy_csi", "precision", "recall", "f1",
                                                 "median_loc_err_cm", "false_alarms_per_10m2", "cell_iou",
                                                 "recall_all_defects"]}
        md.append(f"| {NAMES[mn]} | {v} | {f('coverage')} | {f('localization_accuracy_csi')} | {f('precision')} | "
                  f"{f('recall')} | {f('f1')} | {f('median_loc_err_cm', False)} | {f('false_alarms_per_10m2', False)} | "
                  f"{f('cell_iou')} |")
# overall (all speeds) per model
md.append("\n**Pooled over speeds** (mean over seeds): " + "; ".join(
    f"{NAMES[mn]} CSI {np.mean([summary['localisation'][f'{mn}_{v}']['localization_accuracy_csi'] for v in (0.3, 0.5, 0.7)]) * 100:.1f}%, "
    f"F1 {np.mean([summary['localisation'][f'{mn}_{v}']['f1'] for v in (0.3, 0.5, 0.7)]) * 100:.1f}%"
    for mn in MODELS))

# detection rate of observable defects by size/depth (transformer)
pdf = [d for s_ in SEEDS for d in loc_store[(BEST, s_)] if d["observable"]]
md.append(f"\n## Table 8 – {NAMES[BEST]}: share of stepped-on defects localised, by size × depth (all speeds, seeds pooled)\n")
md.append("| size \\ depth | 2 cm | 4 cm | 6 cm |\n|---|---|---|---|")
summary["loc_size_depth"] = {}
for s in (0.1, 0.2, 0.3):
    row = []
    for t in (0.02, 0.04, 0.06):
        sel = [d["detected"] for d in pdf if np.isclose(d["size"], s) and np.isclose(d["depth"], t)]
        summary["loc_size_depth"][f"{s}_{t}"] = (float(np.mean(sel)) if sel else None, len(sel))
        row.append(f"{np.mean(sel) * 100:.0f}% (n={len(sel)})" if sel else "–")
    md.append(f"| {s * 100:.0f} cm | " + " | ".join(row) + " |")

# ------------------------------------------------------------------ 7. ablation / unseen speed / sweep
if os.path.exists(os.path.join(RES, "metrics_ablation.json")):
    A = json.load(open(os.path.join(RES, "metrics_ablation.json")))
    md.append(f"\n## Table 9 – Sensor ablation ({NAMES[BEST]}, seed 0)\n")
    md.append("| input | channels | balanced acc. | F1 | AUROC | AUPRC |\n|---|---|---|---|---|---|")
    tr0 = [r for r in M if r["model"] == BEST and r["seed"] == 0][0]["test"]
    md.append(f"| all signals (reference) | 22 | {tr0['balanced_accuracy'] * 100:.1f} | {tr0['f1'] * 100:.1f} | {tr0['auroc']:.3f} | {tr0['auprc']:.3f} |")
    summary["ablation"] = {}
    for r in A:
        t = r["test"]
        summary["ablation"][r["tag"]] = t
        md.append(f"| {r['tag'].replace('abl_', '')} | | {t['balanced_accuracy'] * 100:.1f} | {t['f1'] * 100:.1f} | {t['auroc']:.3f} | {t['auprc']:.3f} |")

if os.path.exists(os.path.join(RES, "metrics_unseen_speed.json")):
    U = json.load(open(os.path.join(RES, "metrics_unseen_speed.json")))
    md.append(f"\n## Table 10 – Generalisation to an unseen walking speed ({NAMES[BEST]}, seed 0)\n")
    md.append("| held-out speed | balanced acc. | F1 | AUROC | same speed seen in training (Table 6, AUROC) |\n|---|---|---|---|---|")
    summary["unseen_speed"] = {}
    for r in U:
        t = r["test"]
        v = r["held_out_speed"]
        summary["unseen_speed"][str(v)] = t
        md.append(f"| {v} m/s | {t['balanced_accuracy'] * 100:.1f} | {t['f1'] * 100:.1f} | {t['auroc']:.3f} | "
                  f"{summary['by_speed'][f'{BEST}_{v}']['auroc']:.3f} |")

if os.path.exists(os.path.join(RES, "metrics_long_budget.json")):
    LB = json.load(open(os.path.join(RES, "metrics_long_budget.json")))
    md.append("\n## Table 10b – Training-budget sensitivity (seed 0): 10 epochs (main protocol) vs 30 epochs\n")
    md.append("| model | AUROC @10 ep | AUROC @30 ep | balanced acc. @10 | balanced acc. @30 | F1 @10 | F1 @30 | epochs run @30 |\n|---|---|---|---|---|---|---|---|")
    summary["long_budget"] = {}
    for r in LB:
        r10 = [q for q in M if q["model"] == r["model"] and q["seed"] == 0][0]["test"]
        t = r["test"]
        summary["long_budget"][r["model"]] = dict(auroc10=r10["auroc"], auroc30=t["auroc"], bal10=r10["balanced_accuracy"],
                                                  bal30=t["balanced_accuracy"], f1_10=r10["f1"], f1_30=t["f1"])
        md.append(f"| {NAMES[r['model']]} | {r10['auroc']:.3f} | {t['auroc']:.3f} | {r10['balanced_accuracy'] * 100:.1f} | "
                  f"{t['balanced_accuracy'] * 100:.1f} | {r10['f1'] * 100:.1f} | {t['f1'] * 100:.1f} | {len(r['history'])} |")

md.append("\n## Table 3b – Same models scored on ALL test footsteps, including boundary footsteps (mean ± SD over seeds)\n")
md.append("| model | balanced acc. | F1 | AUROC |\n|---|---|---|---|")
summary["main_incl_boundary"] = {}
for mn in MODELS:
    rs = [r for r in M if r["model"] == mn]
    summary["main_incl_boundary"][mn] = {k: float(np.mean([r["test_incl_boundary"][k] for r in rs])) for k in keys}
    md.append(f"| {NAMES[mn]} | {mean_sd([r['test_incl_boundary']['balanced_accuracy'] for r in rs])} | "
              f"{mean_sd([r['test_incl_boundary']['f1'] for r in rs])} | {mean_sd([r['test_incl_boundary']['auroc'] for r in rs], False, 3)} |")

if os.path.exists(os.path.join(RES, "metrics_sweep.json")):
    S = json.load(open(os.path.join(RES, "metrics_sweep.json")))
    lams = [1.0, 0.1, 0.01, 0.001, 0.0003]
    md.append("\n## Table 11 – Effect of cover stiffness (λ = E_eff / 30 GPa; 30 layouts per level, v = 0.5 m/s, mean ± SD over seeds)\n")
    md.append("| λ | E_eff | plate-theory deflection of softest void (30 cm, 2 cm deep) at 100 N | model | balanced acc. | F1 | AUROC | AUPRC (prevalence) |\n|---|---|---|---|---|---|---|---|")
    summary["sweep"] = {}
    for lam in lams:
        for mn in [BEST, "gbm"]:
            rs = [r for r in S if np.isclose(r["lam"], lam) and r["model"] == mn and r.get("control", "cap") == "cap"]
            if not rs:
                continue
            dmax = 100.0 / plate_stiffness(0.3, 0.02, lam) * 1e6
            summary["sweep"][f"{lam}_{mn}"] = {k: float(np.mean([r["test"][k] for r in rs])) for k in keys}
            summary["sweep"][f"{lam}_{mn}"]["auroc_sd"] = float(np.std([r["test"]["auroc"] for r in rs]))
            md.append(f"| {lam} | {lam * 30e3:.0f} MPa | {dmax:.3g} µm | {NAMES[mn]} | "
                      f"{mean_sd([r['test']['balanced_accuracy'] for r in rs])} | {mean_sd([r['test']['f1'] for r in rs])} | "
                      f"{mean_sd([r['test']['auroc'] for r in rs], False, 3)} | "
                      f"{np.mean([r['test']['auprc'] for r in rs]):.3f} ({rs[0]['test']['pos_rate']:.3f}) |")

if os.path.exists(os.path.join(RES, "metrics_sweep.json")):
    for mn in [BEST, "gbm"]:
        rs = [r for r in S if r.get("control") == "rigid" and r["model"] == mn]
        if rs:
            summary["sweep"][f"1.0rigid_{mn}"] = {k: float(np.mean([r["test"][k] for r in rs])) for k in keys}
            summary["sweep"][f"1.0rigid_{mn}"]["auroc_sd"] = float(np.std([r["test"]["auroc"] for r in rs]))
            md.append(f"| 1 (control: covers stiffer than the cap made rigid) | 30 GPa | ≤ 2.4 µm (treated as 0) | {NAMES[mn]} | "
                      f"{mean_sd([r['test']['balanced_accuracy'] for r in rs])} | {mean_sd([r['test']['f1'] for r in rs])} | "
                      f"{mean_sd([r['test']['auroc'] for r in rs], False, 3)} | "
                      f"{np.mean([r['test']['auprc'] for r in rs]):.3f} ({rs[0]['test']['pos_rate']:.3f}) |")
    md.append("\nStiffness is capped at K_MAX = 2×10⁶ N/m for numerical stability, so at λ ≥ 0.01 many covers are *more* compliant "
              "in simulation than plate theory predicts (≈ 50 µm instead of ≤ 2.4 µm at λ = 1); the capped rows are therefore upper bounds. "
              "The rigid control row is the physically closer estimate for real concrete.")

# ------------------------------------------------------------------ figures
# Fig 2: mean footstep signals, sound vs void (2 cm deep, 30 cm), test layouts, v=0.5, front legs
Xr = D["X"].astype(np.float32)
sys.path.insert(0, os.path.join(ROOT, "ml"))
from train import boundary_mask  # noqa: E402
_interior = ~boundary_mask(D)
t_ms = (np.arange(100) - 20) * 2
sel_snd = (lab == 0) & np.isclose(D["speed"], 0.5) & (D["leg"] < 2) & _interior
fig, axs = plt.subplots(1, 4, figsize=(10, 2.4))
groups = [("sound", sel_snd, "#555555")]
for s, t, c in [(0.3, 0.02, "#d1495b"), (0.3, 0.06, "#edae49"), (0.1, 0.02, "#00798c")]:
    groups.append((f"void {int(s * 100)} cm / {int(t * 100)} cm deep",
                   (lab == 1) & np.isclose(D["def_size"], s) & np.isclose(D["def_depth"], t) & np.isclose(D["speed"], 0.5) & (D["leg"] < 2) & _interior, c))
for ax, ch, title in zip(axs, [12, 2, 15, 11], ["foot force (raw counts)", "knee torque (N·m)", "IMU acc z (m/s²)", "knee angle (rad)"]):
    for name, msk, c in groups:
        mu_ = Xr[msk][:, :, ch].mean(0)
        sd_ = Xr[msk][:, :, ch].std(0) / np.sqrt(msk.sum())
        ax.plot(t_ms, mu_, color=c, lw=1.2, label=f"{name} (n={msk.sum()})")
        ax.fill_between(t_ms, mu_ - 1.96 * sd_, mu_ + 1.96 * sd_, color=c, alpha=0.2, lw=0)
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("time from touchdown (ms)")
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=7, frameon=False, loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(FIG, "fig2_mean_footstep_signals.png"))
plt.close(fig)

# Fig 3: ROC curves
fig, ax = plt.subplots(figsize=(3.4, 3.2))
for mn in MODELS:
    fpr, tpr, _ = roc_curve(y, P[mn])
    ax.plot(fpr, tpr, color=COL[mn], lw=1.3, label=f"{NAMES[mn]} (AUC {roc_auc_score(y, P[mn]):.3f})")
ax.plot([0, 1], [0, 1], "k:", lw=0.6)
ax.set_xlabel("false-positive rate")
ax.set_ylabel("true-positive rate")
ax.legend(fontsize=6.5, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_roc.png"))
plt.close(fig)

# Fig 4: recall heatmaps by size/depth
fig, axs = plt.subplots(1, 4, figsize=(10, 2.6))
for ax, mn in zip(axs, MODELS):
    G = np.array([[summary["recall_size_depth"][mn]["cells"][f"{s}_{t}"][0] for t in (0.02, 0.04, 0.06)] for s in (0.1, 0.2, 0.3)])
    im = ax.imshow(G * 100, vmin=0, vmax=100, cmap="viridis", origin="lower")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{G[i, j] * 100:.0f}", ha="center", va="center", color="w" if G[i, j] < 0.6 else "k", fontsize=8)
    ax.set_xticks(range(3), ["2", "4", "6"])
    ax.set_yticks(range(3), ["10", "20", "30"])
    ax.set_xlabel("void depth (cm)")
    ax.set_title(NAMES[mn], fontsize=8)
axs[0].set_ylabel("void size (cm)")
fig.colorbar(im, ax=axs, shrink=0.8, label="recall (%)")
fig.savefig(os.path.join(FIG, "fig4_recall_size_depth.png"), bbox_inches="tight")
plt.close(fig)

# Fig 5: by speed
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5))
for mn in MODELS:
    axs[0].plot([0.3, 0.5, 0.7], [summary["by_speed"][f"{mn}_{v}"]["auroc"] for v in (0.3, 0.5, 0.7)], "o-", color=COL[mn], label=NAMES[mn], ms=3)
    axs[1].plot([0.3, 0.5, 0.7], [summary["localisation"][f"{mn}_{v}"]["localization_accuracy_csi"] * 100 for v in (0.3, 0.5, 0.7)], "o-", color=COL[mn], ms=3)
axs[0].set_ylabel("footstep AUROC")
axs[1].set_ylabel("localisation accuracy, CSI (%)")
for ax in axs:
    ax.set_xlabel("walking speed (m/s)")
    ax.set_xticks([0.3, 0.5, 0.7])
axs[0].legend(fontsize=6.5, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig5_speed.png"))
plt.close(fig)

# Fig 6: example defect map (best model seed 0, first test layout, 0.3 m/s)
idx0, p0, thr0 = preds("main", BEST, 0, all_steps=True)
L, v = 40, 0.3
m = (D["layout"][idx0] == L) & np.isclose(D["speed"][idx0], v)
ii = idx0[m]
xs, ys, score, W = build_map(D["est_x"][ii], D["est_y"][ii], p0[m])
lay = make_layout(L, 0.001)
fig, ax = plt.subplots(figsize=(10, 1.9))
im = ax.imshow(score.T, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="magma", vmin=0, vmax=1, aspect="equal")
for d in lay.defects:
    ax.add_patch(plt.Rectangle((d.cx - d.size / 2, d.cy - d.size / 2), d.size, d.size, fill=False, ec="cyan", lw=1))
    ax.text(d.cx, d.cy + d.size / 2 + 0.02, f"{int(d.depth * 100)}cm", color="cyan", fontsize=5, ha="center")
ax.contour(xs, ys, (np.nan_to_num(score) >= thr0).T, levels=[0.5], colors="lime", linewidths=0.8)
for i in range(1, 16):
    ax.axvline(i * 0.5, color="w", lw=0.3, alpha=0.4)
ax.set_xlim(-0.1, 8.1)
ax.set_xlabel("x along lane (m)")
ax.set_ylabel("y (m)")
fig.colorbar(im, ax=ax, label="fused defect prob.", fraction=0.02)
ax.set_title(f"Test layout {L}, 0.3 m/s, 3 passes: cyan = true voids (label = depth), green = predicted defect regions, grey = not stepped on", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig6_defect_map_example.png"))
plt.close(fig)

# Fig 7: stiffness sweep
if "sweep" in summary:
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    lams = [1.0, 0.1, 0.01, 0.001, 0.0003]
    for mn in [BEST, "gbm"]:
        a = [summary["sweep"][f"{l}_{mn}"]["auroc"] for l in lams]
        e = [summary["sweep"][f"{l}_{mn}"]["auroc_sd"] for l in lams]
        ax.errorbar(lams, a, yerr=e, fmt="o-", color=COL[mn], label=NAMES[mn], ms=3, capsize=2)
    for mn in [BEST, "gbm"]:
        kk = f"1.0rigid_{mn}"
        if kk in summary["sweep"]:
            ax.errorbar([1.0], [summary["sweep"][kk]["auroc"]], yerr=[summary["sweep"][kk]["auroc_sd"]], fmt="x",
                        color=COL[mn], ms=6, capsize=2, label=f"{NAMES[mn]}, rigid control (λ=1)")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.axhline(0.5, color="k", ls=":", lw=0.6)
    ax.set_xlabel("λ = E_eff / E_concrete   (1 = real concrete)")
    ax.set_ylabel("footstep AUROC")
    ax.set_title("x = rigid control (real concrete); values at λ ≥ 0.01 are upper bounds (stiffness cap)", fontsize=6.5)
    ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_stiffness_sweep.png"))
    plt.close(fig)

# Fig 8: confusion matrix (best model, seed 0, interior test footsteps)
idx0, p0, thr0 = preds("main", BEST, 0)
yh = (p0 >= thr0).astype(int)
cm = confusion_matrix(lab[idx0].astype(int), yh)
fig, ax = plt.subplots(figsize=(2.6, 2.4))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum() * 100:.1f}%)", ha="center", va="center", fontsize=8,
                color="w" if cm[i, j] > cm.max() / 2 else "k")
ax.set_xticks([0, 1], ["sound", "defect"])
ax.set_yticks([0, 1], ["sound", "defect"])
ax.set_xlabel("predicted")
ax.set_ylabel("true")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig8_confusion_best.png"))
plt.close(fig)
summary["confusion_best_s0"] = cm.tolist()

open(os.path.join(RES, "tables.md"), "w").write("\n".join(md) + "\n")
json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
print("\n".join(md))
