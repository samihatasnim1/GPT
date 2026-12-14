"""Summary bar charts built from results/summary.json (run after make_results.py)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
S = json.load(open(os.path.join(RES, "summary.json")))
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})

# Fig 1: model comparison (mean ± sd over 3 seeds, interior test footsteps)
models = [("cnn", "1D-CNN"), ("transformer", "Transformer"), ("lstm", "LSTM"), ("gbm", "Feature+GBM\n(baseline)")]
metrics = [("balanced_accuracy", "balanced accuracy", "#2a6fdb"), ("f1", "F1", "#e08a2c"), ("auroc", "AUROC", "#3a9d6b")]
fig, ax = plt.subplots(figsize=(6.2, 3.3))
x = np.arange(len(models))
w = 0.26
for k, (key, lab, c) in enumerate(metrics):
    v = [S["main"][m][key] * 100 for m, _ in models]
    e = [S["main"][m][key + "_sd"] * 100 for m, _ in models]
    b = ax.bar(x + (k - 1) * w, v, w, yerr=e, capsize=2, color=c, label=lab, error_kw={"lw": 0.8})
    for xi, vi, ei in zip(x + (k - 1) * w, v, e):
        ax.text(xi, vi + ei + 1.0, f"{vi:.1f}" if key != "auroc" else f"{vi / 100:.3f}", ha="center", fontsize=6)
ax.axhline(50, color="k", lw=0.5, ls=":")
ax.set_xticks(x, [n for _, n in models])
ax.set_ylim(40, 108)
ax.set_ylabel("score (%)  [AUROC × 100]")
ax.set_title("Footstep classification on unseen test layouts (λ = 0.001, mean ± sd, 3 seeds)", fontsize=8)
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_model_comparison.png"))
plt.close(fig)

# Fig 9: sensor ablation (1D-CNN, seed 0)
groups = [("all signals (22)", None), ("joint angle + speed (6)", "abl_only_joint_kin"), ("foot force (4)", "abl_only_foot_contact"),
          ("body IMU (6)", "abl_only_imu"), ("motor current (3)", "abl_only_current"), ("motor torque (3)", "abl_only_torque")]
au, ba = [], []
for _, k in groups:
    r = S["main"]["cnn"] if k is None else S["ablation"][k]
    au.append(r["auroc"])
    ba.append(r["balanced_accuracy"] * 100)
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
y = np.arange(len(groups))[::-1]
cols = ["#555555", "#2a6fdb", "#7aa6e8", "#7aa6e8", "#c9c9c9", "#c9c9c9"]
axs[0].barh(y, ba, color=cols)
axs[1].barh(y, au, color=cols)
for yi, a, b in zip(y, au, ba):
    axs[0].text(b + 0.5, yi, f"{b:.1f}%", va="center", fontsize=6.5)
    axs[1].text(a + 0.005, yi, f"{a:.3f}", va="center", fontsize=6.5)
axs[0].set_yticks(y, [g for g, _ in groups])
axs[0].set_xlim(50, 105)
axs[1].set_xlim(0.5, 1.06)
axs[0].set_xlabel("balanced accuracy (%)")
axs[1].set_xlabel("AUROC")
fig.suptitle("Which sensors carry the defect signal (1D-CNN trained on one sensor group only)", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig9_sensor_ablation.png"))
plt.close(fig)
print("written fig1_model_comparison.png, fig9_sensor_ablation.png")
