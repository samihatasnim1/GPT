"""Train a final Transformer on all train+val layouts of a dataset and export TorchScript + normalisation
for the on-robot online_detector node.

    python ml/export_model.py main  results/export/model.pt
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import load, SPLITS, train_nn, best_threshold, predict  # noqa: E402

regime, out = sys.argv[1], sys.argv[2]
D = load(regime)
X = D["X"].astype(np.float32)
S = D["S"].astype(np.float32)
y = D["label"].astype(np.float32)
sp = SPLITS["main" if regime in ("main", "real") else "sweep"]
tr, va = np.isin(D["layout"], list(sp["train"])), np.isin(D["layout"], list(sp["val"]))
mu, sd = X[tr].mean((0, 1), keepdims=True), X[tr].std((0, 1), keepdims=True) + 1e-6
Xn = (X - mu) / sd
model, _ = train_nn("transformer", Xn[tr], S[tr], y[tr], Xn[va], S[va], y[va], seed=0)
thr = best_threshold(y[va], predict(model, Xn[va], S[va]))
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
model.eval()
torch.jit.trace(model, (torch.tensor(Xn[:2]), torch.tensor(S[:2]))).save(out)
np.savez(os.path.splitext(out)[0] + "_norm.npz", mu=mu, sd=sd, thr=thr)
print("exported", out, "threshold", thr)
