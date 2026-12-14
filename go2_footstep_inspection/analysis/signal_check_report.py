"""Compare footstep features recorded by the signal_check node on sound vs. void regions.

    python analysis/signal_check_report.py sound.csv void.csv

Prints Cohen's d and a Welch t-test per feature and leg. Rule of thumb for the go/no-go decision:
|d| >= 0.5 on at least one feature for the legs that stepped on the void -> worth collecting data;
|d| < 0.2 everywhere -> change the specimen (shallower / larger void, softer cover) or the gait first.
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

a, b = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
feats = [c for c in a.columns if c not in ("condition", "t", "leg")]
rows = []
for leg in sorted(set(a.leg) | set(b.leg)):
    for f in feats:
        x, y = a[a.leg == leg][f].dropna(), b[b.leg == leg][f].dropna()
        if len(x) < 5 or len(y) < 5:
            continue
        sp = np.sqrt(((len(x) - 1) * x.var() + (len(y) - 1) * y.var()) / (len(x) + len(y) - 2))
        d = (y.mean() - x.mean()) / (sp + 1e-12)
        t, p = stats.ttest_ind(x, y, equal_var=False)
        rows.append(dict(leg=leg, feature=f, n_a=len(x), n_b=len(y), mean_a=x.mean(), mean_b=y.mean(), cohens_d=d, p=p))
r = pd.DataFrame(rows).sort_values("cohens_d", key=np.abs, ascending=False)
print(r.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
