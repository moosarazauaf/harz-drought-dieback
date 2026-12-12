"""Paired comparison of the Random Forest and the NDMI threshold on the same cross-validation points.

The two methods were scored on identical points, so their F1 difference is bootstrapped by resampling whole
5 km blocks, the same blocks for both. Writes outputs/paired_f1.json.
usage: python scripts/06_paired.py   (after 02_cv.py)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as c  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def f1(t, p):
    tp, fp, fn = ((p == 1) & (t == 1)).sum(), ((p == 1) & (t == 0)).sum(), ((p == 0) & (t == 1)).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


df = pd.read_csv(os.path.join(c.OUT, "cv_predictions.csv"))
g = {b: (s.label.to_numpy(), s.rf.to_numpy(), s.thr.to_numpy()) for b, s in df.groupby("block")}
keys = list(g)
r = np.random.default_rng(0)
d = []
for _ in range(2000):
    pick = [g[k] for k in r.choice(keys, len(keys))]
    t, a, b = (np.concatenate([p[i] for p in pick]) for i in range(3))
    d.append(f1(t, a) - f1(t, b))
d = np.array(d)
res = {"f1_rf_minus_threshold": round(float(f1(df.label.to_numpy(), df.rf.to_numpy()) - f1(df.label.to_numpy(), df.thr.to_numpy())), 3),
       "ci95": [round(float(v), 3) for v in np.quantile(d, [0.025, 0.975])], "share_of_resamples_rf_not_better": round(float((d <= 0).mean()), 4)}
json.dump(res, open(os.path.join(c.OUT, "paired_f1.json"), "w"), indent=1)
print(res)
