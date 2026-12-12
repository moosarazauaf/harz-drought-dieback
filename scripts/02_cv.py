"""Spatially blocked cross-validation of the Random Forest, against a one-index threshold.

Points are grouped into 5 km blocks in EPSG:3035 and the blocks dealt into 5 folds, so no test point has
a training neighbour in its block. The Random Forest is Earth Engine's smileRandomForest, the same model
that draws the map in 03_map.py. The baseline is a single NDMI-change threshold chosen on the training
folds by F1. Intervals come from 2,000 bootstrap resamples of blocks.
Writes outputs/cv_predictions.csv and outputs/cv_results.json.
usage: python scripts/02_cv.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as c  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rasterio.warp import transform  # noqa: E402

K, BLOCK_M, TREES, SEED = 5, 5000, 300, 42
ee = c.init()
ee.data.setDeadline(300000)
df = pd.read_csv(os.path.join(c.OUT, "samples.csv"))
x, y = transform("EPSG:4326", c.CRS, df.longitude.tolist(), df.latitude.tolist())
df["block"] = (np.floor(np.array(x) / BLOCK_M).astype(int) * 100000 + np.floor(np.array(y) / BLOCK_M).astype(int))
blocks = df.block.unique()
rng = np.random.default_rng(SEED)
fold_of = dict(zip(rng.permutation(blocks), np.arange(len(blocks)) % K))
df["fold"] = df.block.map(fold_of)


def to_fc(d):
    return ee.FeatureCollection([ee.Feature(None, {**{f: float(r[f]) for f in c.FEATURES}, "label": int(r.label), "i": int(i)})
                                 for i, r in d.iterrows()])


def scores(t, p):
    t, p = np.asarray(t), np.asarray(p)
    tp, fp, fn, tn = [int(((p == a) & (t == b)).sum()) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))]
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "accuracy": (tp + tn) / len(t), "balanced_accuracy": (rec + tn / max(tn + fp, 1)) / 2, "n": len(t)}


def boot(d, col, n=2000):
    """95 % interval of F1 and recall, resampling whole blocks."""
    g = {b: s for b, s in d.groupby("block")}
    keys = list(g)
    r = np.random.default_rng(0)
    f1, rec, prec = [], [], []
    for _ in range(n):
        s = pd.concat([g[k] for k in r.choice(keys, len(keys))])
        m = scores(s.label, s[col])
        f1.append(m["f1"]); rec.append(m["recall"]); prec.append(m["precision"])
    q = lambda v: [round(float(a), 3) for a in np.quantile(v, [0.025, 0.975])]
    return {"f1_95ci": q(f1), "recall_95ci": q(rec), "precision_95ci": q(prec)}


df["rf"], df["rf_prob"], df["thr"] = -1, np.nan, -1
thresholds = []
for k in range(K):
    tr, te = df[df.fold != k], df[df.fold == k]
    clf = ee.Classifier.smileRandomForest(numberOfTrees=TREES, seed=SEED).train(to_fc(tr), "label", c.FEATURES)
    out = to_fc(te).classify(clf, "rf").getInfo()["features"]
    prob = to_fc(te).classify(clf.setOutputMode("PROBABILITY"), "p").getInfo()["features"]
    df.loc[[f["properties"]["i"] for f in out], "rf"] = [f["properties"]["rf"] for f in out]
    df.loc[[f["properties"]["i"] for f in prob], "rf_prob"] = [f["properties"]["p"] for f in prob]
    grid = np.quantile(tr.ndmi_d, np.linspace(0.02, 0.98, 97))  # decline = NDMI fell by more than t
    best = max(grid, key=lambda t: scores(tr.label, (tr.ndmi_d < t).astype(int))["f1"])
    thresholds.append(float(best))
    df.loc[te.index, "thr"] = (te.ndmi_d < best).astype(int)
    print("fold", k, "test n", len(te), "rf f1", round(scores(te.label, df.loc[te.index, "rf"])["f1"], 3),
          "thr", round(best, 3), "thr f1", round(scores(te.label, df.loc[te.index, "thr"])["f1"], 3), flush=True)
assert (df.rf >= 0).all() and (df.thr >= 0).all()

res = {"n_points": len(df), "n_blocks": int(len(blocks)), "folds": K, "block_km": BLOCK_M / 1000, "trees": TREES,
       "rf": {**{k: round(v, 3) for k, v in scores(df.label, df.rf).items()}, **boot(df, "rf")},
       "ndmi_threshold": {**{k: round(v, 3) for k, v in scores(df.label, df.thr).items()}, **boot(df, "thr"),
                          "thresholds_by_fold": [round(t, 3) for t in thresholds]},
       "rf_by_forest_type": {name: {k: round(v, 3) for k, v in scores(g.label, g.rf).items()}
                             for name, g in df.groupby(df.ftype.map({0: "other", 1: "broadleaf", 2: "coniferous", 3: "mixed"}))}}
df.to_csv(os.path.join(c.OUT, "cv_predictions.csv"), index=False)
json.dump(res, open(os.path.join(c.OUT, "cv_results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
