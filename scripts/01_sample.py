"""Stratified sample of forest pixels with labels from Hansen and every feature, for training and validation.

Classes: 1 = Hansen loss in 2018 to 2021 (canopy decline), 0 = no Hansen loss at all through 2025 (stable).
Forest lost only in 2022 or later is left out: it may already have been dying in summer 2021.
The box is cut into 3 x 2 tiles, sampled separately so the points spread over the whole Harz.
Writes outputs/samples.csv with lon, lat, the label, 14 features, forest type and the Hansen loss year.
usage: python scripts/01_sample.py
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as c  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PER_CLASS_PER_TILE = 450
ee = c.init()
ee.data.setDeadline(300000)
fm = c.forest_mask(ee)
ly = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("lossyear").unmask(0).rename("lossyear")
label = ee.Image(0).where(ly.gte(18).And(ly.lte(21)), 1).where(ly.gte(22), 2).rename("label")
label = label.updateMask(fm.And(label.lt(2)))
stack = c.features(ee).addBands(c.forest_type(ee)).addBands(ly).addBands(ee.Image.pixelLonLat())


def tile(t):
    k, (x0, y0, x1, y1) = t
    g = ee.Geometry.Rectangle([x0, y0, x1, y1])
    for attempt in range(4):
        try:
            pts = label.stratifiedSample(numPoints=PER_CLASS_PER_TILE, classBand="label", region=g, scale=c.SCALE,
                                         seed=k, geometries=True, tileScale=8)
            fc = stack.sampleRegions(pts, ["label"], scale=c.SCALE, tileScale=8).getInfo()["features"]
            return [f["properties"] for f in fc]
        except Exception as e:  # EE time-outs are common on large composites: retry
            print("retry", k, str(e)[:90], flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"tile {k} failed")


xs, ys = np.linspace(c.BOX[0], c.BOX[2], 4), np.linspace(c.BOX[1], c.BOX[3], 3)
tiles = list(enumerate((xs[i], ys[j], xs[i + 1], ys[j + 1]) for i in range(3) for j in range(2)))
rows = []
with ThreadPoolExecutor(3) as ex:
    for k, r in enumerate(ex.map(tile, tiles)):
        rows += r
        print("tile", k, len(r), flush=True)
df = pd.DataFrame(rows).dropna(subset=c.FEATURES)
assert set(df.label) == {0, 1}, df.label.value_counts()
assert not ((df.label == 1) & ~df.lossyear.between(18, 21)).any() and not ((df.label == 0) & (df.lossyear > 0)).any()
df.to_csv(os.path.join(c.OUT, "samples.csv"), index=False)
print(df.shape, df.label.value_counts().to_dict(), "dropped for missing data:", len(rows) - len(df))
print(df.groupby("label")[["ndmi_d", "ndvi_d", "ndre_d", "cire_d"]].median().round(3).to_string())
