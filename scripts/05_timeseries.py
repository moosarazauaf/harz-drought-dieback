"""Summer (June to September) NDMI, NDVI and red-edge NDRE, 2017 to 2023, at a subset of the sample points.

Shows when the decline set in and whether stable forest stayed stable. Uses the same cloud masking and
indices as the main composites. Writes outputs/timeseries.csv (one row per point and year).
usage: python scripts/05_timeseries.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as c  # noqa: E402
import pandas as pd  # noqa: E402

N_PER_CLASS, YEARS = 400, range(2017, 2024)
ee = c.init()
ee.data.setDeadline(300000)
df = pd.read_csv(os.path.join(c.OUT, "samples.csv"))
sub = pd.concat([g.sample(N_PER_CLASS, random_state=1) for _, g in df.groupby("label")]).reset_index(drop=True)
fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.longitude, r.latitude]), {"i": i, "label": int(r.label), "lossyear": int(r.lossyear)})
                           for i, r in sub.iterrows()])
rows = []
for y in YEARS:
    img = c.indices(c.composite(ee, (f"{y}-06-01", f"{y}-09-30"))).select(["ndvi", "ndmi", "ndre"])
    got = img.sampleRegions(fc, ["i", "label", "lossyear"], scale=c.SCALE, tileScale=4).getInfo()["features"]
    rows += [{**f["properties"], "year": y} for f in got]
    print(y, len(got), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(c.OUT, "timeseries.csv"), index=False)
