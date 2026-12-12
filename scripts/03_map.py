"""Train the Random Forest on all samples, classify every forest pixel, and export the rasters.

Rasters go to data/ on one 20 m grid in EPSG:3035 (the DLR map's projection), snapped so each pixel holds
exactly 2 x 2 DLR pixels. Values: 0 stable forest, 1 canopy decline, 255 not forest (or no data).
  data/rf_decline.tif      this study's map
  data/rf_prob.tif         Random Forest vote share for decline, 0..100
  data/hansen_loss.tif     Hansen loss in 2018 to 2021 on the same forest mask
  data/forest_type.tif     Corine 2018: 1 broadleaf, 2 coniferous, 3 mixed, 0 other
  data/d_ndmi.tif          NDMI change x 1000 (int16), for the figures
  data/hansen_lossyear.tif Hansen loss year (18 = 2018 ... 25 = 2025, 0 = none) on the forest mask
Writes outputs/map_stats.json.
usage: python scripts/03_map.py
"""
import io
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as c  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import rasterio.transform  # noqa: E402
from rasterio.warp import transform_bounds  # noqa: E402

TREES, SEED, G = 300, 42, c.SCALE
ee = c.init()
ee.data.setDeadline(600000)
os.makedirs(c.DATA, exist_ok=True)

df = pd.read_csv(os.path.join(c.OUT, "samples.csv"))
fc = ee.FeatureCollection([ee.Feature(None, {**{f: float(r[f]) for f in c.FEATURES}, "label": int(r.label)}) for _, r in df.iterrows()])
clf = ee.Classifier.smileRandomForest(numberOfTrees=TREES, seed=SEED).train(fc, "label", c.FEATURES)
fm = c.forest_mask(ee)
feat = c.features(ee).updateMask(fm)
rf = feat.classify(clf).rename("rf")
prob = feat.classify(clf.setOutputMode("PROBABILITY")).multiply(100).round().rename("prob")

# The grid: the box in EPSG:3035, snapped outward to multiples of 20 m.
x0, y0, x1, y1 = transform_bounds("EPSG:4326", c.CRS, *c.BOX)
x0, y0, x1, y1 = np.floor(x0 / G) * G, np.floor(y0 / G) * G, np.ceil(x1 / G) * G, np.ceil(y1 / G) * G
W, H = int((x1 - x0) / G), int((y1 - y0) / G)
GRID = {"crs": c.CRS, "crs_transform": [G, 0, x0, 0, -G, y1], "dimensions": f"{W}x{H}"}


STRIP = 250  # rows per request: one request for the whole box is refused as too heavy


def fetch(img, row0, rows):
    """One horizontal strip of the grid, retried: Earth Engine refuses or times out now and then."""
    grid = {"crs": c.CRS, "crs_transform": [G, 0, x0, 0, -G, y1 - row0 * G], "dimensions": f"{W}x{rows}", "format": "GEO_TIFF"}
    for attempt in range(5):
        try:
            raw = urllib.request.urlopen(img.getDownloadURL(grid), timeout=900).read()
            with rasterio.open(io.BytesIO(raw)) as src:
                a = src.read(1)
            assert a.shape == (rows, W), a.shape
            return a
        except Exception as e:
            body = e.read().decode()[:200] if hasattr(e, "read") else ""
            print("retry strip", row0, str(e)[:80], body, flush=True)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"strip at row {row0} failed")


def export(img, name, dtype="uint8", nodata=255):
    path = os.path.join(c.DATA, name)
    if os.path.exists(path):
        with rasterio.open(path) as src:
            print("exists", name, flush=True)
            return src.read(1)
    nodata = nodata if dtype == "uint8" else -32768
    img = img.unmask(nodata)
    img = img.toUint8() if dtype == "uint8" else img.toInt16()
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(lambda r: fetch(img, r, min(STRIP, H - r)), range(0, H, STRIP)))
    a = np.vstack(parts)
    assert a.shape == (H, W), a.shape
    prof = {"driver": "GTiff", "width": W, "height": H, "count": 1, "dtype": dtype, "crs": c.CRS,
            "transform": rasterio.transform.from_origin(x0, y1, G, G), "compress": "deflate", "nodata": nodata}
    with rasterio.open(os.path.join(c.DATA, name), "w", **prof) as dst:
        dst.write(a, 1)
    print("wrote", name, a.shape, flush=True)
    return a


a_rf = export(rf, "rf_decline.tif")
export(prob, "rf_prob.tif")
a_h = export(c.hansen_loss(ee).updateMask(fm), "hansen_loss.tif")
a_t = export(c.forest_type(ee).updateMask(fm), "forest_type.tif")
export(feat.select("ndmi_d").multiply(1000).round(), "d_ndmi.tif", dtype="int16")
export(ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("lossyear").unmask(0).updateMask(fm), "hansen_lossyear.tif")

ha = G * G / 1e4
valid = (a_rf != 255) & (a_h != 255)
stats = {"grid": GRID, "pixel_ha": ha,
         "forest_ha": round(float(valid.sum() * ha)),
         "rf_decline_ha": round(float(((a_rf == 1) & valid).sum() * ha)),
         "hansen_loss_ha": round(float(((a_h == 1) & valid).sum() * ha)),
         "forest_without_rf_value_ha": round(float(((a_rf == 255) & (a_h != 255)).sum() * ha)),
         "by_forest_type_ha": {name: {"forest": round(float(((a_t == t) & valid).sum() * ha)),
                                      "rf_decline": round(float(((a_t == t) & valid & (a_rf == 1)).sum() * ha)),
                                      "hansen_loss": round(float(((a_t == t) & valid & (a_h == 1)).sum() * ha))}
                               for t, name in ((1, "broadleaf"), (2, "coniferous"), (3, "mixed"), (0, "other"))}}
json.dump(stats, open(os.path.join(c.OUT, "map_stats.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in stats.items() if k != "grid"}, indent=1))
