"""Independent check against DLR's Tree Canopy Cover Loss map for Germany (Thonfeld et al. 2022, CC BY 4.0).

The DLR map (10 m, EPSG:3035) holds the month of canopy loss from January 2018 (1) to April 2021 (40),
0 for intact forest and 100 for non-forest. Only the Harz window of the cloud-optimised GeoTIFF is read,
over HTTP, and saved to data/dlr_tccl_harz.tif. The DLR grid is not aligned to round coordinates (its origin
sits 0.96 and 0.24 of a pixel off), so it is resampled by nearest neighbour onto a 10 m grid nested in the
study's 20 m grid: no DLR pixel moves by more than 5 m. Each 20 m pixel then holds 2 x 2 DLR pixels and counts
as DLR loss when at least 2 of its 4 record loss, as DLR forest when none is non-forest.

Compared on pixels that are forest in both masks: this study against DLR, Hansen against DLR, and this
study against Hansen. Writes outputs/dlr_comparison.json.
usage: python scripts/04_dlr.py   (after 03_map.py)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as c  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from rasterio.vrt import WarpedVRT  # noqa: E402

URL = "/vsicurl/https://download.geoservice.dlr.de/TCCL/files/tccl_monthly/fdc_conschecked_fullyrevised_v01_cog.tif"
FTYPE = {1: "broadleaf", 2: "coniferous", 3: "mixed", 0: "other"}

with rasterio.open(os.path.join(c.DATA, "rf_decline.tif")) as src:
    rf, prof, T = src.read(1), src.profile, src.transform
H, W = rf.shape
bounds = (T.c, T.f - H * T.a, T.c + W * T.a, T.f)

out = os.path.join(c.DATA, "dlr_tccl_harz.tif")
if not os.path.exists(out):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="3"):
        with rasterio.open(URL) as d:
            assert d.crs.to_epsg() == 3035 and np.allclose(d.res, (10, 10)), (d.crs, d.res)
            t10 = from_origin(T.c, T.f, 10, 10)
            with WarpedVRT(d, crs=d.crs, transform=t10, width=2 * W, height=2 * H, resampling=Resampling.nearest,
                           nodata=255) as v:
                a = v.read(1)
            p = {"driver": "GTiff", "width": 2 * W, "height": 2 * H, "count": 1, "dtype": "uint8", "crs": d.crs,
                 "transform": t10, "compress": "deflate", "nodata": 255}
    with rasterio.open(out, "w", **p) as dst:
        dst.write(a, 1)
with rasterio.open(out) as d:
    dlr = d.read(1)
assert dlr.shape == (2 * H, 2 * W), (dlr.shape, H, W)

blocks = dlr.reshape(H, 2, W, 2).transpose(0, 2, 1, 3).reshape(H, W, 4)
is_loss = (blocks >= 1) & (blocks <= 40)
dlr_forest = ~np.any((blocks == 100) | (blocks == 255), axis=2)
dlr_loss = is_loss.sum(axis=2) >= 2
# Month of the earliest DLR loss in the block, for the year breakdown (0 = none).
month = np.where(is_loss, blocks, 99).min(axis=2)

with rasterio.open(os.path.join(c.DATA, "hansen_loss.tif")) as s:
    hl = s.read(1)
with rasterio.open(os.path.join(c.DATA, "forest_type.tif")) as s:
    ft = s.read(1)
common_ = dlr_forest & (rf != 255) & (hl != 255)
ha = (T.a ** 2) / 1e4


def cmp(pred, ref, m):
    p, r = pred[m] == 1, ref[m]
    tp, fp, fn, tn = (int(x) for x in ((p & r).sum(), (p & ~r).sum(), (~p & r).sum(), (~p & ~r).sum()))
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3),
            "accuracy": round((tp + tn) / max(m.sum(), 1), 3), "pred_loss_ha": round(p.sum() * ha), "ref_loss_ha": round(int(r.sum()) * ha)}


hl_bool = hl == 1
res = {"common_forest_ha": round(int(common_.sum()) * ha),
       "rf_vs_dlr": cmp(rf, dlr_loss, common_),
       "hansen_vs_dlr": cmp(hl, dlr_loss, common_),
       "rf_vs_hansen": cmp(rf, hl_bool, common_),
       "rf_vs_dlr_by_forest_type": {FTYPE[t]: cmp(rf, dlr_loss, common_ & (ft == t)) for t in FTYPE if (common_ & (ft == t)).sum() > 1000},
       "dlr_loss_by_year_ha": {}}
for m0, y in ((1, "2018"), (13, "2019"), (25, "2020"), (37, "2021")):
    res["dlr_loss_by_year_ha"][y] = round(int((common_ & dlr_loss & (month >= m0) & (month < m0 + 12)).sum()) * ha)
res["dlr_loss_jan_2018_ha"] = round(int((common_ & dlr_loss & (month == 1)).sum()) * ha)
# Where this study and DLR disagree, how did Hansen vote? Tells whether a disagreement is ours or the references'.
fp, fn = common_ & (rf == 1) & ~dlr_loss, common_ & (rf == 0) & dlr_loss
res["rf_false_pos_vs_dlr_hansen_says_loss"] = round(float(hl_bool[fp].mean()), 3)
res["rf_false_neg_vs_dlr_hansen_says_loss"] = round(float(hl_bool[fn].mean()), 3)
with rasterio.open(os.path.join(c.DATA, "hansen_lossyear.tif")) as s_:
    ly = s_.read(1)
groups = {"hansen_2018_2020": (ly >= 18) & (ly <= 20), "hansen_2021": ly == 21, "hansen_2022_or_later": (ly >= 22) & (ly != 255),
          "no_hansen_loss": ly == 0}
# This study says loss, DLR says intact: which Hansen year (if any) do these pixels carry?
res["rf_false_pos_vs_dlr_by_hansen_year"] = {k: round(float(g[fp].mean()), 3) for k, g in groups.items()}
res["rf_false_pos_vs_dlr_ha"] = round(int(fp.sum()) * ha)
res["rf_false_neg_vs_dlr_ha"] = round(int(fn.sum()) * ha)
np.savez_compressed(os.path.join(c.DATA, "dlr20.npz"), dlr_loss=dlr_loss, dlr_forest=dlr_forest, month=month.astype(np.uint8))
json.dump(res, open(os.path.join(c.OUT, "dlr_comparison.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
