"""Shared set-up for the Harz drought-dieback study: area, forest mask, Sentinel-2 composites, features."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, FIG, DATA = (os.path.join(ROOT, d) for d in ("outputs", "figures", "data"))
# Folder holding the author's Earth Engine service-account set-up; replace init() with your own ee.Initialize().
EE_SETUP = os.environ.get("EE_SETUP_DIR", os.path.expanduser("~/OneDrive/Desktop/Flood map"))

BOX = [10.25, 51.55, 11.35, 51.95]  # the Harz: Lower Saxony, Saxony-Anhalt and Thuringia
PRE = ("2017-06-01", "2017-09-30")   # last summer before the 2018 to 2020 droughts
POST = ("2021-06-01", "2021-09-30")  # first summer after them; the DLR reference runs to April 2021
SCALE = 20                           # metres: the red-edge and SWIR bands are 20 m
CRS = "EPSG:3035"                    # the projection of the DLR reference map
CS_MIN = 0.65                        # Cloud Score+ cs_cdf threshold for a clear pixel
INDICES = ["ndvi", "ndmi", "ndre", "cire"]


def init():
    sys.path.insert(0, EE_SETUP + "/backend")
    from dotenv import load_dotenv
    load_dotenv(EE_SETUP + "/backend/.env")
    load_dotenv(EE_SETUP + "/.env")
    cwd = os.getcwd()
    os.chdir(EE_SETUP + "/backend")  # the key path in .env is relative to the backend
    from gee_layers import init_ee
    init_ee()
    os.chdir(cwd)
    import ee
    return ee


def region(ee):
    return ee.Geometry.Rectangle(BOX)


def forest_mask(ee):
    """Forest in 2000 (Hansen tree cover >= 50 %) with no recorded loss from 2001 to 2017."""
    h = ee.Image("UMD/hansen/global_forest_change_2025_v1_13")
    ly = h.select("lossyear").unmask(0)  # lossyear is masked, not 0, where there was no loss
    return h.select("treecover2000").gte(50).And(ly.eq(0).Or(ly.gte(18))).rename("forest")


def hansen_loss(ee, first=18, last=21):
    """Hansen loss in years 20<first> to 20<last> (1), else 0."""
    ly = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("lossyear").unmask(0)
    return ly.gte(first).And(ly.lte(last)).rename("hansen_loss")


def composite(ee, dates):
    """Median of clear Sentinel-2 L2A pixels (Cloud Score+), as reflectance 0..1."""
    reg = region(ee)
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(reg).filterDate(*dates)
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = s2.linkCollection(cs, ["cs_cdf"]).map(lambda i: i.updateMask(i.select("cs_cdf").gte(CS_MIN)))
    return s2.select(["B4", "B5", "B7", "B8", "B8A", "B11"]).median().divide(10000)


def indices(img):
    """NDVI, NDMI (B8/B11), red-edge NDRE (B8A/B5) and red-edge chlorophyll index CIre (B7/B5 - 1)."""
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("ndvi")
    ndmi = img.normalizedDifference(["B8", "B11"]).rename("ndmi")
    ndre = img.normalizedDifference(["B8A", "B5"]).rename("ndre")
    cire = img.select("B7").divide(img.select("B5")).subtract(1).rename("cire")
    return ndvi.addBands([ndmi, ndre, cire])


def features(ee):
    """Before, after and change of each index, plus elevation and slope: 14 bands."""
    pre = indices(composite(ee, PRE))
    post = indices(composite(ee, POST))
    names = lambda suf: [f"{n}_{suf}" for n in INDICES]
    d = post.subtract(pre).rename(names("d"))
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic().setDefaultProjection("EPSG:4326", None, 30)
    terrain = dem.rename("elev").addBands(ee.Terrain.slope(dem).rename("slope"))
    return pre.rename(names("pre")).addBands(post.rename(names("post"))).addBands(d).addBands(terrain)


FEATURES = [f"{n}_{s}" for s in ("pre", "post", "d") for n in INDICES] + ["elev", "slope"]


def forest_type(ee):
    """Corine Land Cover 2018 forest class: 1 broadleaf (311), 2 coniferous (312), 3 mixed (313), 0 other."""
    clc = ee.Image("COPERNICUS/CORINE/V20/100m/2018").select("landcover")
    return clc.eq(311).multiply(1).add(clc.eq(312).multiply(2)).add(clc.eq(313).multiply(3)).rename("ftype")
