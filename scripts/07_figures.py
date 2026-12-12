"""Figures from outputs/ and data/ (run scripts 01 to 06 first). Style: scripts/figstyle.py."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
import common as c  # noqa: E402
import figstyle  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from figstyle import C, DOUBLE, SINGLE  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

figstyle.apply()
os.makedirs(c.FIG, exist_ok=True)
J = lambda n: json.load(open(os.path.join(c.OUT, n)))
STABLE, LOSS, NONFOREST = "#CFE3C8", C["vermilion"], "#FFFFFF"


def read(name):
    with rasterio.open(os.path.join(c.DATA, name)) as s:
        return s.read(1), s.transform


def map_panel(ax, a, cmap, title, T):
    """a: small integer classes. Axes in km of EPSG:3035, a 10 km scale bar and a north arrow."""
    h, w = a.shape
    ext = [T.c / 1000, (T.c + w * T.a) / 1000, (T.f - h * T.a) / 1000, T.f / 1000]
    ax.imshow(a[::2, ::2], cmap=cmap, vmin=0, vmax=cmap.N - 1, extent=ext, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    x0, y0 = ext[0] + 3, ext[2] + 3
    ax.plot([x0, x0 + 10], [y0, y0], color="k", lw=2, solid_capstyle="butt")
    ax.text(x0 + 5, y0 + 1, "10 km", ha="center", va="bottom", fontsize=6)
    ax.annotate("N", xy=(ext[1] - 4, ext[3] - 3), xytext=(ext[1] - 4, ext[3] - 10), ha="center", va="top", fontsize=7,
                weight="bold", arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))


def fig_maps():
    rf, T = read("rf_decline.tif")
    hl, _ = read("hansen_loss.tif")
    z = np.load(os.path.join(c.DATA, "dlr20.npz"))
    dl = np.where(z["dlr_forest"], z["dlr_loss"].astype(np.uint8), 255)
    cls = lambda a: np.select([a == 0, a == 1], [1, 2], 0)  # 0 not forest, 1 stable, 2 loss
    three = ListedColormap([NONFOREST, STABLE, LOSS])
    both = (rf != 255) & (dl != 255)
    agree = np.select([~both, (rf == 1) & (dl == 1), (rf == 1) & (dl == 0), (rf == 0) & (dl == 1)], [0, 3, 2, 4], 1)
    four = ListedColormap([NONFOREST, STABLE, C["orange"], "#7A1F0E", C["blue"]])
    m = J("map_stats.json")
    d = J("dlr_comparison.json")
    fig, axs = plt.subplots(2, 2, figsize=(DOUBLE, 5.0), layout="constrained")
    map_panel(axs[0, 0], cls(rf), three, f"This study: Random Forest, summer 2017 to 2021\n{m['rf_decline_ha']:,} ha of canopy decline", T)
    map_panel(axs[0, 1], cls(hl), three, f"Hansen Global Forest Change, loss 2018 to 2021\n{m['hansen_loss_ha']:,} ha", T)
    map_panel(axs[1, 0], cls(dl), three, f"DLR canopy cover loss, Jan 2018 to Apr 2021\n{d['rf_vs_dlr']['ref_loss_ha']:,} ha (shared forest)", T)
    map_panel(axs[1, 1], agree, four, "This study against DLR", T)
    figstyle.panel_labels(axs.flat)
    fig.legend(handles=[Patch(fc=STABLE, label="forest, stable"), Patch(fc=LOSS, label="canopy loss"),
                        Patch(fc="#7A1F0E", label="d: loss in both"), Patch(fc=C["orange"], label="d: this study only"),
                        Patch(fc=C["blue"], label="d: DLR only"), Patch(fc=NONFOREST, ec="0.6", lw=0.4, label="not forest")],
               loc="outside lower center", ncol=6, handlelength=1.2, columnspacing=0.9)
    fig.savefig(os.path.join(c.FIG, "fig1_decline_maps.png"))
    plt.close(fig)


def fig_timeseries():
    t = pd.read_csv(os.path.join(c.OUT, "timeseries.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.4), layout="constrained", sharex=True)
    for ax, k, name in zip(axs, ("ndmi", "ndvi", "ndre"), ("NDMI", "NDVI", "Red-edge NDRE")):
        ax.axvspan(2017.6, 2020.4, color=C["orange"], alpha=0.12, lw=0)
        for lab, col, txt in ((0, C["blue"], "stable forest"), (1, C["vermilion"], "Hansen loss 2018 to 2021")):
            g = t[t.label == lab].groupby("year")[k]
            q = g.quantile([0.25, 0.5, 0.75]).unstack()
            ax.fill_between(q.index, q[0.25], q[0.75], color=col, alpha=0.18, lw=0)
            ax.plot(q.index, q[0.5], "o-", color=col, ms=3, label=txt)
        ax.set_title(f"Summer {name}")
        ax.set_xticks(range(2017, 2024, 2))
        ax.grid(axis="y", lw=0.4)
    axs[0].set_ylabel("Median and interquartile range")
    axs[0].text(2019, axs[0].get_ylim()[1], "2018 to 2020\ndroughts", ha="center", va="top", fontsize=6, color="0.35")
    figstyle.panel_labels(axs)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.savefig(os.path.join(c.FIG, "fig2_index_timeseries.png"))
    plt.close(fig)


def fig_accuracy():
    cv, d, pr = J("cv_results.json"), J("dlr_comparison.json"), J("paired_f1.json")
    fig, (a, b, e) = plt.subplots(1, 3, figsize=(DOUBLE, 2.7), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.15]})
    keys = ["precision", "recall", "f1"]
    x = np.arange(3)
    for i, (name, r, col) in enumerate((("Random Forest", cv["rf"], C["blue"]), ("NDMI threshold", cv["ndmi_threshold"], C["grey"]))):
        v = [r[k] for k in keys]
        lo = [r[k] - r[f"{k}_95ci"][0] for k in keys]
        hi = [r[f"{k}_95ci"][1] - r[k] for k in keys]
        a.errorbar(x + (i - 0.5) * 0.25, v, yerr=[lo, hi], fmt="o", color=col, ms=4, capsize=2, label=name)
    a.set_xticks(x, ["Precision", "Recall", "F1"])
    a.set_ylim(0.7, 1)
    a.set_title(f"Against Hansen, 5 km blocked CV\nF1 gain {pr['f1_rf_minus_threshold']:+.3f} "
                f"({pr['ci95'][0]:+.3f} to {pr['ci95'][1]:+.3f})")
    a.legend(loc="lower left")
    for i, (name, r, col) in enumerate((("This study", d["rf_vs_dlr"], C["blue"]), ("Hansen", d["hansen_vs_dlr"], C["vermilion"]))):
        b.bar(x + (i - 0.5) * 0.36, [r[k] for k in keys], 0.34, color=col, label=name)
    b.set_xticks(x, ["Precision", "Recall", "F1"])
    b.set_ylim(0, 1)
    b.set_title("Against DLR (independent), all forest")
    b.legend(loc="upper left", ncol=2)
    yr = d["rf_false_pos_vs_dlr_by_hansen_year"]
    labels = {"hansen_2021": "Hansen loss in 2021\n(mostly after DLR ends)", "hansen_2018_2020": "Hansen loss 2018 to 2020",
              "hansen_2022_or_later": "Hansen loss 2022 or later\n(dying before recorded)", "no_hansen_loss": "No reference loss\n(likely errors)"}
    order = ["hansen_2021", "hansen_2018_2020", "hansen_2022_or_later", "no_hansen_loss"]
    cols = [C["orange"], C["vermilion"], C["purple"], C["grey"]]
    e.barh(range(4), [yr[k] * 100 for k in order], color=cols)
    e.set_yticks(range(4), [labels[k] for k in order], fontsize=6.5)
    e.invert_yaxis()
    e.set_xlabel("Share of pixels (%)")
    e.set_title(f"Loss here but not in DLR:\nwhat Hansen says ({d['rf_false_pos_vs_dlr_ha']:,} ha)")
    for s in (a, b):
        s.grid(axis="y", lw=0.4)
        s.set_axisbelow(True)
    figstyle.panel_labels((a, b, e))
    fig.savefig(os.path.join(c.FIG, "fig3_accuracy.png"))
    plt.close(fig)


def fig_failures():
    s = pd.read_csv(os.path.join(c.OUT, "samples.csv"))
    cv, d = J("cv_results.json"), J("dlr_comparison.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.7), layout="constrained", gridspec_kw={"width_ratios": [1.1, 1]})
    bins = np.linspace(-0.7, 0.3, 61)
    for lab, col, txt in ((0, C["blue"], "stable (Hansen)"), (1, C["vermilion"], "loss 2018 to 2021 (Hansen)")):
        a.hist(s.ndmi_d[s.label == lab], bins=bins, color=col, alpha=0.55, label=txt)
    th = cv["ndmi_threshold"]["thresholds_by_fold"]
    a.axvspan(min(th), max(th), color="k", alpha=0.15, lw=0, label="threshold chosen in the 5 folds")
    a.set_xlabel("NDMI change, summer 2017 to summer 2021")
    a.set_ylabel("Sample points")
    a.set_title("Where the two classes overlap, any method guesses")
    a.legend(loc="upper left")
    ft = ["coniferous", "broadleaf", "mixed", "other"]
    x = np.arange(len(ft))
    for i, (k, col) in enumerate((("precision", C["sky"]), ("recall", C["blue"]), ("f1", C["black"]))):
        b.bar(x + (i - 1) * 0.26, [d["rf_vs_dlr_by_forest_type"][f][k] for f in ft], 0.25, color=col, label=k.capitalize() if k != "f1" else "F1")
    m = J("map_stats.json")["by_forest_type_ha"]
    b.set_xticks(x, [f"{f}\n{m[f]['forest'] / 1000:.0f} kha" for f in ft])
    b.set_ylim(0, 1)
    b.set_title("This study against DLR, by Corine 2018 forest type")
    b.legend(loc="upper right", ncol=3)
    b.grid(axis="y", lw=0.4)
    b.set_axisbelow(True)
    figstyle.panel_labels((a, b))
    fig.savefig(os.path.join(c.FIG, "fig4_where_it_fails.png"))
    plt.close(fig)


for f in (fig_maps, fig_timeseries, fig_accuracy, fig_failures):
    f()
    print("ok", f.__name__)
