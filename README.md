# Drought dieback in the Harz, 2017 vs 2021 (droughts of 2018 to 2020): Sentinel-2, Random Forest, and two references that disagree

The droughts of 2018, 2019 and 2020, and the bark beetles that followed them, killed spruce forest across central Germany on a scale not seen in living memory. The Harz was among the worst hit. Its Bode catchment is also one of the UFZ's TERENO observatories. This study maps canopy decline there from Sentinel-2 by comparing the summer before the droughts (2017) with the summer after them (2021). It trains a Random Forest on NDVI, NDMI and two red-edge indices and checks the map two ways: against the labels it learned from (Hansen Global Forest Change), and against an independent German map (DLR, Thonfeld et al. 2022).

## Summary

- **About 67,000 ha of the Harz's 169,100 ha of forest lost canopy between summer 2017 and summer 2021.** That is 40 %, and 64 % of the coniferous forest (58,661 of 91,672 ha). Hansen records 58,646 ha; DLR, which stops in April 2021, records 40,283 ha on the forest both maps share.
- **Against its own training labels the Random Forest looks very good:** F1 = 0.873 (95 % interval 0.844 to 0.899) under 5 km spatially blocked cross-validation.
- **One index nearly does the same job.** A single NDMI-change threshold reaches F1 = 0.848. The Random Forest is better by 0.026 (0.016 to 0.036, paired over the same blocks), a real but small gain for 14 features and 300 trees.
- **Against the independent DLR map, agreement drops to F1 = 0.70.** The map finds 91 % of what DLR calls loss but maps 60 % more loss than DLR. Hansen, scored the same way, reaches 0.74. The model is about as good as its training data, and the training data disagree with the other reference.
- **Most of the disagreement has a cause.** Of the 27,724 ha where this map says loss and DLR does not, 42 % are Hansen loss in 2021, mostly after DLR's April 2021 end. 18 % are forest that Hansen records as lost only in 2022 or later, already failing in summer 2021. 22 % are Hansen loss in 2018 to 2020. Only 18 % (about 5,000 ha) have no support in either reference; those are this map's likely errors.
- **It fails in broadleaf forest.** Against DLR, F1 is 0.72 in coniferous forest but 0.51 in broadleaf. A likely reason: in beech and oak, drought shows as thinning crowns, early leaf fall and scattered dead trees rather than whole dead stands, and both this map and the loss maps it is checked against are built to detect dead or cleared stands, so partial thinning falls between the classes.

## Study area and data

| Layer | Source | Use |
|---|---|---|
| Sentinel-2 L2A surface reflectance | `COPERNICUS/S2_SR_HARMONIZED`, June to September 2017 and 2021 | Before and after composites, median of clear pixels |
| Cloud Score+ | `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` (Pasquarella et al. 2023), cs_cdf at least 0.65 | Cloud and shadow mask |
| Hansen Global Forest Change v1.13 | `UMD/hansen/global_forest_change_2025_v1_13` (Hansen et al. 2013) | Forest mask (tree cover 2000 at least 50 %, no loss 2001 to 2017) and training labels |
| DLR Tree Canopy Cover Loss | download.geoservice.dlr.de/TCCL (Thonfeld et al. 2022, CC BY 4.0), 10 m, monthly, Jan 2018 to Apr 2021 | Independent check, read only for the Harz window |
| Corine Land Cover 2018 | `COPERNICUS/CORINE/V20/100m/2018` | Forest type: broadleaf, coniferous, mixed |
| Copernicus DEM GLO-30 | `COPERNICUS/DEM/GLO30` | Elevation and slope |

The box is 10.25 to 11.35 E, 51.55 to 51.95 N: the Harz in Lower Saxony, Saxony-Anhalt and Thuringia. Every forest pixel received a value in both composites.

## Method

1. **Composites.** Median of Cloud Score+-masked Sentinel-2 pixels for June to September 2017 (before) and 2021 (after).
2. **Features (14).** NDVI, NDMI (B8, B11), red-edge NDRE (B8A, B5) and red-edge chlorophyll index CIre (B7/B5 - 1), each before, after and as a change, plus elevation and slope.
3. **Labels.** Canopy decline = Hansen loss in 2018 to 2021; stable = no Hansen loss at all through 2025. Forest lost only in 2022 or later is left out of training, because it may already have been dying in 2021. 5,400 points, 2,700 per class, spread over six tiles.
4. **Validation.** Points are grouped into 5 km blocks (140 blocks) and the blocks dealt into 5 folds, so no test point has a training neighbour in its block. The model is Earth Engine's Random Forest, the same one that draws the map: 300 trees, the square root of the 14 features tried per split, minimum leaf size 1, bag fraction 0.5, no depth limit, seed 42 (all but the tree count and seed are Earth Engine defaults). Intervals come from 2,000 bootstrap resamples of blocks.
5. **Baseline.** One NDMI-change threshold, chosen on the training folds by F1 (between -0.104 and -0.084 in the five folds).
6. **Map.** The Random Forest trained on all points classifies every forest pixel on a 20 m grid in EPSG:3035, the DLR map's projection.
7. **Independent check.** The DLR map is resampled by nearest neighbour onto a 10 m grid nested in the 20 m grid (its own grid is offset by a fraction of a pixel, so no DLR pixel moves more than 5 m). A 20 m pixel is DLR loss when at least 2 of its 4 DLR pixels are. All maps are compared on forest that both masks share (157,312 ha).

## Results

### 1. When the decline happened (`outputs/timeseries.csv`)

![Summer NDMI, NDVI and NDRE, 2017 to 2023](figures/fig2_index_timeseries.png)

Median summer NDMI of the decline points fell from 0.41 in 2017 to 0.29 in 2019 and 0.16 in 2020, and stayed low (0.13 in 2021, 0.11 in 2022). Stable forest stayed between 0.35 and 0.39 throughout. The collapse came in the third drought year, not the first. NDVI of the decline points rose sharply in 2023 (0.64 to 0.73), probably ground vegetation on cleared and dead stands; NDMI rose much less (0.11 to 0.16), which is why it is the more reliable signal of lost canopy.

### 2. Accuracy against Hansen (`outputs/cv_results.json`, `outputs/paired_f1.json`)

| Method | Precision | Recall | F1 (95 % interval) |
|---|---|---|---|
| Random Forest, 14 features | 0.891 (0.868 to 0.909) | 0.856 (0.811 to 0.897) | **0.873** (0.844 to 0.899) |
| NDMI threshold | 0.868 (0.841 to 0.890) | 0.828 (0.770 to 0.878) | 0.848 (0.813 to 0.877) |

The sample is balanced, 50 % decline, while decline covers about 35 % of the forest. Precision on a balanced sample is therefore flattered. Compared pixel by pixel over the whole map, this study against Hansen gives precision 0.81, recall 0.90 and F1 0.85.

### 3. Maps, and agreement with the independent reference (`outputs/map_stats.json`, `outputs/dlr_comparison.json`)

![Canopy decline from this study, Hansen and DLR](figures/fig1_decline_maps.png)

| Compared with DLR | Precision | Recall | F1 | Loss mapped |
|---|---|---|---|---|
| This study | 0.570 | 0.914 | 0.702 | 64,542 ha |
| Hansen | 0.624 | 0.894 | 0.735 | 57,767 ha |
| DLR itself | | | | 40,283 ha |

![Accuracy and the source of disagreement](figures/fig3_accuracy.png)

The three maps agree on where the damage is: the spruce zone of the central and western Harz. They disagree on how much of it there is. DLR records 6,954 ha of loss in 2018, 11,065 ha in 2019, 17,570 ha in 2020 and 4,693 ha in January to April 2021. Its window ends before the summer 2021 image that this study compares with, and before most of Hansen's 2021 loss.

### 4. Where it fails (`figures/fig4_where_it_fails.png`)

![NDMI change by class, and agreement by forest type](figures/fig4_where_it_fails.png)

| Forest type (Corine 2018) | Forest | Mapped as decline | F1 against Hansen (CV) | F1 against DLR |
|---|---|---|---|---|
| Coniferous | 91,672 ha | 58,661 ha | 0.906 | 0.723 |
| Broadleaf | 61,629 ha | 4,932 ha | 0.646 | 0.514 |
| Mixed | 4,233 ha | 940 ha | 0.729 | 0.571 |
| Other | 11,567 ha | 2,418 ha | 0.627 | 0.520 |

- **Broadleaf forest.** Beech and oak suffered too, but their damage is crown thinning, early leaf colouring and scattered dead trees, not stands that die at once. On a 20 m pixel that is a small, gradual change, inside the range where stable and declining forest overlap (figure 4a, NDMI change between about -0.2 and 0).
- **Partial loss.** A pixel half cleared and half standing gives an index change between the two classes. Every method, including a human drawing a threshold, guesses there.
- **"Other" forest.** Pixels that Hansen calls forest and Corine does not (forest edges, young stands, parks) have the lowest precision.
- **Salvage logging versus death.** Much of the dead spruce in the Harz was cleared. A cleared stand and a dead standing one look different to Sentinel-2, and the references may record them in different months. This study does not separate them.

## Limits

- **Hansen is not ground truth.** The model learned Hansen's definition of loss, including its timing. Training on DLR, or on field plots, would give a different map.
- **The two references differ in time:** DLR runs to April 2021, Hansen to December 2021, the after image is June to September 2021. A clean comparison needs matched windows; the 2025 DLR update (to September 2024) would allow one.
- **One before and one after summer.** Damage between them is counted once, whatever its month; regrowth inside the period is not seen.
- **No field data.** Accuracy here is agreement with other satellite products.
- **Corine forest types are 100 m and from 2018,** so the type breakdown is approximate at the edges of stands.

## How to run

```
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
python scripts/01_sample.py        # 5,400 labelled points with features (Earth Engine)
python scripts/02_cv.py            # blocked cross-validation and threshold baseline (Earth Engine)
python scripts/03_map.py           # the map and the reference rasters, 20 m, EPSG:3035 (Earth Engine)
python scripts/04_dlr.py           # reads the Harz window of the DLR map over HTTP and compares
python scripts/05_timeseries.py    # summer indices 2017 to 2023 at 800 points (Earth Engine)
python scripts/06_paired.py        # paired F1 difference, Random Forest against threshold
python scripts/07_figures.py
```

Earth Engine is initialised in `src/common.py` from the author's own set-up; replace `init()` with your own `ee.Initialize()`. Rasters are written to `data/` (not in the repository); `03_map.py` skips rasters that already exist, so delete `data/` to rebuild them.

## References

- Breiman, L. (2001). Random Forests. Machine Learning, 45, 5-32. https://doi.org/10.1023/A:1010933404324
- Hansen, M. C., Potapov, P. V., Moore, R., Hancher, M., et al. (2013). High-Resolution Global Maps of 21st-Century Forest Cover Change. Science, 342, 850-853. https://doi.org/10.1126/science.1244693
- Pasquarella, V. J., Brown, C. F., Czerwinski, W., et al. (2023). Comprehensive quality assessment of optical satellite imagery using weakly supervised video learning. CVPR Workshops. https://doi.org/10.1109/CVPRW59228.2023.00206
- Thonfeld, F., Gessner, U., Holzwarth, S., Kriese, J., da Ponte, E., Huth, J., Kuenzer, C. (2022). A First Assessment of Canopy Cover Loss in Germany's Forests after the 2018-2020 Drought Years. Remote Sensing, 14, 562. https://doi.org/10.3390/rs14030562

## Licence

Code under the MIT licence. The DLR canopy cover loss data are CC BY 4.0 (DLR, doi:10.15489/z0g96v5kwg14); Sentinel-2 data are from the Copernicus programme; Hansen GFC is CC BY 4.0.
