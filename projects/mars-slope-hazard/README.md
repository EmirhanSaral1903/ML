# Mars slope hazard from CTX terrain models

**English** | [Türkçe](README.tr.md)

Slopes that stop a rover or tip a lander are often shorter than the grid of a global-coverage terrain model. HiRISE resolves them at about 1 m but covers only a few percent of Mars. CTX images cover almost the whole planet, and the terrain models made from them have 20 m cells.

**Question:** how well can the slope hazard that HiRISE sees be predicted from CTX alone, and does machine learning add anything over a threshold on the CTX slope?

A 20 m cell is called hazardous if at least 10% of it is steeper than 15° in the HiRISE terrain model at about 5 m. The label comes from a different camera than the input, so it can't be computed from the input.

## Results

48 sites, each at least 5° (about 300 km) from the others. Every site is tested once by a model that never saw it. In total 9.86 million cells, 22.5% of them hazardous.

| Method | Precision | Recall | F1 | Mean AP per site |
|---|---:|---:|---:|---:|
| CTX slope ≥ 15°, used directly | 0.94 | 0.56 | 0.70 | 0.718 |
| CTX slope, threshold chosen on validation (8–12°) | 0.79 | 0.71 | 0.75 | 0.718 |
| Boosted trees, terrain model only | 0.80 | 0.71 | 0.75 | 0.746 |
| **Boosted trees, terrain model + image** | 0.83 | 0.74 | **0.78** | **0.780** |
| U-Net, terrain model + image (mean of 3 seeds) | 0.79 | 0.75 | 0.77 | 0.769 |

Precision, recall and F1 pool the cells of all sites. AP (average precision) needs no threshold and is averaged over sites, so large sites don't dominate.

![Average precision per site](reports/per_site_ap.png)

| Comparison (AP per site) | Mean difference | 95% CI | Better on |
|---|---:|---|---:|
| Trees with image − slope threshold | +0.062 | +0.045 to +0.083 | 47 of 48 sites |
| Trees with image − trees without image | +0.034 | +0.022 to +0.048 | 45 of 48 |
| U-Net − slope threshold | +0.051 | +0.034 to +0.071 | 46 of 48 |
| U-Net − trees with image | −0.011 | −0.018 to −0.004 | 12 of 48 |

- **Learning helps on almost every site, but the gain is modest.** Slope alone already explains most of what can be predicted.
- **The image adds information that the terrain model lacks.** About half of the gain disappears without it. A plausible reason is that small steep features cast shading in the image even when stereo matching smooths them away, but I didn't test this.
- **The U-Net does not beat the trees, with any of three seeds.** Its mean AP is 0.766, 0.771 and 0.770 for seeds 0, 1 and 2, always below the trees, and each run's 95% CI against the trees excludes zero. The trees hardly depend on the seed: 0.780 in all three runs. The gap is small, about 0.01 AP. It is a small network trained on about 32 sites, so this doesn't show that a larger one couldn't win.
- **The gain is largest where hazards are rare.** On the 16 sites with the fewest hazards, AP rises from 0.54 to 0.63. On the 16 with the most, it goes from 0.89 to 0.92.
- **Small hazards are still missed.** The best model finds 92% of cells that are more than three-quarters steep, but only 32% of cells that are 10–25% steep ([table](reports/recall_by_steep_share.csv)). A map like this finds slopes and scarps. It doesn't replace HiRISE.
- **Some false alarms come from the input itself.** CTX terrain models contain artificial steps where stereo matching failed. One of them is a straight step tens of meters high that neither the image nor HiRISE shows, and the model flags it with confidence. In 8.5% of the false alarms CTX claims more than 15° while HiRISE is at least 8° flatter ([table](reports/false_alarms.csv)).

The maps show the two sites where the trees improve F1 most and the two where they hurt it most. Each panel is a crop of up to 240 × 240 cells, while the F1 below it covers the whole site.

![Hazard maps](reports/maps.png)

Blue: hazard found, orange: false alarm, black: hazard missed.

### Does a better map give a better route?

For each site, 5 random start–goal pairs at least 2 km apart are connected with the cheapest path, where a cell flagged as hazardous costs 20 times its length. The route is planned on the predicted map and checked on the HiRISE map (Dijkstra, 8 neighbors).

| Map used for planning | Hazardous cells per km | Routes with no hazard | Detour |
|---|---:|---:|---:|
| none (straight as possible) | 9.3 | 12% | 0% |
| CTX slope, max-F1 threshold | 6.8 | 14% | 9% |
| Boosted trees, max-F1 threshold | 6.0 | 15% | 8% |
| CTX slope, 95%-recall threshold | 6.2 | 14% | 23% |
| Boosted trees, 95%-recall threshold | 4.9 | 24% | 21% |
| CTX slope, cost proportional to probability | 5.3 | 19% | 10% |
| **Boosted trees, cost proportional to probability** | **4.4** | **24%** | 13% |
| HiRISE itself (upper bound) | 1.7 | 70% | 11% |

- **Don't threshold the map before planning.** Using the predicted probability directly as a cost beats both thresholds for the trees: fewer hazardous cells than the cautious threshold, with a detour of 13% instead of 21%. Slope is turned into a probability with a monotonic curve fitted on the training sites.
- With probability costs, the learned map saves 5 hazardous cells per route compared with the slope map (95% CI 4 to 7). At the cautious threshold, routes planned on the learned map cross 10 fewer hazardous cells each than routes planned on the slope map (95% CI 7 to 14, resampling sites), with a similar detour.
- The remaining distance to the HiRISE row is the cost of planning with 20 m data. Three out of four routes still cross at least one hazardous cell.

### Can the probabilities be trusted?

Route costs above use the predicted probability directly, so "80%" should mean that about 80% of such cells are hazardous. Two corrections fitted on the validation sites (Platt scaling and isotonic regression) were tested as well.

| Method | Calibration error, pooled | Median per site | Worst site | Brier score per site |
|---|---:|---:|---:|---:|
| CTX slope turned into a probability | 0.005 | 0.045 | 0.30 | 0.079 |
| **Boosted trees, uncorrected** | 0.007 | **0.035** | 0.29 | **0.068** |
| Boosted trees + Platt | 0.008 | 0.042 | 0.31 | 0.070 |
| Boosted trees + isotonic | 0.012 | 0.040 | 0.31 | 0.070 |
| U-Net (seed 0) | 0.012 | 0.049 | 0.32 | 0.071 |

Calibration error is the average gap between predicted probability and observed share over 10 probability bins. The Brier score is the mean squared error of the probability. Lower is better for both.

- **Averaged over all sites, yes.** Cells to which the trees give 80–90% are hazardous 83% of the time.
- **On a single new site, less so.** The predicted hazardous share is off by more than 5 percentage points on 13 of 48 sites. The worst site has 55% hazardous cells and the trees predict 26%. The CTX slope and the U-Net miss that site just as badly. The pooled curve hides this because errors of opposite sign cancel.
- **The errors lean toward the average.** The 16 sites with the fewest hazards are overestimated by a median of 2.6 points, and the 16 with the most are underestimated by 2.7.
- **Correcting on 6 validation sites makes things worse on average.** The Brier score rises by 0.0019 with Platt scaling (95% CI 0.0005 to 0.0034) and by 0.0018 with isotonic regression (0.0005 to 0.0032). About half of the sites do improve, but sites whose predicted share is off by more than 10 points go from 1 to 7. Six sites are too few to represent a new one, so the uncorrected probabilities stay in use.

![Calibration](reports/calibration.png)

### The two terrain models are not aligned

Before any learning, the HiRISE model had to be shifted by a **median of 250 m (up to 717 m)** to match CTX. The north–south part of the shift grows with latitude, by 8.4 m per degree (R² 0.55, Spearman 0.75).

I don't know the cause. In 16 sites checked, both products declare the same sphere (3,396,190 m) and the same projection, so it isn't a simple mismatch of coordinate systems. Adding elevation to the regression doesn't improve it either (R² 0.56).

Skipping this step lowers the mean per-site AP of the CTX slope from 0.72 to 0.53, a bigger effect than any model choice here. The labels would simply sit on the wrong cells.

![Offset and slope bias](reports/coregistration_and_bias.png)

CTX also flattens terrain. Where HiRISE measures 5–10°, the median CTX slope is 26% lower. So using the 15° limit directly on CTX finds only 56% of the hazardous cells. A CTX threshold of 8° finds 80% and wrongly flags 12% of the safe cells ([table](reports/ctx_threshold.csv)).

### Would more sites help?

Probably not much, for this model. With the same test sites, the mean AP gain over the slope is +0.013 with 2 training sites, +0.051 with 8, +0.058 with 16 and +0.062 with about 32. Doubling from 16 to 32 adds only 0.004 (95% CI 0.001 to 0.007). Better inputs or features are a more promising direction than more of the same data. The curve was measured for the trees only, and a U-Net may need more data.

![Learning curve](reports/learning_curve.png)

### With a 25° limit

The same comparison with hazard defined as steeper than 25° gives the same picture. Hazardous cells drop to 9.6%, the slope threshold reaches a mean AP of 0.567 and the trees 0.635 (+0.068, 95% CI +0.050 to +0.088, better on 42 of 48 sites).

## Method

1. **Site selection.** Random HiRISE terrain models between 50° S and 50° N from the USGS archive, at least 5° apart, each paired with a CTX model that covers it. Only the needed windows are read from the cloud-optimized files.
2. **Co-registration.** Both models are high-pass filtered and matched by normalized cross-correlation within ±1.2 km. Sites with correlation below 0.7 or a residual shift are dropped.
3. **Label.** Slope is computed with Horn's 3×3 method on a ~5 m grid. East–west spacing is corrected with cos(latitude).
4. **Models.** Boosted trees use 15 features (slope at several scales, roughness, relative height, curvature, image texture). The U-Net is small and gets 6 channels.
5. **Validation.** 5 folds over sites. In each fold, 6 sites are set aside for thresholds and early stopping. Confidence intervals resample sites and not cells, because neighboring cells aren't independent.

## Run it

```bash
pip install -r requirements.txt pytest
bash tests/smoke_test.sh                                   # unit tests + synthetic sites, no download

python src/build_dataset.py --out data/sites --n-sites 48  # streams from the USGS archive
python src/run_cv.py --methods slope hgb hgb_dem --save-preds
for s in 0 1 2; do python src/run_cv.py --methods unet --seed $s --save-preds; done   # 15-60 min per seed on 4 CPU cores
for s in 1 2; do python src/run_cv.py --methods hgb --seed $s --out runs/hgb_seeds; done   # seed check for the trees, not in the tables
python src/report.py && python src/analysis.py
for p in f1 r95 soft; do python src/traverse.py --point $p; done
python src/calibration.py
python src/learning_curve.py
python src/run_cv.py --methods slope hgb --thr 25 --out runs/thr25
```

## Limitations

- **The sites are not a random sample of Mars.** HiRISE models exist where scientists or landing-site teams asked for them.
- **The selection favors textured terrain.** Of 96 candidates, 21 were dropped for low correlation, 13 had no CTX model and 12 failed for other reasons. Smooth plains correlate poorly, so they are underrepresented.
- **The hazard definition is mine.** 15° and 10% are reasonable round numbers, not a mission requirement. Rocks, sand and roughness below 5 m are not covered.
- **HiRISE is treated as truth.** Its own stereo-matching errors end up in the labels.
- The route test ignores vehicle size, turning and heading-dependent slope.
- This is a learning project. Don't use it for real landing-site decisions.

## Sources

- USGS Astrogeology, [Analysis Ready Data](https://stac.astrogeology.usgs.gov/): controlled HiRISE and CTX terrain models and orthoimages.
- A. S. McEwen et al., "Mars Reconnaissance Orbiter's High Resolution Imaging Science Experiment (HiRISE)," *JGR Planets*, 112, E05S02, 2007.
- M. C. Malin et al., "Context Camera Investigation on board the Mars Reconnaissance Orbiter," *JGR Planets*, 112, E05S04, 2007.
- B. K. P. Horn, "Hill shading and the reflectance map," *Proceedings of the IEEE*, 69(1), 14–47, 1981.
