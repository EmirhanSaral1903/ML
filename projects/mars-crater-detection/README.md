# Mars crater detection: THEMIS + Robbins catalog + YOLO

**English** | [Türkçe (full version)](README.tr.md)

An end-to-end pipeline that detects impact craters in thermal infrared images of Mars and checks the result, crater by crater, against a scientific crater catalog.

Two things set it apart from a standard object detection exercise:

1. **Labels are generated, not downloaded.** Catalog entries (latitude, longitude, diameter) are projected into the raster's own coordinate system. The east–west stretch of the equirectangular projection (1/cos φ) is handled explicitly.
2. **Evaluation is tied to a scientific output.** Besides detection metrics, the crater size–frequency distribution (SFD) is compared with the catalog. The SFD is the main input for estimating surface ages by crater counting.

## Results

Craters ≥ 1.5 km, matched on the sphere at scene level. The score threshold was chosen on the validation set and never changed on test data.

| Test set | Craters | YOLO11n F1 / AP | Hough F1 / AP |
|---|---:|---|---|
| MC-22, split seed 42 | 119 | **0.68 / 0.65** | 0.46 / 0.36 |
| MC-22, split seed 7 | 109 | **0.80 / 0.76** | 0.70 / 0.59 |
| MC-12, a region never seen in training | 1,914 | **0.59 / 0.64** | 0.40 / 0.27 |
| MC-20, a region never seen in training | 1,542 | **0.65 / 0.66** | 0.51 / 0.36 |

- YOLO beats the classical Hough baseline in every test. The gap in AP is largest on MC-12, where many craters are eroded and have no sharp rim.
- The median diameter error is about 3%, with no systematic bias.
- The two MC-22 splits differ by 0.12 in F1. With ~110 craters per test set, a single run would be misleading.
- Resampling the test area in 111 km blocks gives a 95% interval for the F1 gain over Hough that stays above zero in every test, but the MC-22 scores themselves are very uncertain:

| Test | YOLO F1 (95% CI) | Gain over Hough (95% CI) | Blocks |
|---|---|---|---:|
| MC-22 s42 | 0.68 (0.50–0.89) | +0.22 (0.08–0.32) | 12 |
| MC-22 s7 | 0.80 (0.70–0.90) | +0.10 (0.02–0.17) | 12 |
| MC-12 | 0.59 (0.55–0.63) | +0.19 (0.16–0.21) | 64 |
| MC-20 | 0.65 (0.61–0.69) | +0.14 (0.12–0.16) | 64 |

- The model does not transfer cleanly to new regions. Precision stays at 0.95–0.96, but recall drops to 0.42 (MC-12) and 0.50 (MC-20). On MC-12, 61% of the missed craters *were* detected, with scores below the threshold.

![Evaluation on MC-12](reports/mc12_yolo_eval/evaluation.png)

### About 25 labeled craters fix most of the threshold problem

Suppose someone labels one 111 km block of the new region and re-selects the score threshold there, without retraining. [`few_label_threshold.py`](src/few_label_threshold.py) measures F1 on the *rest* of the region, over 2,000 random draws.

| Threshold chosen on | MC-12 F1 | MC-20 F1 |
|---|---|---|
| training region (no new labels) | 0.59 | 0.65 |
| 1 block, ~25 craters | 0.69 (0.67–0.71) | 0.72 (0.70–0.74) |
| 4 blocks, ~100 craters | 0.70 (0.69–0.71) | 0.74 (0.72–0.75) |
| best possible threshold | 0.71 | 0.74 |

Ranges cover 80% of the draws. The "labels" come from the catalog, so a person's own labels could do worse.

![Threshold from a few labels](reports/few_label/few_label_threshold.png)

### Training on two regions instead of one

The same YOLO11n was retrained with 152 tiles, as before, but half from MC-22 and half from MC-20 ([`mix_regions.py`](src/mix_regions.py)). Every other training setting is identical. MC-12 stays unseen by both models.

Both setups were trained with three training seeds (42, 0, 1) on fixed tiles ([`run_seeds.sh`](run_seeds.sh)). Mean F1, with the individual runs in seed order:

| Test | MC-22 only | MC-22 + MC-20 | Mean gain | Worst two-region run − best single-region run |
|---|---|---|---|---|
| **MC-12, unseen by both** | 0.57 (0.59, 0.57, 0.55) | **0.71** (0.73, 0.67, 0.74) | +0.15 | **+0.09** |
| MC-20 test tiles, region now in training | 0.64 (0.61, 0.66, 0.66) | **0.76** (0.79, 0.74, 0.76) | +0.12 | +0.08 |
| MC-22 s42 test tiles | 0.68 (0.68, 0.68, 0.68) | 0.71 (0.71, 0.68, 0.76) | +0.03 | 0.00 (ranges overlap) |

On MC-12, the worst two-region run beats the best single-region run, in F1 and in AP (0.70 against 0.65 on average). The gain there is not seed luck. On MC-22 no gain can be claimed.

Seed 42 in detail, with bootstrap intervals over the test area:

| Test | Trained on MC-22 only: F1 / AP | Trained on MC-22 + MC-20: F1 / AP | F1 gain (95% CI) |
|---|---|---|---|
| **MC-12, unseen by both** (1,914 craters) | 0.59 / 0.64 | **0.73 / 0.70** | +0.14 (0.12–0.16) |
| MC-20 test tiles (155), region now in training | 0.61 / 0.69 | **0.79 / 0.76** | +0.18 (0.09–0.28) |
| MC-22 s42 test tiles (119) | 0.68 / 0.65 | 0.71 / 0.66 | +0.03 (−0.02–0.08) |

- On MC-12, recall rises from 0.39–0.43 to 0.53–0.65 across the seeds, while precision drops from 0.96–0.97 to 0.86–0.94.
- **Most of the gain is a threshold that transfers better.** With the best possible threshold for each model, the mean MC-12 gain shrinks from 0.15 to 0.04 (0.71 → 0.75). The AP gain of 0.06 shows that the ranking improves too. Both smaller gains also hold for the worst pair of runs.
- The MC-22-only model reaches a similar F1 with ~25 labeled MC-12 craters and no retraining (0.69, section above).
- **Limit:** three seeds per setup show the spread only roughly. Only one region pair and one draw of tiles were tried.

Unless a table says otherwise, all other results on this page use the MC-22-only models. Tables: [every seed](reports/mixed/seeds.csv), [seed summary](reports/mixed/seeds_summary.csv), [seed 42](reports/mixed/summary.csv), [bootstrap](reports/mixed/bootstrap_ci.csv).

### Which sizes are missed?

Share of MC-12 craters found, by catalog diameter. YOLO values are means over three training seeds, with 95% intervals from resampling 111 km blocks ([table](reports/size/recall_by_size.csv)).

| Diameter (km) | Craters | Hough | YOLO, MC-22 only | YOLO, MC-22 + MC-20 |
|---|---:|---:|---|---|
| 1.5–2 | 657 | 0.10 | 0.11 (0.08–0.14) | **0.39** (0.35–0.45) |
| 2–3 | 501 | 0.35 | 0.48 (0.42–0.55) | **0.68** (0.62–0.74) |
| 3–5 | 275 | 0.59 | 0.76 (0.70–0.82) | **0.82** (0.77–0.87) |
| 5–10 | 236 | 0.35 | 0.67 (0.61–0.73) | **0.82** (0.77–0.87) |
| 10–20 | 131 | 0.07 | 0.57 (0.47–0.65) | **0.76** (0.67–0.83) |
| ≥ 20 | 114 | 0.00 | 0.17 (0.11–0.23) | **0.24** (0.17–0.30) |

- **Half of the misses are 1.5–2 km craters**, only 15–20 pixels wide. There the MC-22-only YOLO is no better than Hough at its transferred threshold.
- Almost half of these misses are found but scored too low: with the best possible threshold, recall in this bin rises from 0.11 to 0.51. The 1.5 km cut-off can also add misses here, because a 1.6 km crater measured as 1.4 km is discarded. I didn't measure how many.
- Half of the additional craters found after training on two regions are also in this bin. It is the bin that depends most on the seed (0.27–0.48).
- For craters ≥ 20 km a better threshold hardly helps (0.17 → 0.22), because the tiles are too small for them. The next section addresses this.

![Recall by crater size](reports/size/recall_by_size.png)

### Large craters: a second pass at lower resolution

A tiled scan with 160 px overlap loses craters larger than ~16 km. [`infer_multiscale.py`](src/infer_multiscale.py) scans the scene again at 4× lower resolution with the same weights and keeps only detections ≥ 10 km. Both settings follow from the tile geometry and were not tuned on scores.

| Test | F1, one scale → two | AP | False positives | Recall for ≥ 20 km |
|---|---|---|---|---|
| MC-22 s42 | 0.68 → 0.71 | 0.65 → 0.67 | 12 → 12 | 0/6 → 3/6 |
| MC-22 s7 | 0.80 → 0.81 | 0.76 → 0.77 | 12 → 12 | 0/3 → 1/3 |
| MC-12 | 0.59 → 0.61 | 0.64 → 0.66 | 38 → 40 | **0.18 → 0.42** (n = 114) |
| MC-20 | 0.65 → 0.68 | 0.66 → 0.69 | 44 → 50 | **0.16 → 0.47** (n = 134) |

### How much of the error is an artifact of the metric?

The 1.5 km cut-off is applied separately to detections and catalog. A 1.4 km crater measured as 1.6 km therefore counts as a false positive. `evaluate.py --boundary ignore` matches everything first and applies the cut-off to the catalog diameter only. YOLO's F1 becomes 0.73 / 0.85 / 0.59 / 0.66 (MC-22 s42 / MC-22 s7 / MC-12 / MC-20), and AP becomes 0.73 / 0.85 / 0.69 / 0.71. On MC-22, half of the 12 false positives in each split were caused by the cut-off. The main table keeps the stricter original rule.

### ONNX and INT8

| Format | Size | 1 thread | 4 threads | MC-22 s42 F1 / AP | MC-22 s7 F1 / AP | MC-12 F1 / AP |
|---|---:|---:|---:|---|---|---|
| PyTorch FP32 | 5.5 MB (stored as FP16) | 103 ms | 53 ms | 0.68 / 0.646 | 0.80 / 0.758 | 0.59 / 0.639 |
| ONNX Runtime FP32 | 10.7 MB | 72 ms | 38 ms | 0.68 / 0.646 | 0.80 / 0.758 | 0.59 / 0.639 |
| ONNX Runtime INT8 | 3.3 MB | **47 ms** | **30 ms** | 0.66 / 0.646 | 0.82 / 0.773 | **0.52** / 0.631 |

Median forward pass for one 640 px tile on a shared Intel Xeon 2.30 GHz VM, without I/O and NMS.

- **AP hides the cost of quantization.** INT8 barely changes the ranking, but it lowers scores by 0.04–0.05. At a fixed threshold this costs 0.07 F1 on MC-12. Re-selecting the threshold on validation data recovers about half of that (0.55).
- **Quantizing the whole network breaks it.** The output tensor holds box coordinates (0–640) next to scores (0–1). A shared INT8 scale rounds every score to zero, so AP is 0. The last 24 nodes of the head stay in FP32, and [a unit test](tests/test_onnx.py) covers both cases.
- These are server CPU numbers. I have no Jetson-class hardware, so TensorRT was not measured.

## Method

```
catalog (lat, lon, D) ─┐
                       ├─► make_labels.py ─► tiles + YOLO labels ─► split.py (spatial blocks)
GeoTIFF (THEMIS) ──────┘                                              │
                                              hough_baseline.py ◄─────┴─────► train.py (YOLO)
                                                     │                            │
                                                     │                 infer_large.py / infer_multiscale.py
                                                     └────────► evaluate.py ◄─────┘
```

- **Why THEMIS and not CTX or HiRISE.** Every visible crater has to be in the catalog, otherwise the model is taught that real craters are background. The Robbins catalog is complete down to ~1 km, which is ~10 px in THEMIS (100 m/px). In CTX or HiRISE, thousands of smaller, uncataloged craters would be visible.
- **Projection.** For each crater, four points at D/2 north, south, east and west are computed on the sphere and transformed into the raster's CRS. This gives the correct box in any projection. Predicted diameters use box height only, because width is stretched with latitude.
- **Spatial split.** Tiles are assigned in 256 km blocks, and tiles crossing a block border are discarded (99 of 324). No pixel is shared between training and test.
- **Matching.** Center distance ≤ 0.25·D and diameter error ≤ 0.25·D, computed on the sphere. These tolerances are my choice, not a literature standard.
- **Baseline.** OpenCV Hough circles, with 24 settings compared on validation data. The one with the highest AP was used (F1 0.764; another setting reached 0.775).

## Run it

```bash
pip install -r requirements.txt pytest
bash tests/smoke_test.sh     # synthetic data, no download
bash run_pipeline.sh         # downloads THEMIS + Robbins data from USGS; trains on CPU
```

Training took 36–46 minutes per run on a 4-core CPU. Each step, with its options and design reasons, is described in the [Turkish README](README.tr.md).

## Limitations

- The test sets on MC-22 are small, and only two split seeds were run. The three training seeds of the two-region comparison all use the same split.
- The catalog is a reference, not ground truth. Diameters of eroded craters are uncertain.
- At the default threshold the single-region model finds only 42–50% of the craters in a new region, and the two-region model 53–65% on MC-12. It can't be used there for absolute crater densities or surface ages.
- Craters larger than 50 km are still mostly missed (found: 1 of 19 on MC-12, 9 of 30 on MC-20).
- Only the smallest YOLO11 model was trained, on CPU.

## Sources

- Robbins, S. J., & Hynek, B. M. (2012). A new global database of Mars impact craters ≥1 km: 1. *JGR Planets*, 117, E05004.
- Edwards, C. S., et al. (2011). Mosaicking of global planetary image datasets: 1. *JGR*, 116, E10008.
- Silburt, A., et al. (2019). Lunar crater identification via deep learning. *Icarus*, 317, 27–38.
- Hartmann, W. K. (2005). Martian cratering 8. *Icarus*, 174, 294–320.
- THEMIS Day IR controlled mosaics and the Robbins catalog were downloaded from USGS Astrogeology.
