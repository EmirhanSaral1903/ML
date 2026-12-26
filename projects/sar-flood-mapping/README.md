# Flood mapping with Sentinel-1 SAR: Sen1Floods11 + U-Net

**English** | [Türkçe (full version)](README.tr.md)

Pixel-wise water segmentation in Sentinel-1 radar images (VV and VH). Radar sees through clouds and at night, so it is often the only usable satellite source while a flood is happening.

The main question is **how well a model works on a flood it has never seen**. Classical thresholds and a U-Net are therefore compared in an 11-fold leave-one-event-out test, in addition to the dataset's official split.

## Results

Each flood event is tested with a model that saw nothing of that event. Pixels of all 11 events are pooled.

| Method | Water IoU | Precision | Recall | Worst event |
|---|---:|---:|---:|---|
| JRC permanent water (lower bound) | 0.285 | 0.96 | 0.29 | Somalia 0.00 |
| Global VH threshold | 0.480 | 0.69 | 0.61 | Somalia 0.14 |
| Otsu labels shipped with the dataset | 0.495 | 0.62 | 0.71 | Somalia 0.15 |
| Boosted trees, pixel values only | 0.479 | 0.69 | 0.61 | Somalia 0.15 |
| Boosted trees + local mean and texture | 0.559 | 0.74 | 0.70 | Somalia 0.24 |
| **U-Net (ResNet34)** | **0.598** | 0.72 | 0.78 | Somalia 0.23 |

![IoU per event](reports/loeo_per_event.png)

- Against the best threshold method, the U-Net wins on 9 of 11 events. It loses on Bolivia (−0.04) and India (−0.06).
- Results range from 0.23 to 0.84 depending on the event. That range describes what to expect on a new flood better than the average does.
- IoU alone can mislead. Sri Lanka scores 0.68, but only 34% of the actual *flood* water (water outside the JRC permanent-water mask) is found there. The score comes mostly from rivers and lakes that are already mapped.

### Where does the gain come from?

The same boosted-tree model was trained twice: once on the VV and VH values of the pixel alone, and once with local means (3–31 px) and standard deviations added ([`baseline_trees.py`](src/baseline_trees.py)).

| Step | IoU | Mean change per event (95% CI over events) |
|---|---:|---|
| Single VH threshold | 0.480 | |
| + both bands, any decision rule | 0.479 | 0.00 (−0.03 to +0.03) |
| + local neighborhood | 0.559 | +0.07 (+0.03 to +0.11) |
| + features learned by the U-Net | 0.598 | +0.06 (+0.02 to +0.10) |

- **A pixel's own value holds little more than one threshold already uses.** Combining VV and VH brings nothing on average.
- **About two thirds of the pooled gain over the threshold comes from simple neighborhood statistics** that train on a CPU in minutes. The U-Net earns the last third.
- On India the trees beat the U-Net (0.52 against 0.47), and on Paraguay and Somalia the two are level.

### How optimistic is the official test split?

The official training, validation and test chips come from the same 10 events. The U-Net scores 0.682 there and 0.595 when the same events are held out. This is not all memorization, because methods that learn nothing also drop:

| Method | Official test | Events held out | Difference |
|---|---:|---:|---:|
| U-Net | 0.682 | 0.595 | 0.087 |
| Otsu (shipped) | 0.554 | 0.487 | 0.068 |
| Global VH threshold | 0.530 | 0.478 | 0.051 |

Most of the gap comes from the two tests using different chips. Averaged over events, the part specific to the U-Net is only 0.01–0.03 compared with these two methods (0.05 compared with a VV threshold), but it is large for single events such as Somalia.

Three training seeds on the official split give a test IoU of 0.680–0.687, so the differences above are not seed noise.

### Why India and Somalia are weak

Comparing models on **identical chips** separates "hard chips" from "unseen event":

| Event | Chips | Event not seen in training | Event seen (3 seeds) | Otsu |
|---|---|---:|---:|---:|
| India | official test (14) | 0.680 | 0.665–0.702 | 0.704 |
| India | official train (40) | 0.300 | — | 0.316 |
| Somalia | official test (6) | **0.334** | **0.566–0.611** | 0.367 |
| Somalia | official validation (5) | 0.052 | 0.014–0.067 | 0.092 |

- **India is a case of hard chips.** Having seen the event brings nothing on the test chips. The low event score comes from 40 difficult chips, where Otsu fails too. 55% of the false alarms lie within 50 m of labeled water, while only 23% of the land does.
- **Somalia is partly a generalization problem.** With the same radar input, a model that saw other Somalia chips scores almost twice as high on the test chips. The five validation chips fail for every model.

An earlier version of this analysis concluded that VV/VH can't separate water from land in Somalia. The same-chip comparison showed that this was wrong. These comparisons rest on 5–40 chips, so read them as evidence and not as precise estimates.

![Worst chips in India](reports/errors/worst_India.png)

## Method

- **Data.** Sen1Floods11 v1.1, hand-labeled part: 446 chips of 512×512 px at 10 m, 11 flood events. Downloaded over plain HTTPS (~0.7 GB).
- **Leave-one-event-out.** For each event, the model trains on the official training chips of the other 10 events, and the decision threshold is chosen on their validation chips. The test uses all chips of the held-out event. Thresholds of the classical methods are also re-selected in every fold.
- **U-Net.** ImageNet-pretrained ResNet34 encoder, 256 px crops, flips and 90° rotations, ±1 dB gain jitter, unweighted cross-entropy, AdamW, 60 epochs. 13 trainings in total, 10–12 minutes each on a Colab GPU.
- **Verification.** Classical scores were computed independently on CPU and in Colab. All 55 event–method values match.

## Run it

```bash
pip install -r requirements.txt pytest
SYNTH=1 bash tests/smoke_test.sh     # synthetic data, no download
```

For real training, open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Colab. The manual commands are in the [Turkish README](README.tr.md#7-klasör-yapısı-ve-çalıştırma).

## Limitations

- Only 11 events. Per-event results depend on the character of a single flood.
- Each held-out fold was trained once. Seed variance was measured only on the official split.
- In the leave-one-event-out runs, the band mean and standard deviation used for normalization came from all official training chips, so they included the held-out event (no labels involved). The code now computes them per fold. I retrained the three folds whose statistics change most (up to 0.3 dB in the mean, 7% in the standard deviation). IoU goes from 0.845 to 0.839 on Mekong, 0.467 to 0.486 on India and 0.573 to 0.551 on Ghana, a mean change of −0.003 ([table](reports/loeo/norm_fix.csv)). All three stay below the limit I set beforehand, the 0.023 spread between seeds on Bolivia, but Ghana only just. At a fixed threshold of 0.5 Ghana doesn't change (+0.001). So I found no sign that the old scores were inflated, but with one run per fold an effect of about 0.02 can't be ruled out. The tables on this page still use the original models. The new runs were on a CPU instead of a Colab GPU. The tree and threshold results are not affected.
- Radar only. Sentinel-2 bands and terrain layers (slope, HAND) were not used.
- I did not verify how the shipped Otsu labels were produced. They are the strongest threshold result, so this matters.
- "Flood water" is defined by the JRC permanent-water map, and errors in that map carry over.

## Sources

- D. Bonafilia et al., "Sen1Floods11: A Georeferenced Dataset to Train and Test Deep Learning Flood Algorithms for Sentinel-1," *CVPR Workshops*, 2020.
- J.-F. Pekel et al., "High-resolution mapping of global surface water and its long-term changes," *Nature*, 540, 418–422, 2016.
