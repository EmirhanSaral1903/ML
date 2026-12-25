# Mars rover terrain segmentation: AI4Mars + U-Net

**English** | [Türkçe (full version)](README.tr.md)

Semantic segmentation of Curiosity (MSL) Navcam images into four terrain classes: **soil, bedrock, sand and big rock**. A map like this is an input to rover path planning. Sand is a slip and entrapment risk, and big rocks are obstacles.

## Results

322 test images labeled by JPL experts, scored at the original 1024 px. mIoU is the mean of the per-class IoU.

| Model | mIoU | Soil | Bedrock | Sand | Big rock |
|---|---:|---:|---:|---:|---:|
| Random Forest, hand-made features | 0.372 | 0.499 | 0.497 | 0.460 | 0.031 |
| U-Net R34 | 0.669 | 0.916 | 0.802 | 0.855 | 0.102 |
| U-Net R34 + big-rock logit shift (chosen on validation) | **0.674** | 0.916 | 0.808 | 0.856 | 0.114 |

- **Soil, bedrock and sand work** (IoU 0.81–0.92). The largest gain over the baseline is in sand, the riskiest terrain for a rover.
- **Big rock does not work.** More than half of the big-rock pixels are found, but 89% of the pixels predicted as big rock are wrong. The model isn't usable as a rock detector.
- **12% of the sand is missed**, and almost all of it is labeled bedrock. For path planning this is the dangerous direction of error, because it shows hazardous ground as safe.
- **Pixel accuracy is misleading here.** It is 0.923 while mIoU is 0.669.

![Example predictions](reports/samples_test_min1.jpg)

### Where the big-rock error comes from

86% of the false big-rock pixels are bedrock according to the experts. There are ten times more false positives per true positive on the test set than on validation. Two factors dominate:

- big rock is three times rarer in the test set,
- the model mistakes test-set bedrock for big rock four times more often.

The second factor depends on how many experts labeled the pixel:

| Bedrock pixels | Labeled big rock by the model |
|---|---:|
| labeled by all three experts | 0.54% |
| labeled by only one or two experts | 4.1% |
| validation set (crowd labels) | 0.65% |

Where three experts agree, the error rate equals that of validation. The extra errors are in pixels that fewer experts labeled. These are probably ambiguous borders, but I did not check them one by one.

### A calibration that worked on validation but hardly on test

Class weights in the loss push predictions toward the rare class. Adding a constant b = −1.75 to the big-rock logit, chosen on validation only, raises validation IoU for that class from 0.48 to 0.56. On the test set it moves only from 0.102 to 0.114. This is consistent with the analysis above: most test errors come from ambiguous bedrock, and a single constant can't separate those cases.

## Method

- **Data.** [AI4Mars](https://zenodo.org/records/15995036) merged-0.6, MSL Navcam subset: 16,064 crowd-labeled training images and 322 expert-labeled test images. `download_ai4mars.py` reads the zip's central directory over HTTP Range requests and fetches only the files it needs (~6 of 16 GB).
- **Split by Martian day.** The rover takes many near-identical images on the same day. A random split would leak scenes into validation, so whole days are held out. Training and test share no days. In a local sample of 499 images, the boundary between day groups always falls at night, so no day is cut in two.
- **Model.** U-Net with an ImageNet-pretrained ResNet34 encoder, 512 px input, cross-entropy weighted by 1/√frequency, AdamW, 25 epochs (~3.3 h on a Colab GPU).
- **Augmentation.** Random crop, horizontal flip, and brightness, contrast and gamma changes. No vertical flips or rotations, because the horizon direction carries information.
- **Baseline.** Random Forest on nine per-pixel features: brightness, local mean and standard deviation at two scales, Sobel gradient, LoG at two scales, and image row.

## Run it

```bash
pip install -r requirements.txt pytest
SYNTH=1 bash tests/smoke_test.sh     # synthetic data, no download
```

For real training, open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Colab. The manual commands are in the [Turkish README](README.tr.md#4-kurulum-ve-çalıştırma).

## Limitations

- One architecture and one seed. The variance between runs was not measured.
- The 322 test images come from only 48 Martian days.
- Input is reduced to 512 px, which blurs narrow sand strips and small rocks.
- Images are single-frame and grayscale. Stereo depth is available in the dataset but not used.
- I did not compare these numbers with the AI4Mars paper, because the data version and split may differ.

## Sources

- R. M. Swan et al., "AI4Mars: A Dataset for Terrain-Aware Autonomous Driving on Mars," *CVPR Workshops*, 2021. Data: Zenodo 15995036, CC-BY-4.0.
- [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
