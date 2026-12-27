# ML

[![tests](https://github.com/EmirhanSaral1903/ML/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/EmirhanSaral1903/ML/actions/workflows/tests.yml)

**English** | [Türkçe](README.tr.md)

Machine learning projects in remote sensing and planetary mapping, by Emirhan Saral, a Geomatics Engineering student at Gebze Technical University.

Every project follows the same rules: a simple classical baseline to beat, test data that is separated by region, day or event, thresholds chosen on validation data only, and an error analysis that says where the model fails.

## Projects

![One input and one model output from four projects](docs/overview.png)

*One example from each of the first four projects. Flood and slope outputs are colored by comparison with the reference data; the terrain output shows the predicted class.*

### [Mars crater detection](projects/mars-crater-detection/)

YOLO on 100 m/px THEMIS thermal images, with labels generated from the Robbins crater catalog through the map projection. F1 is 0.68–0.80 against 0.46–0.70 for a Hough baseline. In two regions never seen in training it is 0.59 and 0.65 (Hough 0.40 and 0.51), and about 25 labeled craters recover most of the loss caused by the threshold. Training on two regions with the same number of tiles raises F1 in an unseen region from 0.57 to 0.71 (mean of three training seeds). Also covers ONNX/INT8 export, including what quantization costs at a fixed threshold.

### [Mars rover terrain segmentation](projects/mars-terrain-segmentation/)

U-Net on Curiosity Navcam images (AI4Mars), tested on expert labels. mIoU is 0.674 against 0.372 for a Random Forest. Soil, bedrock and sand reach IoU 0.81–0.92. Big rocks fail at 0.11, and the README analyzes why.

### [Flood mapping with Sentinel-1 radar](projects/sar-flood-mapping/)

Water segmentation on Sen1Floods11, with each of the 11 flood events held out in turn. The U-Net reaches a pooled IoU of 0.60, boosted trees with simple neighborhood features 0.56, and the best threshold method 0.50. Also measures how optimistic the dataset's official split is.

### [Slope hazard from orbital terrain models](projects/mars-slope-hazard/)

Predicts the steep slopes seen by HiRISE from 20 m CTX terrain models, at 48 sites tested in 5 folds. Boosted trees beat a tuned slope threshold on 47 of 48 sites (mean AP 0.78 against 0.72), and a small U-Net doesn't beat the trees. The two cameras' terrain models first had to be aligned by a median of 250 m. Also tests whether the better map gives safer rover routes.

### [Hyperspectral target and anomaly detection](projects/hyperspectral-detection/)

Endmember extraction (VCA, N-FINDR), linear unmixing, target detection (SMF, ACE, CEM) and RX anomaly detection written with NumPy, with readers for AVIRIS, EnMAP and CRISM data. The reported results are on a synthetic Cuprite scene. These are classical statistical detectors, not trained models. README in Turkish.

## Repository

```
ML/
├── projects/       # portfolio projects, each with its own README, code and requirements.txt
├── docs/           # overview figure, tested versions, plan for the next project (Turkish)
├── fundamentals/   # algorithms from scratch with NumPy (planned, empty so far)
├── courses/        # course and book exercises (planned, empty so far)
└── notes/          # concept notes and derivations (planned, empty so far)
```

- **Data, model weights and raw outputs are not committed.** Each README explains how to get the data. Result tables and figures are under `reports/`.
- **Each project has its own `requirements.txt`** and fixed random seeds. The exact versions that pass all tests are in [`docs/tested-versions.txt`](docs/tested-versions.txt).
- **Every push runs all projects on synthetic data** ([workflow](.github/workflows/tests.yml)). This checks that the code works. It doesn't reproduce the reported scores.
- Notebook outputs are cleared before committing, and permanent code lives in `src/`.
- API keys stay in `.env`, which is never committed.
- Code and data from team projects (KIRAY, Rover) are not published here without explicit permission.

Code comments and the detailed READMEs (`README.tr.md`) are in Turkish.

The code was developed with AI assistance (Claude Code).

## License

Code is released under the [MIT license](LICENSE). Third-party data, images and libraries keep their own licenses.
