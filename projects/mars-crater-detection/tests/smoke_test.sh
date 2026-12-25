#!/usr/bin/env bash
# Boru hattını sentetik veriyle uçtan uca çalıştırır (YOLO eğitimi hariç).
# Proje kökünden çalıştır:  bash tests/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/synthetic
python tests/make_synthetic.py --out $D
python src/make_labels.py --raster $D/synthetic_mars.tif --catalog $D/synthetic_catalog.tsv \
    --out $D/processed --tile 640 --stride 512 --min-px 10
python tests/check_labels.py --catalog $D/synthetic_catalog.tsv --gt $D/processed/craters_gt.csv
python src/split.py --data $D/processed --block-px 1536 --ratios 0.6 0.2 0.2
python src/visualize_labels.py --data $D/processed --n 9 --only-labeled --out $D/results/label_check.png
python src/hough_baseline.py --raster $D/synthetic_mars.tif --meta $D/processed/meta.json \
    --out $D/results/hough_preds.csv --min-r 5 --max-r 70
python src/evaluate.py --pred $D/results/hough_preds.csv --gt $D/processed/craters_gt.csv \
    --raster $D/synthetic_mars.tif --min-diam-km 1.0 --label Hough --out $D/results/hough_eval
python -m pytest -q tests/test_onnx.py
echo "SMOKE TEST OK"
