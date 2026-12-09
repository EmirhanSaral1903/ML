#!/usr/bin/env bash
# Gerçek veriyle tüm boru hattı. Proje kökünden çalıştır:  bash run_pipeline.sh
# Önce README'deki "Veri" bölümüne göre data/raw/ altına raster ve kataloğu koy.
set -euo pipefail
cd "$(dirname "$0")"

RASTER=data/raw/themis_region.tif
CATALOG=data/raw/RobbinsCraters_20121016.tsv
P=data/processed
R=results
MIN_D=1.5          # km; katalog tamlık sınırının (~1 km) üstünde
MODEL=yolo11s.pt
EPOCHS=100
DEVICE=0           # GPU yoksa: cpu

python src/make_labels.py --raster $RASTER --catalog $CATALOG --out $P --tile 640 --stride 512 --min-px 15
python src/visualize_labels.py --data $P --n 16 --only-labeled --out $R/label_check.png
echo ">>> $R/label_check.png dosyasını gözle kontrol et. Kutular kaymışsa DURDUR (Ctrl+C)."
read -r -p "Devam etmek için Enter..."

python src/split.py --data $P --block-px 5120 --ratios 0.7 0.15 0.15

python src/hough_baseline.py --raster $RASTER --meta $P/meta.json --out $R/hough_preds.csv \
    --split-csv $P/split.csv --split test
python src/evaluate.py --pred $R/hough_preds.csv --gt $P/craters_gt.csv --raster $RASTER \
    --split-csv $P/split.csv --split test --min-diam-km $MIN_D --label Hough --out $R/hough_eval

python src/train.py --data $P/yolo/data.yaml --model $MODEL --epochs $EPOCHS --device $DEVICE --name baseline
python src/infer_large.py --raster $RASTER --weights runs/crater/baseline/weights/best.pt \
    --meta $P/meta.json --out $R/yolo_preds.csv --split-csv $P/split.csv --split test --device $DEVICE
python src/evaluate.py --pred $R/yolo_preds.csv --gt $P/craters_gt.csv --raster $RASTER \
    --split-csv $P/split.csv --split test --min-diam-km $MIN_D --label YOLO --out $R/yolo_eval
