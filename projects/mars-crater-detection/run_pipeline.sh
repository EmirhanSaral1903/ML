#!/usr/bin/env bash
# Gerçek veriyle tüm boru hattı. Proje kökünden çalıştır:  bash run_pipeline.sh
# Veri USGS'den otomatik indirilir (bkz. src/download_data.py).
set -euo pipefail
cd "$(dirname "$0")"

QUAD=mc22_mare_tyrrhenum_dir
BBOX="100 -28 115 -13"   # lon_min lat_min lon_max lat_max (derece, doğu boylamı)
RASTER=data/raw/themis_region.tif
CATALOG=data/raw/robbins_region.csv
P=data/processed
R=results
MIN_D=1.5          # km; katalog tamlık sınırının (~1 km) üstünde
MODEL=yolo11n.pt   # GPU varsa yolo11s.pt dene
EPOCHS=80
DEVICE=cpu         # GPU varsa: 0

python src/download_data.py --quad $QUAD --bbox $BBOX --out data/raw
# min-px 10 = katalogdaki tüm kraterler (>= 1 km) etiketlenir; değerlendirme yine MIN_D ile yapılır
python src/make_labels.py --raster $RASTER --catalog $CATALOG --out $P --tile 640 --stride 512 --min-px 10
python src/visualize_labels.py --data $P --n 16 --only-labeled --out $R/label_check.png
echo ">>> $R/label_check.png dosyasını gözle kontrol et. Kutular kaymışsa DURDUR (Ctrl+C)."
read -r -p "Devam etmek için Enter..."

python src/split.py --data $P --block-px 2560 --ratios 0.7 0.15 0.15 --seed 42

# Hough parametreleri validation kümesinde seçildi (bkz. README, Bölüm 10)
python src/hough_baseline.py --raster $RASTER --meta $P/meta.json --out $R/hough_preds.csv \
    --split-csv $P/split.csv --split test --min-r 5 --max-r 80 --param1 ${HOUGH_P1:-100} --param2 ${HOUGH_P2:-20}
python src/evaluate.py --pred $R/hough_preds.csv --gt $P/craters_gt.csv --raster $RASTER \
    --split-csv $P/split.csv --split test --min-diam-km $MIN_D --label Hough --out $R/hough_eval

python src/train.py --data $P/yolo/data.yaml --model $MODEL --epochs $EPOCHS --patience 20 --batch 8 --device $DEVICE --name yolo11n_mc22
python src/infer_large.py --raster $RASTER --weights runs/crater/yolo11n_mc22/weights/best.pt \
    --meta $P/meta.json --out $R/yolo_preds.csv --split-csv $P/split.csv --split test --device $DEVICE
python src/evaluate.py --pred $R/yolo_preds.csv --gt $P/craters_gt.csv --raster $RASTER \
    --split-csv $P/split.csv --split test --min-diam-km $MIN_D --label YOLO --out $R/yolo_eval
