#!/usr/bin/env bash
# Küçük alt kümede uçtan uca CPU testi (~5 dk, ~0.2 GB indirme).
# Eğitim ağırlıksız (encoder_weights=none) başlar; sayılar anlamlı değildir, sadece kodun çalıştığını gösterir.
set -euo pipefail
cd "$(dirname "$0")/../src"
D=../data/ai4mars_small; S=../data/splits_small; R=../runs/smoke
python download_ai4mars.py --out "$D" --limit 400
python make_splits.py --data "$D" --out "$S"
python train.py --splits "$S" --out "$R/unet" --epochs 2 --size 256 --batch 4 --encoder-weights none --limit 48 --workers 2
python train.py --splits "$S" --out "$R/unet" --epochs 3 --size 256 --batch 4 --encoder-weights none --limit 48 --workers 2 --resume
python evaluate.py --ckpt "$R/unet/best.pt" --splits "$S" --out "$R/unet_eval" --tta --limit 20
python tune_bias.py --ckpt "$R/unet/best.pt" --splits "$S" --out "$R/bias" --tta --limit 8 --grid -2 0 0.5
python evaluate.py --ckpt "$R/unet/best.pt" --splits "$S" --out "$R/bias" --tta --limit 8 --sets val --bias-json "$R/bias/bias.json"
python baseline_rf.py --splits "$S" --out "$R/rf" --n-train 100 --trees 30
python evaluate.py --pred-dir "$R/rf/pred" --splits "$S" --out "$R/rf_eval"
python report.py --log "$R/unet/log.csv" --metrics "unet=$R/unet_eval/metrics.json" "rf=$R/rf_eval/metrics.json" --out "$R/report"
echo "SMOKE TEST OK"
