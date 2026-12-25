#!/usr/bin/env bash
# Küçük CPU testi (gerçek veriyle ~7 dk). Veri önceden indirilmiş olmalı: python src/download_data.py --out data/sen1floods11
# İndirme olmadan, sentetik veriyle (CI bunu çalıştırır):  SYNTH=1 bash tests/smoke_test.sh
# U-Net ağırlıksız ve birkaç kareyle eğitilir; sayılar anlamsızdır, yalnızca kodun çalıştığını gösterir.
set -euo pipefail
cd "$(dirname "$0")/../src"
python -m pytest -q ../tests
D=../data/sen1floods11; S=../data/splits; R=../runs/smoke
if [ "${SYNTH:-0}" = 1 ]; then
    D=../data/synthetic; S=../data/synthetic_splits; R=../runs/smoke_synth; rm -rf "$D" "$S" "$R"
    python ../tests/make_synthetic.py --out "$D" --size 256
fi
[ -f "$S/chips.csv" ] || python make_splits.py --data "$D" --out "$S"
TA="--epochs 2 --encoder-weights none --limit 16 --workers 0 --batch 8 --repeat 2"
python train.py --data "$D" --splits "$S" --protocol official --out "$R/official" $TA
python train.py --data "$D" --splits "$S" --protocol official --out "$R/official" ${TA/--epochs 2/--epochs 3} --resume
python evaluate.py --data "$D" --splits "$S" --protocol official --ckpt "$R/official/best.pt" --out "$R/official_eval" --samples 3
python run_loeo.py --data "$D" --splits "$S" --runs "$R/loeo" --reports "$R/loeo_eval" --events Bolivia Somalia \
    --official-run "$R/official" --methods thr_vh unet --train-args "${TA/--limit 16/--limit 8}"
python report.py --log "$R/official/log.csv" --official "$R/official_eval/metrics.json" --loeo "$R/loeo_eval" --out "$R/report"
python analyze_errors.py export --data "$D" --splits "$S" --runs "$R/loeo" --reports "$R/loeo_eval" --events Somalia --out "$R/errors.json"
python analyze_errors.py render --data "$D" --pack "$R/errors.json" --out "$R/errors"
python baseline_trees.py --data "$D" --splits "$S" --out "$R/trees" --events Bolivia Somalia --iters 20
echo "SMOKE TEST OK"
