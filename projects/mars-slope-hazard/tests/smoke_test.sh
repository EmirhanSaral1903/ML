#!/usr/bin/env bash
# Birim testleri + sentetik sahalarla uçtan uca koşu (~1 dk, indirme yok). Sayılar anlamlı değildir.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest -q tests
D=data/synthetic; R=runs/smoke; rm -rf "$D" "$R"
python tests/make_synthetic.py --out "$D/sites"
python src/run_cv.py --data "$D/sites" --out "$R" --methods slope hgb hgb_dem unet --folds 0 1 --n-val 3 --steps 30 --save-preds
python src/report.py --data "$D/sites" --runs "$R" --out "$R/report" --maps 2
python src/analysis.py --data "$D/sites" --out "$R/report"
python src/traverse.py --data "$D/sites" --runs "$R" --out "$R/report" --methods slope hgb --pairs 2 --min-km 0.8 --workers 2
python src/traverse.py --data "$D/sites" --runs "$R" --out "$R/report" --methods slope hgb --pairs 2 --min-km 0.8 --workers 2 --point soft --n-val 3
python src/calibration.py --data "$D/sites" --runs "$R" --out "$R/report" --n-val 3 --folds 0
python src/learning_curve.py --data "$D/sites" --out "$R/report" --sizes 2 4 --repeats 1 --n-val 3 --folds 0
echo "SMOKE TEST OK"
