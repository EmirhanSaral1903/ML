#!/usr/bin/env bash
# İki eğitim düzenini (yalnızca MC-22 / MC-22 + MC-20) verilen tohumlarla eğitir ve aynı protokolle değerlendirir.
# Karolar sabittir; yalnızca eğitim tohumu değişir. Yarıda kesilirse yeniden çalıştırın: biten adımlar atlanır,
# yarım kalan eğitim son epoch'tan sürer.
#   bash run_seeds.sh 42 0 1
set -euo pipefail
cd "$(dirname "$0")"
D22=data; D20=data/mc20; D12=data/mc12
infer() { # bölge klasörü, ağırlık, çıktı csv, [küme]
  local s=(); [ -n "${4:-}" ] && s=(--split-csv "$1/processed/split.csv" --split "$4")
  python src/infer_large.py --raster "$1/raw/themis_region.tif" --weights "$2" --meta "$1/processed/meta.json" --out "$3" --device cpu "${s[@]}" | tail -1
}
evaluate() { # bölge klasörü, tahmin csv, çıktı klasörü, küme ("" = hepsi), [eşik]
  local s=(); [ -n "$4" ] && s=(--split-csv "$1/processed/split.csv" --split "$4"); [ -n "${5:-}" ] && s+=(--score-thr "$5")
  python src/evaluate.py --pred "$2" --gt "$1/processed/craters_gt.csv" --raster "$1/raw/themis_region.tif" --min-diam-km 1.5 --label YOLO --out "$3" "${s[@]}" > /dev/null
}
for seed in "$@"; do for setup in mc22 mixed; do
  name=yolo11n_$setup; [ "$seed" = 42 ] || name=${name}_seed$seed
  [ $setup = mc22 ] && data=data/processed/yolo/data.yaml || data=data/mixed/data.yaml
  O=results/seeds/${setup}_$seed; mkdir -p "$O"; W=runs/crater/$name/weights/best.pt
  if [ "$seed" != 42 ] && [ ! -f "$O/trained" ]; then
    python src/train.py --data $data --model yolo11n.pt --epochs 80 --patience 20 --batch 8 --workers 2 --device cpu --seed "$seed" --name "$name" --resume > "$O/train.log" 2>&1
    touch "$O/trained"
  fi
  [ -f "$O/done" ] && continue
  infer $D22 $W "$O/val22.csv" val; evaluate $D22 "$O/val22.csv" "$O/val22" val; vals=("$O/val22")
  if [ $setup = mixed ]; then infer $D20 $W "$O/val20.csv" val; evaluate $D20 "$O/val20.csv" "$O/val20" val; vals+=("$O/val20"); fi
  T=$(python src/pooled_threshold.py "${vals[@]}")          # eşik yalnızca o modelin eğitim bölgelerinde seçilir
  infer $D22 $W "$O/p22.csv" test; evaluate $D22 "$O/p22.csv" "$O/test22" test "$T"
  infer $D20 $W "$O/p20.csv" test; evaluate $D20 "$O/p20.csv" "$O/test20" test "$T"
  infer $D12 $W "$O/p12.csv"; evaluate $D12 "$O/p12.csv" "$O/mc12" "" "$T"; evaluate $D12 "$O/p12.csv" "$O/mc12_best" ""
  touch "$O/done"; echo "$setup tohum $seed bitti, esik $T"
done; done
