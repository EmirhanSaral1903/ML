"""Eğitilmiş YOLO modeliyle büyük sahne üzerinde kayan pencere çıkarımı.

Karolar örtüşmeli kesilir, karo kenarına değen kesik tespitler atılır, sonra
global NMS ile birleştirilir. Çıktı: her tespit için enlem, boylam, çap (km),
skor ve piksel kutusu.

Örnek:
    python src/infer_large.py --raster data/raw/themis_region.tif \
        --weights runs/crater/baseline/weights/best.pt \
        --meta data/processed/meta.json --out results/yolo_preds.csv \
        --split-csv data/processed/split.csv --split test
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import load_json
from hough_baseline import split_regions
from scene import detect_scene


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raster", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--meta", help="make_labels.py meta.json; eğitimdeki kontrast germenin aynısı kullanılır")
    p.add_argument("--out", required=True)
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--overlap", type=int, default=160,
                   help="Karo örtüşmesi (px); beklenen en büyük krater çapından büyük olmalı")
    p.add_argument("--conf", type=float, default=0.05,
                   help="Düşük tutulur; eşik seçimi evaluate.py'de PR eğrisinden yapılır")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--device", default=None)
    p.add_argument("--split-csv")
    p.add_argument("--split", default="test")
    return p.parse_args()


def main():
    args = parse_args()
    from ultralytics import YOLO

    model = YOLO(args.weights)
    stretch = None
    if args.meta:
        meta = load_json(args.meta)
        stretch = (meta["stretch_lo"], meta["stretch_hi"])

    def detect(img: np.ndarray):
        rgb = np.repeat(img[:, :, None], 3, axis=2)
        r = model.predict(rgb, imgsz=args.tile, conf=args.conf, iou=args.iou,
                          device=args.device, verbose=False, max_det=1000)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

    regions = split_regions(args.split_csv, args.split) if args.split_csv else None
    df = detect_scene(args.raster, detect, tile=args.tile, overlap=args.overlap,
                      stretch=stretch, iou=args.iou, regions=regions)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df):,} tespit -> {args.out}")


if __name__ == "__main__":
    main()
