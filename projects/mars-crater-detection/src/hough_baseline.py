"""Klasik baseline: OpenCV Hough daire dönüşümü ile krater tespiti.

Amaç iyi sonuç almak değil, derin öğrenme modelinin ne kadar kazandırdığını
sayısal olarak göstermek. Çıktı, infer_large.py ile aynı CSV formatındadır;
evaluate.py ikisini aynı kurallarla değerlendirir.

Equirectangular izdüşümde kraterler yatayda 1/cos(enlem) kadar uzar. Hough
daire aradığı için görüntü önce yatayda cos(enlem) ile sıkıştırılır
(--no-aspect-correct ile kapatılabilir). Enlem olarak sahne merkezi kullanılır;
geniş enlem aralığı kaplayan sahnelerde bu yaklaşım bozulur.

Skor: Hough tepe değeri döndürmediği için her daire, çevresi boyunca Canny
kenarlarıyla örtüşen noktaların oranıyla puanlanır (0-1). Bu sayede eşik
taraması ve PR eğrisi çıkarılabilir.

Örnek:
    python src/hough_baseline.py --raster data/raw/themis_region.tif \
        --meta data/processed/meta.json --out results/hough_preds.csv \
        --split-csv data/processed/split.csv --split test
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import rasterio

from common import Projector, load_json
from scene import detect_scene


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raster", required=True)
    p.add_argument("--meta", help="make_labels.py meta.json (germe ve karo ayarları için)")
    p.add_argument("--out", required=True, help="Çıktı CSV")
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--overlap", type=int, default=160)
    p.add_argument("--min-r", type=int, default=7, help="En küçük yarıçap (px)")
    p.add_argument("--max-r", type=int, default=70, help="En büyük yarıçap (px)")
    p.add_argument("--param1", type=float, default=80, help="Canny üst eşiği")
    p.add_argument("--param2", type=float, default=22, help="Akümülatör eşiği (küçük = daha çok aday)")
    p.add_argument("--blur", type=int, default=5, help="Medyan bulanıklaştırma çekirdeği (tek sayı)")
    p.add_argument("--no-aspect-correct", action="store_true")
    p.add_argument("--split-csv", help="Sadece belirli kümedeki karoların kapsadığı alanda çalış")
    p.add_argument("--split", default="test")
    return p.parse_args()


def make_detector(args, aspect: float):
    def edge_support(edges, x, y, r, n=48):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        px = np.clip(np.round(x + r * np.cos(t)).astype(int), 0, edges.shape[1] - 1)
        py = np.clip(np.round(y + r * np.sin(t)).astype(int), 0, edges.shape[0] - 1)
        return float(edges[py, px].mean() / 255.0)

    def detect(img: np.ndarray):
        h, w = img.shape
        work = img
        if aspect < 0.999:
            work = cv2.resize(img, (max(1, int(round(w * aspect))), h), interpolation=cv2.INTER_AREA)
        work = cv2.medianBlur(work, args.blur)
        circles = cv2.HoughCircles(work, cv2.HOUGH_GRADIENT, dp=1, minDist=args.min_r * 2,
                                   param1=args.param1, param2=args.param2,
                                   minRadius=args.min_r, maxRadius=args.max_r)
        if circles is None:
            return np.zeros((0, 4)), np.zeros(0)
        circles = circles[0]
        edges = cv2.dilate(cv2.Canny(work, args.param1 / 2, args.param1), np.ones((3, 3), np.uint8))
        scores = np.array([edge_support(edges, x, y, r) for x, y, r in circles])
        x, y, r = circles.T
        boxes = np.stack([(x - r) / aspect, y - r, (x + r) / aspect, y + r], axis=1)
        return boxes, scores

    return detect


def split_regions(split_csv: str, split: str):
    """split.csv'deki belirli bir kümenin karolarını (row0, col0, row1, col1) listesi olarak döndürür."""
    import pandas as pd
    s = pd.read_csv(split_csv)
    s = s[s["split"] == split]
    if s.empty:
        raise ValueError(f"'{split}' kümesinde karo yok")
    return [(int(r), int(c), int(r + n), int(c + n)) for r, c, n in zip(s["row0"], s["col0"], s["size"])]


def main():
    args = parse_args()
    stretch = None
    if args.meta:
        meta = load_json(args.meta)
        stretch = (meta["stretch_lo"], meta["stretch_hi"])
    with rasterio.open(args.raster) as src:
        proj = Projector(src)
        _, lat_c = proj.pixel_to_lonlat(src.width / 2, src.height / 2)
    aspect = 1.0 if args.no_aspect_correct else float(np.cos(np.radians(lat_c)))
    print(f"Sahne merkezi enlemi {float(lat_c):.2f}°, yatay sıkıştırma oranı {aspect:.3f}")

    regions = split_regions(args.split_csv, args.split) if args.split_csv else None
    df = detect_scene(args.raster, make_detector(args, aspect), tile=args.tile, overlap=args.overlap,
                      stretch=stretch, iou=0.3, regions=regions)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df):,} tespit -> {args.out}")


if __name__ == "__main__":
    main()
