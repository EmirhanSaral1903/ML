"""Büyük bir sahnede kayan pencere ile tespit: karolama, kenar filtresi, global NMS, coğrafi dönüşüm.

Hem YOLO (infer_large.py) hem Hough baseline (hough_baseline.py) bu modülü
kullanır; böylece iki yöntem aynı kurallarla, aynı çıktı formatında
karşılaştırılır.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import rasterio

from common import Projector, global_stretch, iter_windows, nms, read_tile_uint8

# detector(img_uint8 HxW) -> (boxes (N,4) x1,y1,x2,y2 karo pikseli, scores (N,))
Detector = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def detect_scene(raster: str, detector: Detector, tile: int = 640, overlap: int = 160,
                 stretch: tuple[float, float] | None = None, iou: float = 0.5,
                 edge_margin: int = 2, max_nodata: float = 0.5,
                 regions: list[tuple[int, int, int, int]] | None = None) -> pd.DataFrame:
    """Sahnenin tamamında ya da `regions` listesindeki dikdörtgenlerde tespit yapar.

    regions: (row0, col0, row1, col1) piksel dikdörtgenleri, ör. test kümesindeki
    karolar. Sadece bunlarla kesişen tarama karoları işlenir ve sadece merkezi
    bunlardan birinin içine düşen tespitler döndürülür.

    Kenar kuralı: karo kenarına `edge_margin` pikselden yakın kutular atılır
    (raster kenarındaki karolar hariç). Kesik kraterler böylece elenir; aynı
    krater örtüşen komşu karoda tam olarak görülür. Bu yüzden `overlap`,
    tespit edilmesi beklenen en büyük kraterin piksel çapından büyük olmalıdır.
    """
    stride = tile - overlap
    if stride <= 0:
        raise ValueError("overlap, tile'dan küçük olmalı")
    all_boxes, all_scores = [], []
    with rasterio.open(raster) as src:
        proj = Projector(src)
        lo, hi = stretch if stretch is not None else global_stretch(src)
        for r0, c0, win in iter_windows(src, tile, stride):
            if regions is not None and not any(
                    r0 < wr1 and r0 + tile > wr0 and c0 < wc1 and c0 + tile > wc0
                    for wr0, wc0, wr1, wc1 in regions):
                continue
            img, nod = read_tile_uint8(src, win, lo, hi)
            if nod > max_nodata:
                continue
            boxes, scores = detector(img)
            if len(boxes) == 0:
                continue
            boxes = np.asarray(boxes, float).reshape(-1, 4)
            scores = np.asarray(scores, float).reshape(-1)
            m = np.ones(len(boxes), bool)
            if c0 > 0:
                m &= boxes[:, 0] > edge_margin
            if r0 > 0:
                m &= boxes[:, 1] > edge_margin
            if c0 + tile < src.width:
                m &= boxes[:, 2] < tile - edge_margin
            if r0 + tile < src.height:
                m &= boxes[:, 3] < tile - edge_margin
            boxes = boxes[m] + np.array([c0, r0, c0, r0], float)
            all_boxes.append(boxes)
            all_scores.append(scores[m])

        if not all_boxes:
            return pd.DataFrame(columns=["lon", "lat", "diam_km", "score", "cx", "cy", "x1", "y1", "x2", "y2"])
        boxes = np.concatenate(all_boxes)
        scores = np.concatenate(all_scores)
        keep = nms(boxes, scores, iou)
        boxes, scores = boxes[keep], scores[keep]
        lon, lat, diam = proj.boxes_to_craters(*boxes.T)

    df = pd.DataFrame({"lon": lon, "lat": lat, "diam_km": diam, "score": scores,
                       "cx": (boxes[:, 0] + boxes[:, 2]) / 2, "cy": (boxes[:, 1] + boxes[:, 3]) / 2,
                       "x1": boxes[:, 0], "y1": boxes[:, 1], "x2": boxes[:, 2], "y2": boxes[:, 3]})
    if regions is not None:
        inside = np.zeros(len(df), bool)
        for wr0, wc0, wr1, wc1 in regions:
            inside |= (df["cx"].between(wc0, wc1) & df["cy"].between(wr0, wr1)).to_numpy()
        df = df[inside]
    return df.sort_values("score", ascending=False).reset_index(drop=True)
