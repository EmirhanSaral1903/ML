"""İki geçişli çıkarım: 100 m/px tarama + küçültülmüş sahnede büyük kraterler için ikinci tarama.

Tek geçişte karo örtüşmesinden (160 px = 16 km) büyük kraterler kenarda kesilip atılabilir ve 64 km'den
büyükler karoya sığmaz. Sahne `--factor` kat küçültülüp AYNI modelle yeniden taranınca bu sınırlar aynı
oranda büyür. Yeniden eğitim gerekmez.

Birleştirme: küçültülmüş geçişten yalnızca --min-diam-km ve üstü tespitler alınır, sonra iki geçişe birlikte
NMS uygulanır.

Örnek:
    python src/infer_multiscale.py --fine results/mc12/yolo_preds.csv --raster data/mc12/raw/themis_region.tif \
        --weights runs/crater/yolo11n_mc22/weights/best.pt --meta data/mc12/processed/meta.json \
        --out results/multiscale/mc12.csv
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling

from common import load_json, nms
from scene import detect_scene

BOX = ["x1", "y1", "x2", "y2"]


def downscale(raster: str, factor: int, out: str) -> None:
    with rasterio.open(raster) as s:
        h, w = s.height // factor, s.width // factor
        a = s.read(1, out_shape=(h, w), window=rasterio.windows.Window(0, 0, w * factor, h * factor),
                   resampling=Resampling.average)
        prof = dict(driver="GTiff", height=h, width=w, count=1, dtype=a.dtype, crs=s.crs, nodata=s.nodata,
                    transform=s.transform * s.transform.scale(factor))
    with rasterio.open(out, "w", **prof) as d:
        d.write(a, 1)


def merge(fine: pd.DataFrame, coarse: pd.DataFrame, factor: int, min_diam_km: float, iou: float = 0.5) -> pd.DataFrame:
    c = coarse[coarse.diam_km >= min_diam_km].copy()
    c[[*BOX, "cx", "cy"]] *= factor
    d = pd.concat([fine.assign(scale=1), c.assign(scale=factor)], ignore_index=True)
    keep = nms(d[BOX].to_numpy(float), d.score.to_numpy(float), iou)
    return d.iloc[keep].sort_values("score", ascending=False).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fine", required=True, help="infer_large.py çıktısı (100 m/px)")
    p.add_argument("--raster", required=True); p.add_argument("--weights", required=True)
    p.add_argument("--meta", required=True); p.add_argument("--out", required=True)
    p.add_argument("--factor", type=int, default=4)
    p.add_argument("--min-diam-km", type=float, default=10.0,
                   help="Kaba geçişten alınacak en küçük çap; 16 km'lik örtüşme sınırının altında bir pay bırakır")
    p.add_argument("--tile", type=int, default=640); p.add_argument("--overlap", type=int, default=160)
    p.add_argument("--conf", type=float, default=0.05); p.add_argument("--device", default="cpu")
    a = p.parse_args()
    from ultralytics import YOLO
    model, meta = YOLO(a.weights), load_json(a.meta)

    def detect(img: np.ndarray):
        r = model.predict(np.repeat(img[:, :, None], 3, axis=2), imgsz=a.tile, conf=a.conf, device=a.device,
                          verbose=False, max_det=1000)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

    with tempfile.TemporaryDirectory() as t:
        low = f"{t}/low.tif"
        downscale(a.raster, a.factor, low)
        coarse = detect_scene(low, detect, tile=a.tile, overlap=a.overlap, stretch=(meta["stretch_lo"], meta["stretch_hi"]))
    d = merge(pd.read_csv(a.fine), coarse, a.factor, a.min_diam_km)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False)
    print(f"kaba geçiş {len(coarse):,} tespit, birleşik {len(d):,} (kaba geçişten {int((d.scale > 1).sum()):,}) -> {a.out}")


if __name__ == "__main__":
    main()
