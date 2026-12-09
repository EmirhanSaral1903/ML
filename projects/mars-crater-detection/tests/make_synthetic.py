"""Sentetik test verisi: Mars equirectangular CRS'inde yapay kraterli bir GeoTIFF ve
Robbins formatında bir katalog üretir.

Amaç modelin performansını ölçmek değil, boru hattının (izdüşüm -> etiket ->
bölme -> tespit -> eşleştirme) uçtan uca doğru çalıştığını gerçek veri
indirmeden doğrulamak. Kraterler raster üzerine 1/cos(enlem) yatay uzamayla
çizilir; make_labels.py bu uzamayı doğru hesaplamazsa test başarısız olur.

    python tests/make_synthetic.py --out data/synthetic
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

R = 3_396_190.0
CRS = "+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +R=3396190 +units=m +no_defs"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=3072, help="Raster kenarı (px)")
    p.add_argument("--res", type=float, default=100.0, help="m/px")
    p.add_argument("--lat0", type=float, default=35.0, help="Sahnenin üst kenarı enlemi")
    p.add_argument("--lon0", type=float, default=140.0, help="Sahnenin sol kenarı boylamı")
    p.add_argument("--n", type=int, default=450)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S, res = a.size, a.res
    x0, y0 = R * np.radians(a.lon0), R * np.radians(a.lat0)
    transform = from_origin(x0, y0, res, res)

    # Arka plan: yumuşak gürültü
    noise = rng.normal(0, 1, (S // 16 + 1, S // 16 + 1))
    from scipy.ndimage import zoom, gaussian_filter
    bg = zoom(noise, 16, order=3)[:S, :S] * 6 + rng.normal(0, 2, (S, S))
    img = 120 + gaussian_filter(bg, 1.0)

    # Kraterler: çap dağılımı kuvvet yasası (küçükler çok, büyükler az)
    u = rng.uniform(size=a.n)
    dmin, dmax = 1.0, 12.0
    alpha = 2.0
    D = (dmin ** (1 - alpha) - u * (dmin ** (1 - alpha) - dmax ** (1 - alpha))) ** (1 / (1 - alpha))
    col = rng.uniform(0, S, a.n)
    row = rng.uniform(0, S, a.n)
    lon = np.degrees((x0 + col * res) / R)
    lat = np.degrees((y0 - row * res) / R)

    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    for c, r, d, la in zip(col, row, D, lat):
        ry = d * 500 / res                      # kuzey-güney yarıçapı (px)
        rx = ry / np.cos(np.radians(la))        # doğu-batı yarıçapı (px), izdüşüm uzaması
        x1, x2 = int(max(c - 1.4 * rx, 0)), int(min(c + 1.4 * rx + 1, S))
        y1, y2 = int(max(r - 1.4 * ry, 0)), int(min(r + 1.4 * ry + 1, S))
        if x2 <= x1 or y2 <= y1:
            continue
        dx = (xx[y1:y2, x1:x2] - c) / rx
        dy = (yy[y1:y2, x1:x2] - r) / ry
        rr = np.sqrt(dx ** 2 + dy ** 2)
        # Güneş batıdan: iç batı duvarı gölgede, iç doğu duvarı aydınlık; kenarda parlak halka
        bowl = np.where(rr < 1, -dx * 35 * np.sqrt(np.clip(1 - rr ** 2, 0, 1)) - 10, 0)
        rim = 25 * np.exp(-((rr - 1.0) / 0.08) ** 2)
        img[y1:y2, x1:x2] += bowl + rim

    img = np.clip(img, 0, 255).astype(np.float32)
    with rasterio.open(out / "synthetic_mars.tif", "w", driver="GTiff", width=S, height=S, count=1,
                       dtype="float32", crs=CRS, transform=transform, nodata=-9999) as dst:
        dst.write(img, 1)

    # Katalogda boylamı 0..360 konvansiyonunda yaz (normalizasyonu da test etmek için)
    pd.DataFrame({"CRATER_ID": [f"SYN-{i:05d}" for i in range(a.n)],
                  "LATITUDE_CIRCLE_IMAGE": lat, "LONGITUDE_CIRCLE_IMAGE": lon % 360,
                  "DIAM_CIRCLE_IMAGE": D,
                  # Doğrulama için gerçek piksel konumu ve boyutu (yükleyici bu kolonları yok sayar)
                  "TRUE_COL": col, "TRUE_ROW": row, "TRUE_W_PX": 2 * D * 500 / res / np.cos(np.radians(lat)),
                  "TRUE_H_PX": 2 * D * 500 / res}).to_csv(out / "synthetic_catalog.tsv", sep="\t", index=False)
    print(f"Raster: {out / 'synthetic_mars.tif'}  |  katalog: {out / 'synthetic_catalog.tsv'} ({a.n} krater)")
    print(f"Enlem aralığı: {lat.min():.2f}..{lat.max():.2f}°  (cos uzaması {1/np.cos(np.radians(lat.max())):.2f}x'e kadar)")


if __name__ == "__main__":
    main()
