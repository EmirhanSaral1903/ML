"""Gerçek veriyi indirir: USGS THEMIS Day IR kontrollü mozaiğinden bir bölge + Robbins krater kataloğu.

Kaynaklar (USGS Astrogeology):
  - Mozaik: STAC koleksiyonu `mo_themis_controlled_mosaics`
    (https://stac.astrogeology.usgs.gov/api/collections/mo_themis_controlled_mosaics).
    Dosyalar Cloud-Optimized GeoTIFF (COG); sadece istenen pencere HTTP range
    istekleriyle okunur, 400+ MB'lık dörtgenin tamamı indirilmez.
  - Katalog: Robbins V1 Crater Database, OGC API - Features
    (https://astrogeology.usgs.gov/pygeoapi/collections/mars/robbinsv1).

Örnek (MC-22 Mare Tyrrhenum içinden 15°x15° bölge):
    python src/download_data.py --quad mc22_mare_tyrrhenum_dir \
        --bbox 100 -28 115 -13 --out data/raw
Çıktı:
    data/raw/themis_region.tif      bölge kesiti (GeoTIFF)
    data/raw/robbins_region.csv     katalog (CRATER_ID, LATITUDE_CIRCLE_IMAGE, LONGITUDE_CIRCLE_IMAGE, DIAM_CIRCLE_IMAGE)
    data/raw/download_info.json     kaynak URL'ler, bbox, kayıt sayıları
"""
from __future__ import annotations

import argparse
import json
import os
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

STAC_ITEM = "https://stac.astrogeology.usgs.gov/api/collections/mo_themis_controlled_mosaics/items/{quad}"
CATALOG_ITEMS = "https://astrogeology.usgs.gov/pygeoapi/collections/mars/robbinsv1/items"
R_MARS = 3_396_190.0


def _ctx():
    cafile = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    return ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()


def get_json(url: str, retries: int = 4):
    for i in range(retries):
        try:
            # Sunucu Python'un varsayılan User-Agent'ını reddediyor (HTTP 403); genel bir ad gönder.
            req = urllib.request.Request(url, headers={"User-Agent": "mars-crater-detection/1.0",
                                                       "Accept": "application/geo+json"})
            with urllib.request.urlopen(req, timeout=120, context=_ctx()) as r:
                return json.load(r)
        except Exception as e:  # ağ hatası: üstel bekleme ile tekrar dene
            if i == retries - 1:
                raise
            wait = 2 ** i * 3
            print(f"  [tekrar {i + 1}] {e}; {wait} s bekleniyor")
            time.sleep(wait)


def mosaic_url(quad: str) -> str:
    item = get_json(STAC_ITEM.format(quad=quad))
    return item["assets"]["image"]["href"]


def download_mosaic(url: str, bbox, out_tif: Path):
    lon0, lat0, lon1, lat1 = bbox
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="3")
    with rasterio.Env(**env), rasterio.open("/vsicurl/" + url) as src:
        # Bu mozaikler equirectangular (lat_ts=0, lon_0=0): x = R·λ, y = R·φ
        if "eqc" not in src.crs.to_proj4():
            raise ValueError(f"Beklenmeyen CRS: {src.crs.to_proj4()}")
        xs = [R_MARS * np.radians(v) for v in (lon0, lon1)]
        ys = [R_MARS * np.radians(v) for v in (lat0, lat1)]
        win = from_bounds(min(xs), min(ys), max(xs), max(ys), src.transform)
        win = win.round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        print(f"Mozaik: {src.width}x{src.height} px; okunacak pencere {int(win.width)}x{int(win.height)} px")
        prof = src.profile.copy()
        prof.update(width=int(win.width), height=int(win.height), transform=src.window_transform(win),
                    driver="GTiff", tiled=True, blockxsize=512, blockysize=512, compress="deflate",
                    predictor=2, BIGTIFF="IF_SAFER")
        out_tif.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_tif, "w", **prof) as dst:
            step = 2048  # parça parça oku/yaz: bellek ve ağ hatalarına dayanıklı
            for r in range(0, int(win.height), step):
                h = min(step, int(win.height) - r)
                sub = rasterio.windows.Window(win.col_off, win.row_off + r, win.width, h)
                dst.write(src.read(1, window=sub), 1, window=rasterio.windows.Window(0, r, win.width, h))
                print(f"  satır {r + h}/{int(win.height)}", end="\r")
    print()


def download_catalog(bbox, out_csv: Path, page: int = 5000):
    rows, offset = [], 0
    bb = ",".join(str(v) for v in bbox)
    while True:
        q = urllib.parse.urlencode(dict(f="json", bbox=bb, limit=page, offset=offset))
        d = get_json(f"{CATALOG_ITEMS}?{q}")
        feats = d.get("features", [])
        for f in feats:
            p = f["properties"]
            rows.append((p["craterid"], p["lat"], p["lon_e"], p["diamkm"]))
        print(f"  katalog: {len(rows):,} kayıt", end="\r")
        if len(feats) < page:
            break
        offset += page
    print()
    df = pd.DataFrame(rows, columns=["CRATER_ID", "LATITUDE_CIRCLE_IMAGE", "LONGITUDE_CIRCLE_IMAGE",
                                     "DIAM_CIRCLE_IMAGE"]).drop_duplicates("CRATER_ID")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quad", default="mc22_mare_tyrrhenum_dir",
                   help="STAC item id (…_dir = gündüz IR). Liste: STAC koleksiyonunun /items uç noktası")
    p.add_argument("--bbox", type=float, nargs=4, required=True,
                   metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"), help="Derece, doğu boylamı (-180..180)")
    p.add_argument("--out", default="data/raw")
    p.add_argument("--catalog-margin", type=float, default=1.0,
                   help="Kenardaki büyük kraterler için katalog bbox'ı bu kadar derece genişletilir")
    p.add_argument("--force", action="store_true", help="Var olan mozaiği yeniden indir")
    a = p.parse_args()
    out = Path(a.out)

    url = mosaic_url(a.quad)
    print(f"Mozaik URL: {url}")
    if (out / "themis_region.tif").exists() and not a.force:
        print("themis_region.tif zaten var; atlanıyor (--force ile yeniden indir)")
    else:
        download_mosaic(url, a.bbox, out / "themis_region.tif")

    m = a.catalog_margin
    cb = [a.bbox[0] - m, max(a.bbox[1] - m, -90), a.bbox[2] + m, min(a.bbox[3] + m, 90)]
    cat = download_catalog(cb, out / "robbins_region.csv")
    print(f"Katalog: {len(cat):,} krater (D >= 1 km: {(cat['DIAM_CIRCLE_IMAGE'] >= 1).sum():,})")

    (out / "download_info.json").write_text(json.dumps(dict(
        quad=a.quad, mosaic_url=url, bbox=a.bbox, catalog_bbox=cb, catalog_url=CATALOG_ITEMS,
        n_craters=len(cat), downloaded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=2))


if __name__ == "__main__":
    main()
