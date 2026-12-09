"""Krater kataloğunu georeferanslı rastere izdüşürüp YOLO formatında karo + etiket üretir.

Örnek:
    python src/make_labels.py \
        --raster data/raw/themis_region.tif \
        --catalog data/raw/RobbinsCraters_20121016.tsv \
        --out data/processed --tile 640 --stride 512 --min-px 15

Çıktılar (--out altında):
    tiles/images/<ad>.png   8-bit karo görüntüleri
    tiles/labels/<ad>.txt   YOLO etiketleri: "0 cx cy w h" (0-1 normalize)
    tiles.csv               karo indeksi (konum, merkez enlem/boylam, krater sayısı)
    craters_gt.csv          raster içindeki tüm kraterler (piksel kutularıyla); değerlendirme için
    meta.json               germe değerleri, çözünürlük, parametreler
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image

from common import (DEFAULT_DIAM_COL, DEFAULT_LAT_COL, DEFAULT_LON_COL, Projector,
                    global_stretch, iter_windows, load_catalog, read_tile_uint8, save_json)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raster", required=True, help="Georeferanslı tek bantlı raster (GeoTIFF vb.)")
    p.add_argument("--catalog", required=True, help="Krater kataloğu (CSV/TSV)")
    p.add_argument("--out", required=True, help="Çıktı klasörü")
    p.add_argument("--tile", type=int, default=640, help="Karo kenarı (px)")
    p.add_argument("--stride", type=int, default=512, help="Karo adımı (px); tile-stride = örtüşme")
    p.add_argument("--min-px", type=float, default=15.0,
                   help="Kuzey-güney çapı bu kadar pikselden küçük kraterler etiketlenmez")
    p.add_argument("--min-visible", type=float, default=0.5,
                   help="Karo kenarında kesilen kraterin en az bu oranı görünürse etiketlenir")
    p.add_argument("--max-nodata", type=float, default=0.05,
                   help="Nodata oranı bunu aşan karolar atlanır")
    p.add_argument("--lat-col", default=DEFAULT_LAT_COL)
    p.add_argument("--lon-col", default=DEFAULT_LON_COL)
    p.add_argument("--diam-col", default=DEFAULT_DIAM_COL)
    p.add_argument("--stretch", type=float, nargs=2, default=(1.0, 99.0),
                   metavar=("P_LO", "P_HI"), help="Sahne geneli kontrast germe persentilleri")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    img_dir, lbl_dir = out / "tiles" / "images", out / "tiles" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    cat = load_catalog(args.catalog, args.lat_col, args.lon_col, args.diam_col)
    print(f"Katalog: {len(cat):,} krater")

    with rasterio.open(args.raster) as src:
        proj = Projector(src)
        res_x, res_y = abs(src.res[0]), abs(src.res[1])
        print(f"Raster: {src.width}x{src.height} px, çözünürlük {res_x:.2f} x {res_y:.2f} (CRS birimi)")
        print(f"CRS: {src.crs.to_proj4()}")
        print(f"Gezegen yarıçapı (CRS'ten): {proj.radius_m:,.0f} m")

        cx, cy, x1, y1, x2, y2 = proj.crater_boxes(cat["lon"], cat["lat"], cat["diam_km"])
        h_px = y2 - y1
        inside = (x2 > 0) & (x1 < src.width) & (y2 > 0) & (y1 < src.height) & np.isfinite(cx)
        gt = cat[inside].copy()
        gt["cx"], gt["cy"] = cx[inside], cy[inside]
        gt["x1"], gt["y1"], gt["x2"], gt["y2"] = x1[inside], y1[inside], x2[inside], y2[inside]
        gt["h_px"] = h_px[inside]
        gt.to_csv(out / "craters_gt.csv", index=False)
        print(f"Raster sınırları içinde: {len(gt):,} krater; "
              f">= {args.min_px:g} px: {(gt['h_px'] >= args.min_px).sum():,}")
        if len(gt) == 0:
            print("[uyarı] Raster içinde hiç krater yok. Boylam konvansiyonunu ve CRS'i kontrol et.")

        lab = gt[gt["h_px"] >= args.min_px]
        bx1, by1, bx2, by2 = (lab[c].to_numpy() for c in ("x1", "y1", "x2", "y2"))
        full_area = (bx2 - bx1) * (by2 - by1)

        lo, hi = global_stretch(src, *args.stretch)
        print(f"Kontrast germe: [{lo:.4g}, {hi:.4g}]")

        rows, n_skipped = [], 0
        T = args.tile
        for r0, c0, win in iter_windows(src, T, args.stride):
            img, nod = read_tile_uint8(src, win, lo, hi)
            if nod > args.max_nodata:
                n_skipped += 1
                continue
            # Karo ile kesişim ve görünen oran
            ix1, iy1 = np.maximum(bx1, c0), np.maximum(by1, r0)
            ix2, iy2 = np.minimum(bx2, c0 + T), np.minimum(by2, r0 + T)
            vis = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            sel = vis >= args.min_visible * full_area
            lines = []
            for a, b, c, d in zip(ix1[sel] - c0, iy1[sel] - r0, ix2[sel] - c0, iy2[sel] - r0):
                lines.append(f"0 {(a + c) / 2 / T:.6f} {(b + d) / 2 / T:.6f} "
                             f"{(c - a) / T:.6f} {(d - b) / T:.6f}")
            name = f"r{r0:06d}_c{c0:06d}"
            Image.fromarray(img).save(img_dir / f"{name}.png")
            (lbl_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            clon, clat = proj.pixel_to_lonlat(c0 + T / 2, r0 + T / 2)
            rows.append(dict(name=name, row0=r0, col0=c0, size=T, lon=float(clon),
                             lat=float(clat), n_craters=len(lines), nodata=nod))

    tiles = pd.DataFrame(rows)
    tiles.to_csv(out / "tiles.csv", index=False)
    save_json(dict(raster=str(Path(args.raster).resolve()), catalog=str(Path(args.catalog).resolve()),
                   tile=T, stride=args.stride, min_px=args.min_px, min_visible=args.min_visible,
                   stretch_lo=lo, stretch_hi=hi, res_x=res_x, res_y=res_y,
                   radius_m=proj.radius_m, width=proj.width, height=proj.height),
              out / "meta.json")
    print(f"Yazılan karo: {len(tiles):,} (nodata nedeniyle atlanan: {n_skipped:,}); "
          f"toplam etiket: {int(tiles['n_craters'].sum()) if len(tiles) else 0:,}; "
          f"boş karo: {int((tiles['n_craters'] == 0).sum()) if len(tiles) else 0:,}")


if __name__ == "__main__":
    main()
