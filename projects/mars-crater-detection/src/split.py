"""Karoları uzamsal bloklara göre train/val/test olarak ayırır ve YOLO veri setini kurar.

Neden rastgele bölme yok: örtüşen ya da komşu karolar neredeyse aynı pikselleri
içerir; rastgele bölmede test metriği şişer (veri sızıntısı). Burada raster
`--block-px` boyutlu karelere bölünür, her blok tek bir kümeye atanır ve iki
bloğa taşan karolar atılır (tampon). Böylece farklı kümelerdeki karolar tek bir
piksel bile paylaşmaz.

Örnek:
    python src/split.py --data data/processed --block-px 5120 --ratios 0.7 0.15 0.15
    # Belirli bir coğrafi bölgeyi test için ayırmak:
    python src/split.py --data data/processed --test-region 150 170 0 15

Çıktılar (--data altında):
    yolo/{train,val,test}/{images,labels}/  (orijinal dosyalara sembolik bağlantı)
    yolo/data.yaml                          Ultralytics veri tanımı
    split.csv                               karo -> küme eşlemesi
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SPLITS = ("train", "val", "test")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="make_labels.py çıktı klasörü")
    p.add_argument("--block-px", type=int, default=5120, help="Blok kenarı (px); karo boyutunun katı olması önerilir")
    p.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15), metavar=("TR", "VA", "TE"))
    p.add_argument("--test-region", type=float, nargs=4, default=None,
                   metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
                   help="Merkezi bu kutuya düşen bloklar zorla teste atanır; kalan bloklar train/val'e bölünür")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--copy", action="store_true", help="Sembolik bağlantı yerine dosyaları kopyala (Windows için)")
    return p.parse_args()


def link(src: Path, dst: Path, copy: bool):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(os.path.relpath(src, dst.parent), dst)


def main():
    args = parse_args()
    data = Path(args.data)
    tiles = pd.read_csv(data / "tiles.csv")
    B = args.block_px

    br0, bc0 = tiles["row0"] // B, tiles["col0"] // B
    br1, bc1 = (tiles["row0"] + tiles["size"] - 1) // B, (tiles["col0"] + tiles["size"] - 1) // B
    tiles["block"] = br0.astype(str) + "_" + bc0.astype(str)
    buffer = (br0 != br1) | (bc0 != bc1)
    tiles["split"] = np.where(buffer, "buffer", "")
    inner = tiles[~buffer]

    blocks = inner.groupby("block").agg(n=("name", "size"), lon=("lon", "mean"), lat=("lat", "mean"),
                                        craters=("n_craters", "sum")).reset_index()
    rng = np.random.default_rng(args.seed)
    blocks = blocks.iloc[rng.permutation(len(blocks))].reset_index(drop=True)
    assign: dict[str, str] = {}

    if args.test_region:
        lon0, lon1, lat0, lat1 = args.test_region
        in_test = blocks["lon"].between(lon0, lon1) & blocks["lat"].between(lat0, lat1)
        for b in blocks.loc[in_test, "block"]:
            assign[b] = "test"
        rest = blocks[~in_test]
        tr, va = args.ratios[0], args.ratios[1]
        targets = {"train": tr / (tr + va), "val": va / (tr + va)}
    else:
        rest = blocks
        targets = dict(zip(SPLITS, np.array(args.ratios) / sum(args.ratios)))

    # Açgözlü atama: her bloğu hedef oranın en gerisinde kalan kümeye ver.
    total = rest["n"].sum()
    counts = {k: 0 for k in targets}
    for _, b in rest.sort_values("n", ascending=False).iterrows():
        k = min(targets, key=lambda s: counts[s] / max(total, 1) - targets[s])
        assign[b["block"]] = k
        counts[k] += b["n"]

    tiles.loc[~buffer, "split"] = tiles.loc[~buffer, "block"].map(assign)
    tiles[["name", "block", "split", "row0", "col0", "size", "lon", "lat", "n_craters"]].to_csv(
        data / "split.csv", index=False)

    yolo = data / "yolo"
    for s in SPLITS:
        for sub in ("images", "labels"):
            d = yolo / s / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
    for _, t in tiles[tiles["split"].isin(SPLITS)].iterrows():
        link((data / "tiles" / "images" / f"{t['name']}.png").resolve(),
             yolo / t["split"] / "images" / f"{t['name']}.png", args.copy)
        link((data / "tiles" / "labels" / f"{t['name']}.txt").resolve(),
             yolo / t["split"] / "labels" / f"{t['name']}.txt", args.copy)

    cfg = {"path": str(yolo.resolve()), "train": "train/images", "val": "val/images",
           "test": "test/images", "names": {0: "crater"}}
    (yolo / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

    summary = tiles.groupby("split").agg(tiles=("name", "size"), craters=("n_craters", "sum"))
    print(summary.to_string())
    print(f"\nBlok sayısı: {len(blocks)}  |  tampon olarak atılan karo: {int(buffer.sum())}")
    if (summary.reindex(list(SPLITS))["tiles"].fillna(0) == 0).any():
        print("[uyarı] Boş küme var: --block-px değerini küçült ya da daha büyük bir bölge kullan.")
    print(f"YOLO veri tanımı: {yolo / 'data.yaml'}")


if __name__ == "__main__":
    main()
