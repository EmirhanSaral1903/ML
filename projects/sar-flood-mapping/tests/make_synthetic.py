"""CI için küçük sentetik Sen1Floods11 kopyası: aynı dosya adları, bantlar ve kodlar.

Veri gerçekçi değildir; yalnızca kodun indirme yapmadan uçtan uca çalıştığını sınar.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter

EVENTS = ["Bolivia", "Ghana", "India", "Mekong", "Nigeria", "Pakistan", "Paraguay", "Somalia", "Spain", "Sri-Lanka", "USA"]


def write(path, a, dtype, nodata=None):
    a = a if a.ndim == 3 else a[None]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[1], width=a.shape[2], count=a.shape[0],
                       dtype=dtype, nodata=nodata, crs="EPSG:4326",
                       transform=rasterio.transform.from_origin(10, 10, 1e-4, 1e-4)) as d:
        d.write(a.astype(dtype))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--size", type=int, default=512)
    a = p.parse_args(); root = Path(a.out); rng = np.random.default_rng(0); n = a.size
    warnings.filterwarnings("ignore")
    lists = {k: [] for k in ("train", "valid", "test", "bolivia")}
    k = 1000
    for ev in EVENTS:
        for sp in (["bolivia"] * 2 if ev == "Bolivia" else ["train", "train", "valid", "test"]):
            k += 1; cid = f"{ev}_{k}"
            f = gaussian_filter(rng.normal(size=(n, n)), 25); w = f > np.quantile(f, 0.8)
            db = np.stack([np.where(w, -20, -9.0), np.where(w, -27, -16.0)]) + rng.normal(0, 2.0, (2, n, n))
            db[:, :8, :8] = np.nan                                  # veri dışı köşe
            y = w.astype(int); y[-10:] = -1
            write(root / "S1Hand" / f"{cid}_S1Hand.tif", db, "float32")
            write(root / "LabelHand" / f"{cid}_LabelHand.tif", y, "int16", -1)
            write(root / "S1OtsuLabelHand" / f"{cid}_S1OtsuLabelHand.tif", np.nan_to_num(db[1]) < -21.5, "int16")
            write(root / "JRCWaterHand" / f"{cid}_JRCWaterHand.tif", f > np.quantile(f, 0.95), "int16")
            lists[sp].append(f"{cid}_S1Hand.tif,{cid}_LabelHand.tif")
    d = root / "flood_handlabeled"; d.mkdir(exist_ok=True)
    for s, v in lists.items():
        (d / f"flood_{s}_data.csv").write_text("\n".join(v) + "\n")
    print(f"{sum(map(len, lists.values()))} sentetik kare -> {root}")


if __name__ == "__main__":
    main()
