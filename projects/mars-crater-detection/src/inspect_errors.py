"""Hata analizi: yanlış pozitif (FP) ve kaçırılan (FN) kraterlerden örnek kırpıntılar çizer.

evaluate.py çıktısını kullanır:
  matches.csv     tespitler (tp, selected kolonlarıyla); FP = selected & ~tp
  gt_matches.csv  değerlendirme alanındaki katalog kraterleri; FN = ~detected

Her örnek, kraterin çevresinden (3·D, en az 96 px) bir kırpıntı olarak çizilir.
Kırmızı kutu = tespit (FP), mavi kutu = katalog krateri (FN). Ayrıca seçilen
örnekler fp_samples.csv / fn_samples.csv olarak yazılır, elle sınıflandırma
için bir "category" kolonu boş bırakılır.

Örnek:
    python src/inspect_errors.py --eval results/yolo_eval --raster data/raw/themis_region.tif \
        --meta data/processed/meta.json --n 24 --out results/yolo_eval
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from rasterio.windows import Window  # noqa: E402

from common import load_json, read_tile_uint8  # noqa: E402


def crops(df, src, lo, hi, color, title, out_png, n_cols=6):
    n = len(df)
    if n == 0:
        print(f"{title}: örnek yok")
        return
    rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(rows, n_cols, figsize=(2.6 * n_cols, 2.8 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), df.iterrows()):
        w, h = r["x2"] - r["x1"], r["y2"] - r["y1"]
        side = int(max(96, 3 * max(w, h)))
        c0 = int(np.clip(r["cx"] - side / 2, 0, src.width - side))
        r0 = int(np.clip(r["cy"] - side / 2, 0, src.height - side))
        img, _ = read_tile_uint8(src, Window(c0, r0, side, side), lo, hi)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.add_patch(Rectangle((r["x1"] - c0, r["y1"] - r0), w, h, fill=False, ec=color, lw=1.2))
        sc = f" s={r['score']:.2f}" if "score" in r and pd.notna(r.get("score")) else ""
        ax.set_title(f"#{int(r['idx'])} D={r['diam_km']:.1f} km{sc}", fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"Kaydedildi: {out_png}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", required=True, help="evaluate.py çıktı klasörü")
    p.add_argument("--raster", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--n", type=int, default=24, help="Her türden örnek sayısı")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    ev, out = Path(a.eval), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = load_json(a.meta)
    pred = pd.read_csv(ev / "matches.csv").reset_index().rename(columns={"index": "idx"})
    gt = pd.read_csv(ev / "gt_matches.csv").reset_index().rename(columns={"index": "idx"})
    fp = pred[pred["selected"] & ~pred["tp"]]
    fn = gt[~gt["detected"]]
    print(f"FP: {len(fp):,}  FN: {len(fn):,}")
    rng = np.random.default_rng(a.seed)
    fp_s = fp.iloc[rng.permutation(len(fp))[:a.n]].sort_values("diam_km")
    fn_s = fn.iloc[rng.permutation(len(fn))[:a.n]].sort_values("diam_km")
    fp_s.assign(category="").to_csv(out / "fp_samples.csv", index=False)
    fn_s.assign(category="").to_csv(out / "fn_samples.csv", index=False)

    with rasterio.open(a.raster) as src:
        lo, hi = meta["stretch_lo"], meta["stretch_hi"]
        crops(fp_s, src, lo, hi, "#ff3b30", f"Yanlış pozitifler (rastgele {len(fp_s)}/{len(fp)})", out / "fp_samples.png")
        crops(fn_s, src, lo, hi, "#0a84ff", f"Kaçırılan kraterler (rastgele {len(fn_s)}/{len(fn)})", out / "fn_samples.png")

    # FN çap dağılımı özeti
    if len(gt):
        bins = [1.5, 2, 3, 5, 10, 1e9]
        cut = pd.cut(gt["diam_km"], bins, right=False)
        summ = gt.groupby(cut, observed=False)["detected"].agg(["size", "sum"])
        summ["missed"] = summ["size"] - summ["sum"]
        print(summ.rename(columns={"size": "n_gt", "sum": "detected"}).to_string())


if __name__ == "__main__":
    main()
