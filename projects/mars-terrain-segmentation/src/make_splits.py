"""Eğitim/doğrulama/test listelerini oluşturur.

- test: JPL uzman etiketleri (labels/test/masked-gold-minK-100agree), K = 1, 2, 3.
  Veri setinde test görüntüleri eğitimdekilerden farklı sol'lerden (Mars günlerinden) geliyor.
- train / val: kitle kaynaklı etiketler (labels/train). Doğrulama kümesi **sol'e göre
  gruplanarak** ayrılır: aynı gün çekilmiş ardışık Navcam görüntüleri neredeyse aynı
  sahneyi gösterir; rastgele bölme doğrulama skorunu şişirir (veri sızıntısı).

Ayrıca eğitim kümesinden piksel ortalama/std ve sınıf frekansları hesaplanır
(normalizasyon ve sınıf ağırlıkları için).

Örnek:
    python src/make_splits.py --data data/ai4mars --out data/splits --val-frac 0.1
Çıktılar: train.csv, val.csv, test_min{1,2,3}.csv, stats.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (CLASSES, IGNORE, NUM_CLASSES, image_path, load_gray, load_label,
                    ncam_root, save_json, sol_group, stem)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="download_ai4mars.py çıktı klasörü")
    p.add_argument("--out", required=True)
    p.add_argument("--val-frac", type=float, default=0.1, help="Doğrulamaya ayrılacak sol oranı")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stats-n", type=int, default=500, help="İstatistik için örneklenen eğitim görüntüsü")
    a = p.parse_args()
    root = ncam_root(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for lp in sorted((root / "labels" / "train").glob("*.png")):
        s = stem(lp)
        ip = image_path(root, s)
        if ip.exists():
            rows.append(dict(stem=s, image=str(ip), label=str(lp), sol=sol_group(s)))
    tr = pd.DataFrame(rows)
    if tr.empty:
        raise SystemExit(f"Eğitim etiketi bulunamadı: {root / 'labels' / 'train'}")

    sols = np.array(sorted(tr["sol"].unique()))
    rng = np.random.default_rng(a.seed)
    n_val = max(1, int(round(len(sols) * a.val_frac)))
    val_sols = set(rng.choice(sols, n_val, replace=False).tolist())
    tr["split"] = np.where(tr["sol"].isin(val_sols), "val", "train")
    tr[tr.split == "train"].drop(columns="split").to_csv(out / "train.csv", index=False)
    tr[tr.split == "val"].drop(columns="split").to_csv(out / "val.csv", index=False)

    test_sols = set()
    for k in (1, 2, 3):
        d = root / "labels" / "test" / f"masked-gold-min{k}-100agree"
        trows = []
        for lp in sorted(d.glob("*.png")):
            s = stem(lp)
            ip = image_path(root, s)
            if ip.exists():
                trows.append(dict(stem=s, image=str(ip), label=str(lp), sol=sol_group(s)))
                test_sols.add(sol_group(s))
        pd.DataFrame(trows).to_csv(out / f"test_min{k}.csv", index=False)
        print(f"test min{k}: {len(trows)} görüntü")

    overlap = len(set(tr["sol"]) & test_sols)
    print(f"train: {int((tr.split == 'train').sum())} görüntü / {len(sols) - n_val} sol  |  "
          f"val: {int((tr.split == 'val').sum())} görüntü / {n_val} sol  |  test sol'leri ile ortak sol: {overlap}")

    # Normalizasyon ve sınıf frekansları (sadece train)
    sub = tr[tr.split == "train"].sample(min(a.stats_n, int((tr.split == "train").sum())), random_state=a.seed)
    s1 = s2 = n = 0.0
    counts = np.zeros(NUM_CLASSES, np.int64)
    unl = tot = 0
    for _, r in sub.iterrows():
        x = load_gray(Path(r.image)).astype(np.float64) / 255.0
        s1 += x.sum(); s2 += (x ** 2).sum(); n += x.size
        y = load_label(Path(r.label))
        counts += np.bincount(y[y != IGNORE].ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
        unl += int((y == IGNORE).sum()); tot += y.size
    mean = s1 / n
    std = float(np.sqrt(s2 / n - mean ** 2))
    freq = counts / counts.sum()
    # Ağırlık: ters frekansın karekökü, ortalaması 1 olacak şekilde (aşırı ağırlıklandırmayı yumuşatır)
    w = 1.0 / np.sqrt(np.maximum(freq, 1e-6))
    w = w / w.mean()
    stats = dict(mean=float(mean), std=std, class_freq=dict(zip(CLASSES, freq.round(5).tolist())),
                 class_weight_sqrt_inv=dict(zip(CLASSES, w.round(4).tolist())),
                 unlabeled_frac=unl / tot, n_images_for_stats=len(sub), val_sols=sorted(int(v) for v in val_sols),
                 seed=a.seed)
    save_json(stats, out / "stats.json")
    print(f"ortalama={mean:.4f} std={std:.4f}  sınıf frekansı={stats['class_freq']}  "
          f"etiketsiz piksel oranı={stats['unlabeled_frac']:.3f}")


if __name__ == "__main__":
    main()
