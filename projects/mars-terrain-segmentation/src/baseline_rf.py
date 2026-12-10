"""Klasik baseline: piksel başına el yapımı öznitelikler + Random Forest.

Amaç, derin modelin ne kadar katkı sağladığını ölçmek için basit ama dürüst bir
karşılaştırma noktası vermek. Öznitelikler küçültülmüş görüntüde (--size, varsayılan 256)
hesaplanır:
    parlaklık, 2 ölçekte yerel ortalama ve std (doku), Sobel gradyan büyüklüğü,
    Laplacian-of-Gaussian (2 ölçek), normalize satır konumu (Navcam'de satır ~ mesafe).
Eğitim: her eğitim görüntüsünden en fazla --px-per-image etiketli piksel örneklenir.
Tahmin: test görüntüleri için PNG etiket haritaları (--size çözünürlüğünde) yazılır;
evaluate.py --pred-dir bunları 1024'e en yakın komşu ile büyütüp değerlendirir.

Örnek:
    python src/baseline_rf.py --splits data/splits --out runs/rf --n-train 2000
    python src/evaluate.py --pred-dir runs/rf/pred --splits data/splits --out reports/rf --sets test_min1 test_min2 test_min3
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier

from common import CLASSES, IGNORE, NUM_CLASSES, save_json

FEATURES = ["intensity", "mean_s1", "std_s1", "mean_s2", "std_s2", "sobel", "log_s1", "log_s2", "row"]


def features(gray: np.ndarray) -> np.ndarray:
    """gray: (H, W) float32 [0,1]. Dönüş: (H*W, F)."""
    x = gray.astype(np.float32)
    H, W = x.shape
    f = [x]
    for k in (5, 15):
        m = ndi.uniform_filter(x, k)
        m2 = ndi.uniform_filter(x * x, k)
        f += [m, np.sqrt(np.maximum(m2 - m * m, 0))]
    f.append(np.hypot(ndi.sobel(x, 0), ndi.sobel(x, 1)))
    f += [ndi.gaussian_laplace(x, 1.5), ndi.gaussian_laplace(x, 4.0)]
    f.append(np.repeat(np.linspace(0, 1, H, dtype=np.float32)[:, None], W, 1))
    return np.stack(f, -1).reshape(-1, len(f))


def load_pair(r, size):
    img = Image.open(r.image).convert("L").resize((size, size), Image.BILINEAR)
    lbl = Image.open(r.label).resize((size, size), Image.NEAREST)
    y = np.asarray(lbl, np.int64).copy()
    y[(y >= NUM_CLASSES) & (y != IGNORE)] = IGNORE
    return np.asarray(img, np.float32) / 255.0, y


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--n-train", type=int, default=2000, help="Kullanılacak eğitim görüntüsü sayısı")
    p.add_argument("--px-per-image", type=int, default=2000)
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--max-depth", type=int, default=20)
    p.add_argument("--sets", nargs="+", default=["test_min1", "test_min2", "test_min3", "val"])
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    out = Path(a.out); (out / "pred").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    tr = pd.read_csv(Path(a.splits) / "train.csv")
    tr = tr.sample(min(a.n_train, len(tr)), random_state=a.seed)
    X, Y = [], []
    t0 = time.time()
    for r in tr.itertuples():
        g, y = load_pair(r, a.size)
        F = features(g)
        y = y.ravel()
        idx = np.flatnonzero(y != IGNORE)
        if idx.size == 0:
            continue
        idx = rng.choice(idx, min(a.px_per_image, idx.size), replace=False)
        X.append(F[idx]); Y.append(y[idx])
    X, Y = np.concatenate(X), np.concatenate(Y)
    print(f"{len(tr)} görüntüden {len(Y):,} piksel örneklendi ({time.time() - t0:.0f} s). "
          f"Sınıf dağılımı: {dict(zip(CLASSES, np.bincount(Y, minlength=NUM_CLASSES).tolist()))}")

    # class_weight='balanced_subsample': büyük kaya gibi nadir sınıfların hiç tahmin edilmemesini önler
    clf = RandomForestClassifier(n_estimators=a.trees, max_depth=a.max_depth, n_jobs=-1, random_state=a.seed,
                                 class_weight="balanced_subsample", min_samples_leaf=5)
    t0 = time.time()
    clf.fit(X, Y)
    print(f"RF eğitildi ({time.time() - t0:.0f} s). Öznitelik önemleri: "
          + ", ".join(f"{n}={v:.3f}" for n, v in zip(FEATURES, clf.feature_importances_)))
    joblib.dump(clf, out / "rf.joblib", compress=3)

    done = set()
    for s in a.sets:
        csvp = Path(a.splits) / f"{s}.csv"
        if not csvp.exists():
            continue
        for r in pd.read_csv(csvp).itertuples():
            if r.stem in done:
                continue
            g = np.asarray(Image.open(r.image).convert("L").resize((a.size, a.size), Image.BILINEAR), np.float32) / 255
            pred = clf.predict(features(g)).reshape(a.size, a.size).astype(np.uint8)
            Image.fromarray(pred).save(out / "pred" / f"{r.stem}.png")
            done.add(r.stem)
    save_json(dict(vars(a), features=FEATURES, importances=dict(zip(FEATURES, clf.feature_importances_.tolist())),
                   n_pixels=int(len(Y))), out / "config.json")
    print(f"{len(done)} tahmin yazıldı: {out / 'pred'}")


if __name__ == "__main__":
    main()
