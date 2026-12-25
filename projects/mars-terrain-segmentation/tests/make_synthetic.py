"""CI için küçük sentetik AI4Mars kopyası: aynı klasör yapısı, dosya adları ve sınıf kodları.

Veri gerçekçi değildir; yalnızca kodun indirme yapmadan uçtan uca çalıştığını sınar.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=40); p.add_argument("--n-test", type=int, default=8)
    p.add_argument("--size", type=int, default=256)
    a = p.parse_args(); r = Path(a.out) / "msl" / "ncam"; rng = np.random.default_rng(0); n = a.size
    dirs = [r / "images" / d for d in ("edr", "mxy", "rng-30m")] + [r / "labels" / "train"] + \
           [r / "labels" / "test" / f"masked-gold-min{k}-100agree" for k in (1, 2, 3)]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    for i in range(a.n_train + a.n_test):
        # 4 görüntü aynı "sol"de; test görüntüleri ayrı sol'lerde
        stem = f"NLB_{400000000 + (i // 4) * 88776 + i * 50}EDR_F0000000NCAM{i:05d}M1"
        f = gaussian_filter(rng.normal(size=(n, n)), 12)
        c = np.digitize(f, np.quantile(f, [0.4, 0.7, 0.93]))
        img = np.array([110, 150, 80, 200])[c] + rng.normal(0, 12, (n, n))
        y = c.astype(np.uint8); y[: n // 5] = 255
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(r / "images" / "edr" / f"{stem}.JPG")
        for d, t in (("mxy", "MXY"), ("rng-30m", "RNG")):
            Image.fromarray(np.zeros((n, n), np.uint8)).save(r / "images" / d / f"{stem.replace('EDR', t)}.png")
        if i < a.n_train:
            Image.fromarray(y).save(r / "labels" / "train" / f"{stem}.png")
        else:
            for k in (1, 2, 3):
                Image.fromarray(y).save(r / "labels" / "test" / f"masked-gold-min{k}-100agree" / f"{stem}_merged.png")
    print(f"{a.n_train} eğitim + {a.n_test} test sentetik görüntü -> {r}")


if __name__ == "__main__":
    main()
