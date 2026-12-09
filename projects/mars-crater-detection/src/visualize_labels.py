"""Etiket kontrolü: rastgele karoları YOLO kutularıyla birlikte çizer.

Eğitime geçmeden önce MUTLAKA çalıştır ve gözle bak. İzdüşüm, boylam
konvansiyonu ya da CRS hatası varsa kutular sistematik olarak kayar; model
hata vermeden bu yanlış etiketleri öğrenir.

Kontrol listesi:
  - Kutular kraterlerin üstünde mi, yoksa hepsi aynı yöne mi kaymış?
  - Kutu boyutu krater kenarıyla uyumlu mu (çap ölçeği doğru mu)?
  - Görünen ama etiketsiz büyük kraterler var mı? (katalog eksikliği ya da min-px filtresi)

Örnek:
    python src/visualize_labels.py --data data/processed --n 16 --out results/label_check.png
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="make_labels.py çıktı klasörü")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only-labeled", action="store_true", help="Sadece en az bir etiketi olan karolar")
    a = p.parse_args()

    img_dir = Path(a.data) / "tiles" / "images"
    lbl_dir = Path(a.data) / "tiles" / "labels"
    names = sorted(f.stem for f in img_dir.glob("*.png"))
    if a.only_labeled:
        names = [n for n in names if (lbl_dir / f"{n}.txt").stat().st_size > 0]
    if not names:
        raise SystemExit("Karo bulunamadı.")
    random.Random(a.seed).shuffle(names)
    names = names[:a.n]

    cols = int(np.ceil(np.sqrt(len(names))))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, n in zip(axes.ravel(), names):
        img = np.array(Image.open(img_dir / f"{n}.png"))
        h, w = img.shape[:2]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        lines = (lbl_dir / f"{n}.txt").read_text().split()
        vals = np.array(lines, float).reshape(-1, 5) if lines else np.zeros((0, 5))
        for _, cx, cy, bw, bh in vals:
            ax.add_patch(Rectangle(((cx - bw / 2) * w, (cy - bh / 2) * h), bw * w, bh * h,
                                   fill=False, ec="#ff3b30", lw=1))
        ax.set_title(f"{n}  ({len(vals)})", fontsize=8)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print(f"Kaydedildi: {a.out}")


if __name__ == "__main__":
    main()
