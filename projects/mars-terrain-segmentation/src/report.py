"""Eğitim eğrisi grafiği + modeller arası karşılaştırma tablosu.

Örnek:
    python src/report.py --log runs/unet_r34/log.csv \
        --metrics "U-Net R34=reports/unet_r34/metrics.json" "RF baseline=reports/rf/metrics.json" \
        --out reports
Çıktılar: reports/training_curves.png, reports/comparison.md (README'ye yapıştırılabilir Markdown tablo)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import CLASSES, CLASSES_TR, load_json  # noqa: E402


def curves(log: Path, out: Path):
    d = pd.read_csv(log)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(d.epoch, d.train_loss, marker="o", ms=3)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("eğitim kaybı (ağırlıklı CE)"); ax[0].grid(alpha=0.3)
    ax[1].plot(d.epoch, d.val_miou, marker="o", ms=3, color="black", label="mIoU")
    for c, t in zip(CLASSES, CLASSES_TR):
        ax[1].plot(d.epoch, d[f"val_iou_{c}"], lw=1, label=t)
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("doğrulama IoU"); ax[1].set_ylim(0, 1)
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=130); plt.close(fig)


def table(items: list[str]) -> str:
    lines = ["| Model | Küme | n | mIoU | Piksel doğr. | " + " | ".join(CLASSES_TR) + " |",
             "|---|---|---:|---:|---:|" + "---:|" * len(CLASSES)]
    for it in items:
        name, path = it.split("=", 1)
        res = load_json(path)["results"]
        for s, m in res.items():
            iou = " | ".join("—" if m["iou"][c] is None else f"{m['iou'][c]:.3f}" for c in CLASSES)
            lines.append(f"| {name} | {s} | {m['n_images']} | {m['miou']:.3f} | {m['pixel_acc']:.3f} | {iou} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log")
    p.add_argument("--metrics", nargs="*", default=[], help="'Ad=yol/metrics.json' biçiminde")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.log:
        curves(Path(a.log), out)
        print(f"-> {out / 'training_curves.png'}")
    if a.metrics:
        md = table(a.metrics)
        (out / "comparison.md").write_text(md)
        print(md)


if __name__ == "__main__":
    main()
