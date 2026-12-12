"""Rapor grafikleri: eğitim eğrisi, olay bazında IoU karşılaştırması, eşik eğrisi.

Örnek:
    python src/report.py --log runs/official/log.csv --official reports/official/metrics.json \
        --loeo reports/loeo --out reports
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import load_json  # noqa: E402

LABELS = {"jrc": "JRC kalıcı su", "otsu_vh": "Otsu (kare başına, VH)", "otsu_given": "Otsu (veri setiyle gelen)",
          "thr_vh": "Global eşik VH", "thr_vv": "Global eşik VV", "unet@0.5": "U-Net (eşik 0.5)",
          "unet": "U-Net (eşik val'de)"}


def curves(log, out):
    d = pd.read_csv(log)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(d.epoch, d.train_loss); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("eğitim kaybı (CE)")
    ax[1].plot(d.epoch, d.val_iou, "k", label="IoU")
    ax[1].plot(d.epoch, d.val_precision, lw=1, label="precision")
    ax[1].plot(d.epoch, d.val_recall, lw=1, label="recall")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("doğrulama (eşik 0.5)"); ax[1].set_ylim(0, 1); ax[1].legend()
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=130); plt.close(fig)


def loeo_bars(loeo_dir, out, methods=("otsu_given", "thr_vh", "unet")):
    d = pd.read_csv(Path(loeo_dir) / "per_event.csv")
    piv = d.pivot(index="event", columns="method", values="iou")
    methods = [m for m in methods if m in piv]
    piv = piv.sort_values(methods[-1])
    y = np.arange(len(piv)); h = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(piv) + 1.2))
    for k, m in enumerate(methods):
        ax.barh(y + k * h, piv[m], h, label=LABELS.get(m, m))
    ax.set_yticks(y + h * (len(methods) - 1) / 2, piv.index); ax.set_xlim(0, 1)
    ax.set_xlabel("su IoU (olay eğitimde hiç görülmedi)"); ax.grid(axis="x", alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "loeo_per_event.png", dpi=130); plt.close(fig)


def table(official, loeo_dir):
    lines = []
    if official:
        m = load_json(official)["results"]
        lines += ["### Resmi bölme", "", "| Yöntem | " + " | ".join(f"{s} IoU" for s in m) + " | test sel recall |",
                  "|---|" + "---:|" * (len(m) + 1)]
        for meth in m["test"]:
            lines.append(f"| {LABELS.get(meth, meth)} | " + " | ".join(f"{m[s][meth]['iou']:.3f}" for s in m)
                         + f" | {m['test'][meth]['flood_recall']:.3f} |")
        lines.append("")
    if loeo_dir:
        s = pd.read_csv(Path(loeo_dir) / "summary.csv")
        lines += ["### Bir olayı dışarıda bırak (11 kat)", "",
                  "| Yöntem | Havuzlanmış IoU | Olay ort. IoU | En kötü olay |", "|---|---:|---:|---|"]
        for r in s.itertuples():
            lines.append(f"| {LABELS.get(r.method, r.method)} | {r.pooled_iou:.3f} | {r.mean_event_iou:.3f} | "
                         f"{r.worst_event} ({r.min_event_iou:.3f}) |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log")
    p.add_argument("--official")
    p.add_argument("--loeo")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.log:
        curves(a.log, out)
    if a.loeo:
        loeo_bars(a.loeo, out)
    md = table(a.official, a.loeo)
    (out / "comparison.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
