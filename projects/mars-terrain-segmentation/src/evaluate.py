"""Eğitilmiş modeli (ya da baseline tahminlerini) uzman test etiketlerinde değerlendirir.

Değerlendirme **orijinal çözünürlükte (1024x1024)** yapılır: model çıktısı (logit)
bilineer olarak büyütülür, sonra argmax alınır. Etiketi 255 olan pikseller
(etiketsiz, rover gövdesi, >30 m) metriklere girmez.

Örnek:
    python src/evaluate.py --ckpt runs/unet_r34/best.pt --splits data/splits --out reports/unet_r34 --tta
Çıktılar (--out altında):
    metrics.json          her test sürümü (min1/min2/min3) ve val için: mIoU, sınıf IoU/recall/precision, karışıklık matrisi
    confusion_min1.png    normalize karışıklık matrisi
    samples_min1.png      rastgele örnekler: görüntü / uzman etiketi / tahmin
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from common import (CLASSES_TR, NUM_CLASSES, confusion, load_label, metrics_from_confusion,  # noqa: E402
                    overlay, save_json)
from dataset import load_for_eval  # noqa: E402


@torch.no_grad()
def predict_logits(model, x, out_hw, tta: bool):
    """(C, H, W) logit, orijinal çözünürlüğe bilineer büyütülmüş."""
    logits = model(x)
    if tta:
        logits = (logits + torch.flip(model(torch.flip(x, dims=[3])), dims=[3])) / 2
    return F.interpolate(logits.float(), size=out_hw, mode="bilinear", align_corners=False)[0]


def predict(model, x, out_hw, tta: bool, bias=None):
    """bias: sınıf başına logit'e eklenecek sabitler (tune_bias.py ile doğrulamada seçilir)."""
    lg = predict_logits(model, x, out_hw, tta)
    if bias is not None:
        lg = lg + torch.as_tensor(bias, dtype=lg.dtype, device=lg.device)[:, None, None]
    return lg.argmax(0).cpu().numpy().astype(np.uint8)


def plot_confusion(cm, title, path):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(NUM_CLASSES), CLASSES_TR, rotation=30)
    ax.set_yticks(range(NUM_CLASSES), CLASSES_TR)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Uzman etiketi"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_samples(samples, path, title):
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.4 * n), squeeze=False)
    for r, (name, gray, gt, pr) in enumerate(samples):
        for c, (img, t) in enumerate([(np.repeat(gray[..., None], 3, 2), name), (overlay(gray, gt), "Uzman etiketi"),
                                      (overlay(gray, pr), "Tahmin")]):
            axes[r, c].imshow(img); axes[r, c].set_title(t, fontsize=8); axes[r, c].axis("off")
    from matplotlib.patches import Patch
    from common import PALETTE
    fig.legend([Patch(color=PALETTE[k] / 255) for k in range(NUM_CLASSES)], CLASSES_TR, loc="lower center", ncol=4)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98)); fig.savefig(path, dpi=100); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", help="train.py best.pt")
    p.add_argument("--pred-dir", help="Model yerine hazır tahmin PNG'leri (baseline için): <pred-dir>/<stem>.png")
    p.add_argument("--splits", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sets", nargs="+", default=["test_min1", "test_min2", "test_min3", "val"])
    p.add_argument("--tta", action="store_true", help="Yatay çevirme ile test-zamanı augmentasyonu")
    p.add_argument("--n-samples", type=int, default=6)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--bias-json", help="tune_bias.py çıktısı (bias.json): sınıf logit kaydırmaları")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    bias = None
    if a.bias_json:
        from common import load_json
        bias = load_json(a.bias_json)["bias"]
        print("logit kaydırma:", bias)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model = None
    if a.ckpt:
        from train import build_model
        ck = torch.load(a.ckpt, map_location=device, weights_only=False)
        cfg = ck["config"]
        model = build_model(cfg["arch"], cfg["encoder"], "none").to(device).eval()
        model.load_state_dict(ck["model"])
        size, mean, std = cfg["size"], ck["mean"], ck["std"]
        print(f"model: {cfg['arch']}/{cfg['encoder']}, {size}px, epoch {ck['epoch']}")
    elif not a.pred_dir:
        raise SystemExit("--ckpt ya da --pred-dir gerekli")

    results = {}
    for s in a.sets:
        csvp = Path(a.splits) / f"{s}.csv"
        if not csvp.exists():
            continue
        df = pd.read_csv(csvp)
        if a.limit:
            df = df.iloc[:a.limit]
        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
        per_img = []
        pick = set(random.Random(0).sample(range(len(df)), min(a.n_samples, len(df))))
        samples = []
        for i, r in enumerate(df.itertuples()):
            gt = load_label(Path(r.label))
            if model is not None:
                x, gray = load_for_eval(r.image, size, mean, std)
                pr = predict(model, x.to(device), gt.shape, a.tta, bias)
            else:
                from PIL import Image
                gray = np.asarray(Image.open(r.image).convert("L"))
                pr = np.asarray(Image.open(Path(a.pred_dir) / f"{r.stem}.png").resize(gt.shape[::-1], Image.NEAREST))
            c = confusion(pr, gt)
            cm += c
            per_img.append(metrics_from_confusion(c)["miou"])
            if i in pick:
                samples.append((r.stem, gray, gt, pr))
        m = metrics_from_confusion(cm)
        m["n_images"] = len(df)
        m["per_image_miou_median"] = float(np.nanmedian(per_img)) if per_img else None
        results[s] = m
        print(f"{s:10s} n={len(df):4d}  mIoU={m['miou']:.4f}  piksel doğruluğu={m['pixel_acc']:.4f}  IoU: "
              + ", ".join(f"{k}={v:.3f}" if v is not None else f"{k}=—" for k, v in m["iou"].items()))
        plot_confusion(cm, f"{s} (satır normalize)", out / f"confusion_{s}.png")
        if samples:
            plot_samples(samples, out / f"samples_{s}.png", s)
    save_json(dict(results=results, ckpt=a.ckpt, pred_dir=a.pred_dir, tta=a.tta, bias=bias), out / "metrics.json")
    print(f"Kaydedildi: {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
