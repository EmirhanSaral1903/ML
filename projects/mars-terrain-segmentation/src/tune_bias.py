"""Büyük kaya sınıfı için logit kaydırmasını doğrulama kümesinde seçer.

Neden: Eğitimde sınıf ağırlıklı çapraz entropi kullanıldı (büyük kaya ~2.6, ana kaya ~0.33).
Ağırlıklı kayıp, modelin çıktısını yaklaşık log(w_c) kadar ağırlığı büyük sınıf lehine kaydırır:
recall artar, precision düşer. Büyük kaya çok nadir olduğu için (etiketli piksellerin <%1'i)
düşük precision IoU'yu çökertir. Burada büyük kaya logit'ine b <= 0 eklenir ve b, **yalnızca
doğrulama kümesinde** mIoU'yu en yükseğe çıkaran değer olarak seçilir. Test kümesine bakılmaz.

Model her görüntü için bir kez çalıştırılır; tüm b değerleri aynı logit'ler üzerinde taranır.

Örnek:
    python src/tune_bias.py --ckpt runs/unet_r34/best.pt --splits data/splits --out reports/unet_r34_bias --tta
    python src/evaluate.py --ckpt runs/unet_r34/best.pt --splits data/splits --out reports/unet_r34_bias \
        --tta --bias-json reports/unet_r34_bias/bias.json
Çıktılar: bias_sweep.csv, bias_sweep.png, bias.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import CLASSES, IGNORE, NUM_CLASSES, load_label, metrics_from_confusion, save_json  # noqa: E402
from dataset import load_for_eval  # noqa: E402
from evaluate import predict_logits  # noqa: E402

BR = CLASSES.index("big_rock")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--set", default="val", help="Seçimin yapıldığı küme (test kullanmayın)")
    p.add_argument("--grid", type=float, nargs=3, default=[-4.0, 0.0, 0.25], metavar=("MIN", "MAX", "STEP"))
    p.add_argument("--tta", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    if a.set.startswith("test"):
        raise SystemExit("Kaydırma test kümesinde seçilmez; --set val kullanın.")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    from train import build_model
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["arch"], cfg["encoder"], "none").to(device).eval()
    model.load_state_dict(ck["model"])

    grid = np.round(np.arange(a.grid[0], a.grid[1] + 1e-9, a.grid[2]), 4)
    cms = torch.zeros(len(grid), NUM_CLASSES, NUM_CLASSES, dtype=torch.int64, device=device)
    df = pd.read_csv(Path(a.splits) / f"{a.set}.csv")
    if a.limit:
        df = df.iloc[:a.limit]
    for i, r in enumerate(df.itertuples()):
        gt = torch.from_numpy(load_label(Path(r.label)).astype(np.int64)).to(device)
        x, _ = load_for_eval(r.image, cfg["size"], ck["mean"], ck["std"])
        lg = predict_logits(model, x.to(device), tuple(gt.shape), a.tta)
        m = gt != IGNORE
        g = gt[m]
        lgm = lg[:, m]  # (C, N)
        for k, b in enumerate(grid):
            lgm[BR] += float(b) - (float(grid[k - 1]) if k else 0.0)  # birikimli kaydırma
            pr = lgm.argmax(0)
            cms[k] += torch.bincount(NUM_CLASSES * g + pr, minlength=NUM_CLASSES ** 2).view(NUM_CLASSES, NUM_CLASSES)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(df)}", flush=True)

    rows = []
    for b, cm in zip(grid, cms.cpu().numpy()):
        mt = metrics_from_confusion(cm)
        rows.append(dict(bias=float(b), miou=mt["miou"], iou_big_rock=mt["iou"]["big_rock"],
                         precision_big_rock=mt["precision"]["big_rock"], recall_big_rock=mt["recall"]["big_rock"],
                         **{f"iou_{c}": mt["iou"][c] for c in CLASSES if c != "big_rock"}))
    res = pd.DataFrame(rows)
    res.to_csv(out / "bias_sweep.csv", index=False)
    # Eşitlikte (1e-4 içinde) 0'a en yakın kaydırma: en az müdahale
    cand = res[res.miou >= res.miou.max() - 1e-4]
    best = cand.loc[cand.bias.idxmax()]
    bias = [0.0] * NUM_CLASSES
    bias[BR] = float(best.bias)
    save_json(dict(bias=bias, selected_on=a.set, n_images=len(df), tta=a.tta, ckpt=a.ckpt,
                   best=best.to_dict(), baseline=res.loc[res.bias == 0].iloc[0].to_dict()), out / "bias.json")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(res.bias, res.miou, "k-o", ms=3, label="mIoU")
    ax.plot(res.bias, res.iou_big_rock, "-", color="tab:red", label="IoU büyük kaya")
    ax.plot(res.bias, res.precision_big_rock, "--", color="tab:red", alpha=0.6, label="precision büyük kaya")
    ax.plot(res.bias, res.recall_big_rock, ":", color="tab:red", alpha=0.6, label="recall büyük kaya")
    ax.axvline(best.bias, color="gray", lw=0.8)
    ax.set_xlabel("büyük kaya logit kaydırması b"); ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title(f"{a.set} kümesinde tarama (seçilen b = {best.bias:g})", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "bias_sweep.png", dpi=130); plt.close(fig)
    print(res.round(4).to_string(index=False))
    print(f"Seçilen b = {best.bias:g}  ({a.set} mIoU {res.loc[res.bias == 0, 'miou'].iloc[0]:.4f} -> {best.miou:.4f})"
          f"  -> {out / 'bias.json'}")


if __name__ == "__main__":
    main()
