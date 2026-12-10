"""U-Net (segmentation_models_pytorch) ile Mars zemin segmentasyonu eğitimi.

Örnek (Colab/Kaggle GPU):
    python src/train.py --splits data/splits --out runs/unet_r34 --epochs 25 --size 512 --batch 16
CPU'da hızlı deneme:
    python src/train.py --splits data/splits --out runs/smoke --epochs 1 --size 256 --batch 4 \
        --encoder-weights none --limit 40

- Kayıp: çapraz entropi (255 = etiketsiz, yok sayılır) + isteğe bağlı sınıf ağırlıkları.
  Büyük kaya pikselleri eğitim verisinin ~%1'i; ağırlıksız eğitimde model bu sınıfı
  neredeyse hiç tahmin etmez. Varsayılan: ters frekansın karekökü (stats.json).
- Her epoch sonunda doğrulama mIoU'su (eğitim çözünürlüğünde) hesaplanır; en iyisi best.pt.
- Her epoch sonunda last.pt yazılır; --resume ile kalınan yerden devam edilir
  (Colab oturumu koparsa diye).
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import CLASSES, IGNORE, NUM_CLASSES, confusion, load_json, metrics_from_confusion, save_json
from dataset import AI4MarsDataset


def build_model(arch: str, encoder: str, weights: str | None):
    import segmentation_models_pytorch as smp
    w = None if (weights is None or str(weights).lower() == "none") else weights
    Arch = {"unet": smp.Unet, "deeplabv3plus": smp.DeepLabV3Plus, "fpn": smp.FPN}[arch.lower()]
    return Arch(encoder_name=encoder, encoder_weights=w, in_channels=1, classes=NUM_CLASSES)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", required=True, help="make_splits.py çıktı klasörü")
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default="unet", choices=["unet", "deeplabv3plus", "fpn"])
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--encoder-weights", default="imagenet", help="'imagenet' ya da 'none'")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--class-weights", default="sqrt_inv", choices=["sqrt_inv", "none"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="Hızlı deneme için görüntü sınırı")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None)
    return p.parse_args()


@torch.no_grad()
def validate(model, loader, device, amp):
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            pred = model(x).argmax(1).cpu().numpy()
        cm += confusion(pred, y.numpy())
    return metrics_from_confusion(cm)


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    import random
    random.seed(a.seed)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = load_json(Path(a.splits) / "stats.json")
    mean, std = stats["mean"], stats["std"]

    tr = AI4MarsDataset(Path(a.splits) / "train.csv", a.size, mean, std, augment=True, limit=a.limit)
    va = AI4MarsDataset(Path(a.splits) / "val.csv", a.size, mean, std, augment=False,
                        limit=None if a.limit is None else max(a.limit // 4, 4))
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=amp, drop_last=True,
                    persistent_workers=a.workers > 0)
    vl = DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=amp)
    print(f"cihaz={device}  train={len(tr)}  val={len(va)}  adım/epoch={len(tl)}")

    model = build_model(a.arch, a.encoder, a.encoder_weights).to(device)
    w = None
    if a.class_weights == "sqrt_inv":
        w = torch.tensor([stats["class_weight_sqrt_inv"][c] for c in CLASSES], dtype=torch.float32, device=device)
        print("sınıf ağırlıkları:", dict(zip(CLASSES, w.tolist())))
    crit = nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total = a.epochs * len(tl)
    warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=amp)

    start, best = 0, -1.0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); start, best = ck["epoch"] + 1, ck["best"]
        print(f"devam: epoch {start}, en iyi val mIoU {best:.4f}")

    save_json(vars(a) | {"mean": mean, "std": std}, out / "config.json")
    log_path = out / "log.csv"
    new_log = not log_path.exists() or start == 0
    with open(log_path, "w" if new_log else "a", newline="") as lf:
        wr = csv.writer(lf)
        if new_log:
            wr.writerow(["epoch", "train_loss", "val_miou", "val_pixel_acc"] + [f"val_iou_{c}" for c in CLASSES]
                        + ["lr", "seconds"])
        for ep in range(start, a.epochs):
            model.train()
            t0, run, nb = time.time(), 0.0, 0
            for x, y in tl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    loss = crit(model(x), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                run += loss.item(); nb += 1
                if nb % 50 == 0:
                    print(f"  ep {ep} adım {nb}/{len(tl)} kayıp {run / nb:.4f}", flush=True)
            m = validate(model, vl, device, amp)
            dt = time.time() - t0
            wr.writerow([ep, run / max(nb, 1), m["miou"], m["pixel_acc"]] + [m["iou"][c] for c in CLASSES]
                        + [sched.get_last_lr()[0], round(dt, 1)])
            lf.flush()
            print(f"epoch {ep}: kayıp {run / max(nb, 1):.4f}  val mIoU {m['miou']:.4f}  "
                  f"IoU {', '.join(f'{c}={m['iou'][c] or 0:.3f}' for c in CLASSES)}  ({dt:.0f} s)", flush=True)
            if m["miou"] > best:
                best = m["miou"]
                torch.save({"model": model.state_dict(), "config": vars(a), "mean": mean, "std": std,
                            "epoch": ep, "val": m}, out / "best.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep, "best": best}, out / "last.pt")
    print(f"Bitti. En iyi val mIoU: {best:.4f}  ->  {out / 'best.pt'}")


if __name__ == "__main__":
    main()
