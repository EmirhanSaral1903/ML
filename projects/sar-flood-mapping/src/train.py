"""Sentinel-1 (VV, VH) ile su / su değil segmentasyonu: U-Net eğitimi.

Örnek:
    python src/train.py --data data/sen1floods11 --splits data/splits --protocol official --out runs/official
    python src/train.py ... --protocol loeo:Bolivia --out runs/loeo/Bolivia   # bir olayı dışarıda bırak
CPU'da hızlı deneme:
    python src/train.py ... --epochs 2 --encoder-weights none --limit 16 --workers 0

- Kayıp: çapraz entropi (255 = veri yok, yok sayılır). Sınıf ağırlığı kullanılmaz; su/su değil
  dengesizliği, karar eşiğinin doğrulama kümesinde seçilmesiyle (evaluate.py) ele alınır.
- Eğitim 256 px rastgele kırpmalarla, doğrulama tam 512 px karelerde yapılır (model tam evrişimli).
- Model seçimi: doğrulama su IoU'su (eşik 0.5). best.pt + last.pt (--resume ile devam).
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import IGNORE, counts, load_json, protocol_split, save_json, scores
from dataset import S1Dataset


def build_model(arch: str, encoder: str, weights: str | None):
    import segmentation_models_pytorch as smp
    w = None if (weights is None or str(weights).lower() == "none") else weights
    Arch = {"unet": smp.Unet, "deeplabv3plus": smp.DeepLabV3Plus, "fpn": smp.FPN}[arch.lower()]
    return Arch(encoder_name=encoder, encoder_weights=w, in_channels=2, classes=2)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--protocol", default="official", help="official | loeo:<Olay>")
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default="unet", choices=["unet", "deeplabv3plus", "fpn"])
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--encoder-weights", default="imagenet")
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--repeat", type=int, default=4, help="Bir epoch'ta her kareden kaç rastgele kırpma")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None)
    return p.parse_args()


@torch.no_grad()
def validate(model, loader, device, amp):
    model.eval()
    c = np.zeros(4, np.int64)
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=amp):
            pred = model(x.to(device)).argmax(1).cpu().numpy()
        c += counts(pred, y.numpy().astype(np.uint8))
    return scores(c)


def main():
    a = parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stats = load_json(Path(a.splits) / "stats.json")
    sp = protocol_split(pd.read_csv(Path(a.splits) / "chips.csv"), a.protocol)
    tr_ids, va_ids = sp["train"][:a.limit], sp["val"][:(a.limit // 2 if a.limit else None)]

    tr = S1Dataset(a.data, tr_ids, stats["mean"], stats["std"], crop=a.crop, augment=True, repeat=a.repeat)
    va = S1Dataset(a.data, va_ids, stats["mean"], stats["std"])
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    pin_memory=amp, persistent_workers=a.workers > 0)
    vl = DataLoader(va, batch_size=4, shuffle=False, num_workers=0)
    print(f"protokol={a.protocol} cihaz={device} train={len(tr_ids)} kare  val={len(va_ids)} kare  "
          f"adım/epoch={len(tl)}", flush=True)

    model = build_model(a.arch, a.encoder, a.encoder_weights).to(device)
    crit = nn.CrossEntropyLoss(ignore_index=IGNORE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total = a.epochs * len(tl)
    warm = min(200, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=amp)

    start, best = 0, -1.0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); start, best = ck["epoch"] + 1, ck["best"]
        print(f"devam: epoch {start}, en iyi val IoU {best:.4f}")
    if start >= a.epochs:
        print("Eğitim zaten tamamlanmış."); return

    save_json(vars(a) | {"mean": stats["mean"], "std": stats["std"], "train_ids": tr_ids, "val_ids": va_ids},
              out / "config.json")
    log_path = out / "log.csv"
    new_log = start == 0 or not log_path.exists()
    with open(log_path, "w" if new_log else "a", newline="") as lf:
        wr = csv.writer(lf)
        if new_log:
            wr.writerow(["epoch", "train_loss", "val_iou", "val_precision", "val_recall", "lr", "seconds"])
        for ep in range(start, a.epochs):
            model.train()
            t0, run, nb = time.time(), 0.0, 0
            for x, y in tl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    loss = crit(model(x), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update(); sched.step()
                run += loss.item(); nb += 1
            m = validate(model, vl, device, amp)
            dt = time.time() - t0
            wr.writerow([ep, run / max(nb, 1), m["iou"], m["precision"], m["recall"], sched.get_last_lr()[0],
                         round(dt, 1)]); lf.flush()
            print(f"epoch {ep:3d}: kayıp {run / max(nb, 1):.4f}  val IoU {m['iou'] or 0:.4f}  "
                  f"P {m['precision'] or 0:.3f} R {m['recall'] or 0:.3f}  ({dt:.0f} s)", flush=True)
            if (m["iou"] or 0) > best:
                best = m["iou"] or 0
                torch.save({"model": model.state_dict(), "config": vars(a), "mean": stats["mean"],
                            "std": stats["std"], "epoch": ep, "val": m}, out / "best.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep, "best": best}, out / "last.pt")
    print(f"Bitti. En iyi val IoU: {best:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
