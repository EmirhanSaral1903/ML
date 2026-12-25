"""Ultralytics YOLO ile krater dedektörü eğitimi.

Örnek:
    python src/train.py --data data/processed/yolo/data.yaml --model yolo11s.pt --epochs 100

Notlar:
- Görüntüler tek bantlı (gri). Renk (HSV) augmentasyonları anlamsız olduğu için kapalı.
- Dikey/yatay çevirme açık: mozaikte güneş geliş yönü zaten değişken, gölge
  yönüne karşı invaryans istenen bir özellik.
- Ölçek augmentasyonu sınırlı tutuldu: çap tahmininin fiziksel ölçeği
  (m/px) sabit; aşırı ölçekleme küçük kraterleri tespit eşiğinin altına iter.
- Sonuçlar runs/crater/<name>/ altına yazılır (git'e girmez).
"""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="split.py'nin ürettiği data.yaml")
    p.add_argument("--model", default="yolo11s.pt",
                   help="Başlangıç ağırlıkları (ör. yolo11n.pt, yolo11s.pt, yolov8s.pt) ya da .yaml (sıfırdan)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None, help="0, 'cpu', '0,1' ...; boşsa otomatik")
    p.add_argument("--name", default="baseline")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=30, help="Erken durdurma sabrı (epoch)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true",
                   help="runs/crater/<name>/weights/last.pt varsa yarıda kalan eğitimi sürdür")
    return p.parse_args()


def main():
    args = parse_args()
    from ultralytics import YOLO  # ağır import; --help hızlı kalsın

    # Mutlak yol: Ultralytics göreli project yolunun başına kendi runs_dir'ini ekliyor.
    project = str(Path("runs/crater").resolve())
    last = Path(project) / args.name / "weights/last.pt"
    resume = args.resume and last.exists()
    model = YOLO(str(last) if resume else args.model)
    model.train(resume=True) if resume else model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, project=project, name=args.name, seed=args.seed,
        deterministic=True, patience=args.patience, workers=args.workers,
        single_cls=True,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.2,   # gri görüntü: sadece parlaklık oynaması
        fliplr=0.5, flipud=0.5, degrees=0.0,
        scale=0.2, translate=0.1, mosaic=1.0, mixup=0.0,
    )
    metrics = model.val(data=args.data, split="test", project=project, name=f"{args.name}_test")
    print(f"Test mAP50: {metrics.box.map50:.4f}  mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
