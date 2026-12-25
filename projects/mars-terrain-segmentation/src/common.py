"""Ortak tanımlar: sınıflar, dosya eşleştirme, sol gruplama, metrikler, renklendirme."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["soil", "bedrock", "sand", "big_rock"]          # piksel değerleri 0..3
CLASSES_TR = ["toprak", "ana kaya", "kum", "büyük kaya"]
IGNORE = 255
NUM_CLASSES = 4
# Görselleştirme renkleri (RGB): toprak, ana kaya, kum, büyük kaya
PALETTE = np.array([[166, 118, 29], [117, 112, 179], [230, 171, 2], [217, 95, 2]], dtype=np.uint8)

MSL_SOL_SECONDS = 88775.244  # bir Mars günü (sol) saniye cinsinden
_SCLK = re.compile(r"N[LR][AB]_(\d+)")


def ncam_root(data_root: str | Path) -> Path:
    return Path(data_root) / "msl" / "ncam"


def stem(path: str | Path) -> str:
    return Path(path).stem.replace("_merged", "")


def sol_group(name: str) -> int:
    """Görüntü adındaki uzay aracı saatinden (SCLK, saniye) bir gün indeksi türetir.

    Bu, görev solüyle birebir aynı değildir (sabit bir kayma vardır), ama aynı
    gün çekilmiş görüntüleri aynı gruba koymak için yeterlidir: kontrol edilen 499 görüntünün
    tamamı sol'ün 0.29-0.77 aralığında, yani grup sınırı (0.0) çekim yapılmayan geceye düşüyor.
    """
    m = _SCLK.match(Path(name).name)
    if not m:
        raise ValueError(f"SCLK okunamadı: {name}")
    return int(int(m.group(1)) / MSL_SOL_SECONDS)


def image_path(root: Path, s: str) -> Path:
    return root / "images" / "edr" / f"{s}.JPG"


def mask_paths(root: Path, s: str) -> tuple[Path, Path]:
    return (root / "images" / "mxy" / f"{s.replace('EDR', 'MXY')}.png",
            root / "images" / "rng-30m" / f"{s.replace('EDR', 'RNG')}.png")


def load_gray(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"))


def load_label(path: Path) -> np.ndarray:
    return np.array(Image.open(path))


# --------------------------------------------------------------------------- #
# Metrikler
# --------------------------------------------------------------------------- #
def confusion(pred: np.ndarray, gt: np.ndarray, n: int = NUM_CLASSES) -> np.ndarray:
    """Satır = gerçek, sütun = tahmin. 255 (etiketsiz) pikseller dışarıda."""
    m = gt != IGNORE
    return np.bincount(n * gt[m].astype(np.int64) + pred[m].astype(np.int64),
                       minlength=n * n).reshape(n, n)


def metrics_from_confusion(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    support = cm.sum(1)
    present = support > 0
    return {
        "pixel_acc": float(tp.sum() / max(cm.sum(), 1)),
        "miou": float(np.nanmean(iou[present])) if present.any() else float("nan"),
        "iou": {c: (None if np.isnan(v) else float(v)) for c, v in zip(CLASSES, iou)},
        "recall": {c: (float(tp[i] / support[i]) if support[i] else None) for i, c in enumerate(CLASSES)},
        "precision": {c: (float(tp[i] / (tp[i] + fp[i])) if (tp[i] + fp[i]) else None)
                      for i, c in enumerate(CLASSES)},
        "support_pixels": {c: int(v) for c, v in zip(CLASSES, support)},
        "confusion": cm.tolist(),
    }


def colorize(label: np.ndarray) -> np.ndarray:
    out = np.zeros(label.shape + (3,), np.uint8)
    for k in range(NUM_CLASSES):
        out[label == k] = PALETTE[k]
    return out


def overlay(gray: np.ndarray, label: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(float)
    col = colorize(label).astype(float)
    m = (label != IGNORE)[..., None]
    return np.where(m, (1 - alpha) * rgb + alpha * col, rgb).astype(np.uint8)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def load_json(path):
    return json.loads(Path(path).read_text())
