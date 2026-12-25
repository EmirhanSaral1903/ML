"""Ortak tanımlar: dosya eşleştirme, SAR okuma/normalizasyon, ikili su metrikleri."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

IGNORE = 255
BANDS = ["VV", "VH"]
DB_CLIP = (-50.0, 5.0)  # dB; VH'de durgun su -45 dB'ye kadar iniyor, bu aralığın dışı kırpılır
EVENTS = ["Bolivia", "Ghana", "India", "Mekong", "Nigeria", "Pakistan", "Paraguay", "Somalia", "Spain",
          "Sri-Lanka", "USA"]


def event_of(chip_id: str) -> str:
    return chip_id.split("_")[0]


def chip_paths(root: Path, chip_id: str) -> dict:
    d = Path(root)
    return {k: d / k / f"{chip_id}_{k}.tif" for k in ("S1Hand", "LabelHand", "S1OtsuLabelHand", "JRCWaterHand")}


def read_s1(path) -> np.ndarray:
    """(2, H, W) float32, dB. NaN korunur."""
    import rasterio
    with rasterio.open(path) as r:
        return r.read().astype(np.float32)


def read_label(path, s1: np.ndarray | None = None) -> np.ndarray:
    """(H, W) uint8: 0 su değil, 1 su, 255 veri yok (kaynakta -1).

    s1 verilirse SAR değeri NaN olan pikseller de 255 yapılır: girdi yoksa tahmin de değerlendirilmez.
    """
    import rasterio
    with rasterio.open(path) as r:
        a = r.read(1)
    out = np.full(a.shape, IGNORE, np.uint8)
    out[a == 0] = 0
    out[a == 1] = 1
    if s1 is not None:
        out[np.isnan(s1).any(0)] = IGNORE
    return out


def read_jrc(path) -> np.ndarray:
    """JRC Global Surface Water kalıcı su maskesi: (H, W) bool."""
    import rasterio
    with rasterio.open(path) as r:
        return r.read(1) > 0


def normalize(s1: np.ndarray, mean, std) -> np.ndarray:
    """dB kırp + z-skor; NaN -> 0 (yani bant ortalaması)."""
    x = np.clip(s1, *DB_CLIP)
    x = (x - np.asarray(mean, np.float32)[:, None, None]) / np.asarray(std, np.float32)[:, None, None]
    return np.nan_to_num(x, nan=0.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Metrikler (ikili: su = pozitif sınıf)
# --------------------------------------------------------------------------- #
def counts(pred: np.ndarray, gt: np.ndarray, extra_mask: np.ndarray | None = None) -> np.ndarray:
    """[TP, FP, FN, TN]; gt == 255 dışarıda. extra_mask verilirse yalnızca True pikseller sayılır."""
    m = gt != IGNORE
    if extra_mask is not None:
        m &= extra_mask
    p, g = pred[m].astype(bool), gt[m].astype(bool)
    return np.array([(p & g).sum(), (p & ~g).sum(), (~p & g).sum(), (~p & ~g).sum()], np.int64)


def scores(c) -> dict:
    tp, fp, fn, tn = (int(v) for v in c)
    div = lambda a, b: (a / b) if b else None  # noqa: E731
    p, r = div(tp, tp + fp), div(tp, tp + fn)
    return dict(iou=div(tp, tp + fp + fn), precision=p, recall=r,
                f1=(2 * p * r / (p + r)) if p and r else (0.0 if p is not None and r is not None else None),
                omission=None if r is None else 1 - r, commission=None if p is None else 1 - p,
                accuracy=div(tp + tn, tp + fp + fn + tn), tp=tp, fp=fp, fn=fn, tn=tn)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def load_json(path):
    return json.loads(Path(path).read_text())


def norm_stats(stats: dict, protocol: str) -> tuple[list, list]:
    """Protokolün bant ortalaması ve std'si. LOEO'da dışarıda bırakılan olayın kareleri hesaba katılmaz.

    stats: make_splits.py'nin stats.json'u; train_sums = {olay: [n, toplam VV, VH, kareler toplamı VV, VH]}.
    """
    ev = protocol.split(":", 1)[1] if protocol.startswith("loeo:") else None
    if ev is None or ev not in stats.get("train_sums", {ev: 0}):       # resmi bölme ya da train'de hiç karesi olmayan olay
        return stats["mean"], stats["std"]
    if "train_sums" not in stats:
        raise KeyError("stats.json eski biçimde (train_sums yok): make_splits.py'yi yeniden çalıştırın")
    s = np.sum([v for k, v in stats["train_sums"].items() if k != ev], axis=0)
    mean = s[1:3] / s[0]
    return mean.tolist(), np.sqrt(s[3:5] / s[0] - mean ** 2).tolist()


# --------------------------------------------------------------------------- #
# Bölme protokolleri
# --------------------------------------------------------------------------- #
def protocol_split(chips, protocol: str) -> dict:
    """chips: make_splits.py'nin chips.csv DataFrame'i. Dönüş: {küme adı: [chip_id, ...]}.

    official      : train / valid / test (aynı olaylar) + bolivia (görülmemiş olay)
    loeo:<Olay>   : o olay tamamen dışarıda (test); kalan olayların resmi train/valid kareleri kullanılır
    """
    if protocol == "official":
        return {k: chips.loc[chips.split == s, "chip_id"].tolist()
                for k, s in [("train", "train"), ("val", "valid"), ("test", "test"), ("bolivia", "bolivia")]}
    if protocol.startswith("loeo:"):
        ev = protocol.split(":", 1)[1]
        if ev not in set(chips.event):
            raise ValueError(f"Bilinmeyen olay: {ev}")
        rest = chips[chips.event != ev]
        return {"train": rest.loc[rest.split == "train", "chip_id"].tolist(),
                "val": rest.loc[rest.split == "valid", "chip_id"].tolist(),
                "test": chips.loc[chips.event == ev, "chip_id"].tolist()}
    raise ValueError(f"Bilinmeyen protokol: {protocol}")
