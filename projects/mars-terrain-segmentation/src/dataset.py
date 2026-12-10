"""PyTorch veri kümesi ve augmentasyonlar."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from common import IGNORE


class AI4MarsDataset(Dataset):
    """Bir CSV listesinden (image, label) çiftleri okur.

    size: kare giriş boyutu (ör. 512). Görüntü bilineer, etiket en yakın komşu ile yeniden boyutlanır.
    augment: sadece eğitimde. Navcam görüntüleri yere bakan görüntüler olduğu için dikey
    çevirme ya da büyük döndürme kullanılmaz (gökyüzü/ufuk ve mesafe yönü anlamlı).
    """

    def __init__(self, csv: str | Path, size: int = 512, mean: float = 0.5, std: float = 0.25,
                 augment: bool = False, limit: int | None = None):
        self.df = pd.read_csv(csv)
        if limit:
            self.df = self.df.iloc[:limit]
        self.size, self.mean, self.std, self.augment = size, mean, std, augment

    def __len__(self):
        return len(self.df)

    def _load(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["image"]).convert("L")
        lbl = Image.open(r["label"])
        return img, lbl

    def __getitem__(self, i):
        img, lbl = self._load(i)
        S = self.size
        if self.augment:
            # Rastgele kırpma (alanın %40-100'ü) + yeniden boyutlandırma
            W, H = img.size
            scale = random.uniform(0.4, 1.0)
            cw, ch = int(W * np.sqrt(scale)), int(H * np.sqrt(scale))
            x0, y0 = random.randint(0, W - cw), random.randint(0, H - ch)
            img = img.crop((x0, y0, x0 + cw, y0 + ch))
            lbl = lbl.crop((x0, y0, x0 + cw, y0 + ch))
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                lbl = lbl.transpose(Image.FLIP_LEFT_RIGHT)
        img = img.resize((S, S), Image.BILINEAR)
        lbl = lbl.resize((S, S), Image.NEAREST)
        x = np.asarray(img, np.float32) / 255.0
        if self.augment:
            # Parlaklık / kontrast / gama oynaması
            g = random.uniform(0.8, 1.25)
            x = np.clip(x, 0, 1) ** g
            x = (x - x.mean()) * random.uniform(0.8, 1.2) + x.mean() + random.uniform(-0.08, 0.08)
            x = np.clip(x, 0, 1)
        x = (x - self.mean) / self.std
        y = np.asarray(lbl, np.int64).copy()
        y[(y > 3) & (y != IGNORE)] = IGNORE
        return torch.from_numpy(x[None].astype(np.float32)), torch.from_numpy(y)


def load_for_eval(image_path: str, size: int, mean: float, std: float):
    """Değerlendirme için: modele giren tensör + orijinal gri görüntü."""
    img = Image.open(image_path).convert("L")
    orig = np.asarray(img)
    x = np.asarray(img.resize((size, size), Image.BILINEAR), np.float32) / 255.0
    x = (x - mean) / std
    return torch.from_numpy(x[None, None].astype(np.float32)), orig
