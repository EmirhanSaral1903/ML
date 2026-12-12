"""PyTorch veri kümesi. Tüm kareler belleğe alınır (446 kare x 2 bant x 512^2 float32 ~ 0.9 GB üst sınır)."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from common import chip_paths, normalize, read_label, read_s1


class S1Dataset(Dataset):
    """crop: eğitimde rastgele kırpma boyutu (None = tam 512). augment: yatay/dikey çevirme, 90° döndürme,
    bant başına ±gain_db kalibrasyon kayması. Uydudan tepeden bakış olduğu için yön augmentasyonları güvenli."""

    def __init__(self, root, ids, mean, std, crop=None, augment=False, gain_db=1.0, repeat=1):
        self.ids, self.crop, self.augment, self.repeat = list(ids), crop, augment, repeat
        self.gain = gain_db / np.asarray(std, np.float32)  # dB kaymasını z-skor birimine çevir
        self.x, self.y = [], []
        for c in self.ids:
            p = chip_paths(root, c)
            s1 = read_s1(p["S1Hand"])
            self.x.append(normalize(s1, mean, std))
            self.y.append(read_label(p["LabelHand"], s1))

    def __len__(self):
        return len(self.ids) * self.repeat

    def __getitem__(self, i):
        i %= len(self.ids)
        x, y = self.x[i], self.y[i]
        if self.crop:
            H, W = y.shape
            r0, c0 = random.randint(0, H - self.crop), random.randint(0, W - self.crop)
            x, y = x[:, r0:r0 + self.crop, c0:c0 + self.crop], y[r0:r0 + self.crop, c0:c0 + self.crop]
        if self.augment:
            k = random.randint(0, 3)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
            if random.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
            x = x + (np.random.uniform(-1, 1, (2, 1, 1)) * self.gain[:, None, None]).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y).astype(np.int64))
