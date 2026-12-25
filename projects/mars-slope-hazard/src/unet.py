"""Küçük U-Net (sıfırdan, CPU'da eğitilebilir)."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import ap, cat


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, c_in=6, w=16):
        super().__init__()
        self.d = nn.ModuleList([block(c_in, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 4 * w)])
        self.u = nn.ModuleList([block(8 * w, 2 * w), block(4 * w, w), block(2 * w, w)])
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        s = []
        for i, d in enumerate(self.d):
            x = d(F.max_pool2d(x, 2) if i else x); s.append(x)
        for u, k in zip(self.u, s[-2::-1]):
            x = u(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), k], 1))
        return self.out(x)[:, 0]


def predict(net, site):
    h, w = site.y.shape
    x = np.pad(site.img, ((0, 0), (0, -h % 8), (0, -w % 8)))
    net.eval()
    with torch.inference_mode():
        return torch.sigmoid(net(torch.from_numpy(x)[None]))[0, :h, :w].numpy()


def train_unet(sites, tr, va, seed=0, steps=1200, batch=16, size=96, lr=2e-3, eval_every=200, log=print):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = UNet(sites[0].img.shape[0]); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    pad = {i: np.maximum(0, size - np.array(sites[i].y.shape)) for i in tr}
    best, state, t0 = -1, None, time.time()
    for k in range(1, steps + 1):
        X, Y, M = [], [], []
        while len(X) < batch:
            i = rng.choice(tr); s = sites[i]; (ph, pw) = pad[i]
            h, w = s.y.shape
            r, c = rng.integers(0, h + ph - size + 1), rng.integers(0, w + pw - size + 1)
            a = lambda z: z[..., r:r + size, c:c + size]
            m = a(s.valid)
            if m.mean() < 0.3:
                continue
            P = lambda z: np.pad(a(z), [(0, 0)] * (z.ndim - 2) + [(0, size - m.shape[0]), (0, size - m.shape[1])])
            X.append(P(s.img)); Y.append(P(s.y)); M.append(P(s.valid))
        # Ayna/döndürme yok: ortofotodaki gölge yönü ve gx/gy işaretleri anlam taşıyor
        x, y, m = torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y)).float(), torch.from_numpy(np.stack(M)).float()
        net.train()
        loss = (F.binary_cross_entropy_with_logits(net(x), y, reduction="none") * m).sum() / m.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if k % eval_every == 0 or k == steps:
            v = ap(*cat(sites, va, {i: predict(net, sites[i]) for i in va}))
            log(f"  adım {k} kayıp {loss.item():.3f} val AP {v:.3f} ({time.time() - t0:.0f} s)")
            if v > best:
                best, state = v, {a: b.clone() for a, b in net.state_dict().items()}
    net.load_state_dict(state)
    return net
