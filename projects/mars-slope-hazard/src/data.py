"""Saha dosyalarını okuma, öznitelikler, kat (fold) bölmesi ve metrikler."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import laplace, maximum_filter, uniform_filter
from sklearn.metrics import average_precision_score, precision_recall_curve

from geo import highpass, nan_gauss, slope_deg

KEEP = 16
FEATURES = ["slope", "slope_s1", "slope_s2", "slope_s4", "slope_max3", "slope_max7", "std3", "std7", "std15",
            "tpi4", "curv", "ortho", "ortho_hp", "ortho_std3", "ortho_std7"]
ORTHO = [f for f in FEATURES if f.startswith("ortho")]


def local_std(a, n):
    m = uniform_filter(a, n)
    return np.sqrt(np.maximum(uniform_filter(a * a, n) - m * m, 0))


class Site:
    """Bir saha: etiket (HiRISE'dan) + CTX'ten türetilmiş girdiler."""

    def __init__(self, path, thr=15, min_frac=0.1):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        self.name = self.meta["site"]
        self.valid = z["valid"]
        self.frac = z[f"frac{thr}"] / 16.0            # 20 m hücrede eğimi > thr olan 5 m alt hücre oranı
        self.y = self.frac >= min_frac
        dem, ortho = z["dem"].astype(float), z["ortho"].astype(float)
        ortho[ortho == 0] = np.nan
        res = self.meta["res"]
        dx = res * np.cos(np.radians(self.meta["lat"]))
        c = (slice(KEEP, -KEEP),) * 2
        dh = highpass(dem, 8.0)
        med = np.nanmedian(ortho); iqr = np.subtract(*np.nanpercentile(ortho, [75, 25])) + 1e-6
        o = np.clip((ortho - med) / iqr, -4, 4)
        fill = lambda a: np.nan_to_num(a, nan=0.0)
        slope = slope_deg(dem, dx, res)
        dh0, o0 = fill(dh), fill(o)
        smooth = {s: slope_deg(nan_gauss(dem, s), dx, res) for s in (1, 2, 4)}
        self.slope = fill(slope)[c]
        f = {"slope": slope, **{f"slope_s{s}": v for s, v in smooth.items()},
             "slope_max3": maximum_filter(fill(slope), 3), "slope_max7": maximum_filter(fill(slope), 7),
             "std3": local_std(dh0, 3), "std7": local_std(dh0, 7), "std15": local_std(dh0, 15),
             "tpi4": highpass(dem, 4.0), "curv": np.abs(laplace(fill(nan_gauss(dem, 1) - np.nanmean(dem)))),
             "ortho": o, "ortho_hp": highpass(o, 4.0), "ortho_std3": local_std(o0, 3), "ortho_std7": local_std(o0, 7)}
        self.f = np.stack([fill(f[k])[c] for k in FEATURES]).astype("float32")
        gy, gx = np.gradient(fill(nan_gauss(dem, 0.7) - np.nanmean(dem)), res, dx)
        self.img = np.stack([np.clip(dh0 / 20, -5, 5)[c], np.clip(gx * 4, -5, 5)[c], np.clip(gy * 4, -5, 5)[c],
                             self.slope / 15, o0[c], np.clip(fill(f["ortho_hp"])[c] * 2, -5, 5)]).astype("float32")
        self.img[:, ~self.valid] = 0


def load_sites(root, **kw) -> list[Site]:
    root = Path(root)
    names = pd.read_csv(root.parent / "sites.csv").site
    return [Site(root / f"{n}.npz", **kw) for n in names]


def folds(sites, k=5, n_val=6, seed=0):
    """Saha bazında k kat. Doğrulama sahaları eğitim tarafından ayrılır; test sahası hiçbir seçime girmez."""
    order = np.random.default_rng(seed).permutation(len(sites))
    parts = np.array_split(order, k)
    for i in range(k):
        rest = np.concatenate([parts[(i + 1 + j) % k] for j in range(k - 1)])
        yield i, rest[n_val:], rest[:n_val], parts[i]


def cat(sites, idx, preds):
    """Geçerli hücreleri tek vektörde birleştirir."""
    return (np.concatenate([sites[i].y[sites[i].valid] for i in idx]),
            np.concatenate([preds[i][sites[i].valid] for i in idx]))


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    return float(th[f1[:-1].argmax()])


def recall_threshold(y, p, target=0.95):
    """Tehlikenin `target` kadarını yakalayan en yüksek eşik."""
    return float(np.quantile(p[y], 1 - target))


def counts(y, p, t):
    h = p >= t
    return dict(tp=int((h & y).sum()), fp=int((h & ~y).sum()), fn=int((~h & y).sum()), tn=int((~h & ~y).sum()))


def prf(c):
    p, r = c["tp"] / max(c["tp"] + c["fp"], 1), c["tp"] / max(c["tp"] + c["fn"], 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def ap(y, p):
    return float(average_precision_score(y, p)) if 0 < y.sum() < y.size else float("nan")
