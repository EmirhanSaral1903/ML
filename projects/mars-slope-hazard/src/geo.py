"""Eğim, eş-kayıt (co-registration) ve ızgara yardımcıları. Ağ erişimi gerektirmez."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

FINE = 4          # bir CTX hücresi (~20 m) = 4x4 ince hücre (~5 m)


def slope_deg(z: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Horn (1981) 3x3 eğimi, derece. Komşusu eksik hücre NaN olur.

    dx ve dy YERDEKİ metre cinsinden hücre boyutudur. Eşdikdörtgen (eqc, lat_ts=0) izdüşümde
    doğu-batı piksel aralığı yerde cos(enlem) kadar kısalır; çağıran bunu uygulamalıdır.
    """
    p = np.pad(z.astype(float), 1, constant_values=np.nan)
    a, b, c = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    d, f = p[1:-1, :-2], p[1:-1, 2:]
    g, h, i = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    gx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * dx)
    gy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * dy)
    s = np.degrees(np.arctan(np.hypot(gx, gy)))
    s[~np.isfinite(z)] = np.nan
    return s


def block_mean(a: np.ndarray, f: int = FINE) -> np.ndarray:
    """f x f blok ortalaması; blokta tek bir eksik hücre varsa sonuç NaN."""
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3))


def nan_gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    m = np.isfinite(a)
    num, den = gaussian_filter(np.where(m, a, 0.0), sigma), gaussian_filter(m.astype(float), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(m & (den > 1e-3), num / den, np.nan)


def highpass(a: np.ndarray, sigma: float) -> np.ndarray:
    return a - nan_gauss(a, sigma)


def find_shift(ref: np.ndarray, mov: np.ndarray, pad: int, sigma: float = 15.0):
    """`mov`u `ref` üzerinde gezdirip yükseklik farkının std'sini en küçük yapan kaymayı bulur.

    ref, mov'un her yanından `pad` hücre daha geniştir. Dönen (satır, sütun) kayması hücre
    cinsindendir (kesirli): mov[r, c] <-> ref[r + pad + dr, c + pad + dc]. Uzun dalga boylu
    farklar (dikey ofset, eğiklik) aramadan önce yüksek geçiren süzgeçle atılır.
    Ayrıca en iyi kaymadaki korelasyon ve minimumun arama sınırında olup olmadığı döner.
    """
    r, m = highpass(ref, sigma), highpass(mov, sigma)
    h, w = m.shape
    n = 2 * pad + 1
    assert r.shape == (h + 2 * pad, w + 2 * pad)
    mr, mm = np.isfinite(r).astype(float), np.isfinite(m).astype(float)
    r0, m0 = np.nan_to_num(r), np.nan_to_num(m)

    def xc(a, b):                       # her kaymada sum(a[kaydırılmış] * b)
        return fftconvolve(a, b[::-1, ::-1], mode="valid")

    cnt = xc(mr, mm)
    ok = cnt > 0.5 * mm.sum()
    if not ok.any():
        return 0.0, 0.0, 0.0, True
    c1 = np.maximum(cnt, 1)
    d1 = (xc(mr, m0) - xc(r0, mm)) / c1
    d2 = (xc(mr, m0 ** 2) - 2 * xc(r0, m0) + xc(r0 ** 2, mm)) / c1
    cost = np.where(ok, d2 - d1 ** 2, np.nan)       # farkın varyansı
    i, j = np.unravel_index(np.nanargmin(cost), cost.shape)
    edge = i in (0, n - 1) or j in (0, n - 1)

    def sub(cm, c0, cp):
        k = cm - 2 * c0 + cp
        return 0.0 if not np.isfinite(k) or k <= 0 else float(np.clip(0.5 * (cm - cp) / k, -0.5, 0.5))

    di = 0.0 if edge else sub(cost[i - 1, j], cost[i, j], cost[i + 1, j])
    dj = 0.0 if edge else sub(cost[i, j - 1], cost[i, j], cost[i, j + 1])
    q = r[i:i + h, j:j + w]
    ok = np.isfinite(m) & np.isfinite(q)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        corr = float(np.corrcoef(m[ok], q[ok])[0, 1])
    return i - pad + di, j - pad + dj, corr, bool(edge)
