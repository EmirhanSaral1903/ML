"""Ağsız birim testleri: eğim formülü, enlem düzeltmesi, eş-kayıt."""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geo import block_mean, find_shift, slope_deg


def test_plane_slope():
    y, x = np.mgrid[:20, :30].astype(float)
    s = slope_deg(x * 5 * np.tan(np.radians(12)), 5, 5)
    assert np.allclose(s[1:-1, 1:-1], 12)
    assert np.isnan(s[0]).all()


def test_latitude_correction():
    """Eqc'de 5 m görünen doğu-batı aralığı 60° enlemde yerde 2.5 m'dir."""
    y, x = np.mgrid[:20, :30].astype(float)
    k = np.cos(np.radians(60))
    z = x * 5 * k * np.tan(np.radians(20))
    assert np.allclose(slope_deg(z, 5 * k, 5)[1:-1, 1:-1], 20)
    assert slope_deg(z, 5, 5)[5, 5] < 11          # düzeltme yapılmazsa eğim yarıya yakın çıkar


def test_nan_propagates():
    z = np.zeros((10, 10)); z[5, 5] = np.nan
    s = slope_deg(z, 5, 5)
    assert np.isnan(s[4:7, 4:7]).all() and np.isfinite(s[2, 2])
    assert np.isnan(block_mean(np.where(np.arange(16).reshape(4, 4) == 3, np.nan, 1.0))).all()


def test_find_shift():
    rng = np.random.default_rng(0)
    big = gaussian_filter(rng.normal(size=(200, 220)), 3) * 300
    big += np.linspace(0, 500, 220)               # bölgesel eğiklik
    pad = 20
    for dr, dc in ((-7.0, 4.0), (12.3, -9.6)):
        mov = nd_shift(big, (-dr, -dc), order=3, mode="nearest")[pad:-pad, pad:-pad] + 40   # dikey ofset
        mov[:30, :30] = np.nan
        r, c, corr, edge = find_shift(big, mov, pad)
        assert abs(r - dr) < 0.2 and abs(c - dc) < 0.2 and corr > 0.95 and not edge


def test_shift_outside_range_is_flagged():
    rng = np.random.default_rng(1)
    big = gaussian_filter(rng.normal(size=(200, 200)), 6) * 300
    mov = nd_shift(big, (-14.0, 0), order=1, mode="nearest")[10:-10, 10:-10]
    r, c, corr, edge = find_shift(big, mov, 10)
    assert edge
