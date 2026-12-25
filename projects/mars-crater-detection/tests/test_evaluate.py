"""Eşleştirme ve çok ölçekli birleştirme birim testleri."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import match, match_ignore
from infer_multiscale import merge

R = 3396190.0


def df(rows, **k):
    return pd.DataFrame(rows, columns=["lon", "lat", "diam_km"]).assign(**k)


def test_boundary_ignore():
    # 1.4 km katalog / 1.6 km tespit: strict'te FP; 1.6 km katalog / 1.45 km tespit: strict'te FN
    gt = df([(10, 0, 1.4), (11, 0, 1.6), (12, 0, 5.0), (13, 0, 8.0)])
    pr = df([(10, 0, 1.6), (11, 0, 1.45), (12, 0, 5.1), (14, 0, 3.0), (15, 0, 1.2)], score=[.9, .8, .7, .6, .5])
    p, g, m = match_ignore(pr, gt, 1.5, .25, .25, R)
    assert len(g) == 3 and (m >= 0).sum() == 2 and (m < 0).sum() == 1      # TP: 1.6 ve 5.0; FP: yalnızca 14°
    assert np.allclose(g.diam_km.to_numpy()[m[m >= 0]], [1.6, 5.0])
    s = match(pr[pr.diam_km >= 1.5], gt[gt.diam_km >= 1.5].reset_index(drop=True), .25, .25, R)
    assert (s >= 0).sum() == 1 and (s < 0).sum() == 2


def test_each_crater_matched_once():
    gt = df([(10, 0, 4.0)]); pr = df([(10, 0, 4.0), (10, 0, 4.1)], score=[.5, .9])
    assert match(pr, gt, .25, .25, R).tolist() == [-1, 0]


def test_merge_scales_and_deduplicates():
    box = lambda x, y, n: dict(x1=x - n / 2, y1=y - n / 2, x2=x + n / 2, y2=y + n / 2, cx=x, cy=y)
    f = pd.DataFrame([dict(box(1000, 1000, 120), score=.6, diam_km=12.0), dict(box(300, 300, 20), score=.5, diam_km=2.0)])
    c = pd.DataFrame([dict(box(250, 250, 30), score=.8, diam_km=12.0),      # aynı krater, 4 kat küçük
                      dict(box(600, 600, 75), score=.7, diam_km=30.0), dict(box(75, 75, 5), score=.9, diam_km=2.0)])
    d = merge(f, c, 4, 10.0)
    assert sorted(d.diam_km) == [2.0, 12.0, 30.0]
    assert d[d.diam_km == 12].score.item() == .8 and d[d.diam_km == 30].cx.item() == 2400
