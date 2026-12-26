import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from size_recall import size_table


def scene(p_small, p_large, seed=0, n=4000):
    r = np.random.default_rng(0); d = r.choice([1.7, 2.0, 25.0], n); q = np.random.default_rng(seed).uniform(size=n)
    return pd.DataFrame(dict(diam_km=d, cx=r.uniform(0, 1000, n), cy=r.uniform(0, 1000, n),
                             detected=q < np.where(d < 10, p_small, p_large)))


def test_recall_per_bin_and_edges():
    g = scene(0.8, 0.2); t = size_table([g]).set_index("diam_km")
    assert t.craters.sum() == len(g) and t.craters["2–3"] == (g.diam_km == 2.0).sum()      # alt sınır aralığa dahil
    assert np.isclose(t.recall["≥20"], g.detected[g.diam_km > 20].mean())
    assert t.ci_low["≥20"] < t.recall["≥20"] < t.ci_high["≥20"] < t.ci_low["1.5–2"]


def test_runs_are_averaged():
    a, b = scene(1.0, 1.0), scene(0.0, 0.0); t = size_table([a, b]).set_index("diam_km")
    assert t.recall["1.5–2"] == 0.5 and (t.run_min["1.5–2"], t.run_max["1.5–2"]) == (0, 1)
