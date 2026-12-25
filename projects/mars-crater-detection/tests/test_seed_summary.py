import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from seed_summary import summarize  # noqa: E402


def test_mean_and_worst_case_difference():
    f1 = dict(mc22=[0.5, 0.6, 0.7], mixed=[0.65, 0.75, 0.85])
    d = pd.DataFrame([dict(test="mc12", setup=s, seed=i, f1=v, ap=v) for s, x in f1.items() for i, v in enumerate(x)])
    r = summarize(d).query("metric == 'f1'").iloc[0]
    assert r["diff"] == pytest.approx(0.15) and r.mc22_std == pytest.approx(0.1)
    assert r.worst_case_diff == pytest.approx(-0.05)     # aralıklar örtüşüyorsa negatif olmalı
