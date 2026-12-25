import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline_trees import features
from common import EVENTS, counts, norm_stats, normalize, protocol_split, scores
from evaluate import otsu, tune_band_threshold


@pytest.fixture
def chips():
    r = [dict(chip_id=f"{e}_{i}", event=e, split="bolivia" if e == "Bolivia" else ("train", "train", "valid", "test")[i])
         for e in EVENTS for i in range(4)]
    return pd.DataFrame(r)


def test_held_out_event_never_leaks(chips):
    for e in EVENTS:
        s = protocol_split(chips, f"loeo:{e}")
        assert all(c.startswith(e + "_") for c in s["test"]) and len(s["test"]) == 4
        assert not any(c.startswith(e + "_") for c in s["train"] + s["val"])
        assert not set(s["train"]) & set(s["val"])


def test_official_sets_are_disjoint(chips):
    s = protocol_split(chips, "official"); a = sum(s.values(), [])
    assert len(a) == len(set(a)) == len(chips)


def test_scores_skip_nodata():
    c = counts(np.array([1, 1, 0, 0, 1]), np.array([1, 0, 1, 0, 255]))
    assert c.tolist() == [1, 1, 1, 1] and np.isclose(scores(c)["iou"], 1 / 3)
    assert scores([0, 0, 0, 5])["iou"] is None                     # su yok, tahmin yok: IoU tanımsız


def test_thresholds_separate_two_populations():
    rng = np.random.default_rng(0); w, l = rng.normal(-25, 1, 5000), rng.normal(-12, 1, 5000)
    assert -22 < otsu(np.r_[w, l]) < -15
    s1 = np.stack([np.r_[w, l]] * 2)[:, None]; y = np.r_[np.ones(5000), np.zeros(5000)].astype("uint8")[None]

    class C:
        def get(self, _):
            return dict(s1=s1, y=y)
    assert -22 < tune_band_threshold(C(), ["x"], 1) < -15


def test_nan_pixels_do_not_spread():
    x = np.full((2, 64, 64), -15.0, "float32"); x[:, :8, :8] = np.nan
    assert np.isfinite(normalize(x, [-10, -17], [4, 5])).all()
    f = features(x); assert f.shape == (14, 64, 64) and np.isfinite(f).all()
    assert np.allclose(f[2:6], -15, atol=1e-3)                     # sabit görüntüde yerel ortalama da sabit


def test_norm_stats_exclude_held_out_event():
    x = {"India": np.array([[-10.0, -12.0], [-17.0, -19.0]]), "USA": np.array([[-5.0, -7.0, -9.0], [-15.0, -14.0, -13.0]])}
    sums = {e: [v.shape[1], *v.sum(1), *(v ** 2).sum(1)] for e, v in x.items()}
    a = np.concatenate(list(x.values()), 1)
    st = dict(mean=a.mean(1).tolist(), std=a.std(1).tolist(), train_sums=sums)
    m, s = norm_stats(st, "loeo:India")
    assert np.allclose(m, x["USA"].mean(1)) and np.allclose(s, x["USA"].std(1))
    assert norm_stats(st, "official") == (st["mean"], st["std"]) == norm_stats(st, "loeo:Bolivia")   # Bolivia train'de yok
    with pytest.raises(KeyError):
        norm_stats(dict(mean=st["mean"], std=st["std"]), "loeo:India")
