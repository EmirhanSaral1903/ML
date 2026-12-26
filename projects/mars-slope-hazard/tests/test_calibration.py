import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from calibration import bins, ece, isotonic, logit, platt

rng = np.random.default_rng(0)
P = rng.uniform(0.02, 0.98, 200_000)
Y = rng.uniform(size=P.size) < P


def test_ece_is_zero_only_for_honest_probabilities():
    assert ece(bins(Y, P)) < 0.01
    assert np.isclose(ece(bins(np.array([True, False, False, False]), np.full(4, 0.85))), 0.60)


def test_probability_one_falls_in_last_bin():
    b = bins(np.array([True, True]), np.array([1.0, 0.0]))
    assert b[0, -1] == 1 and b[0, 0] == 1 and b[0].sum() == 2


def test_corrections_repair_overconfidence():
    q = 1 / (1 + np.exp(-3 * logit(P)))                         # aşırı emin model
    before = ece(bins(Y, q)); assert before > 0.05
    for fit in (platt, isotonic):
        assert ece(bins(Y[1::2], fit(Y[::2], q[::2])(q[1::2]))) < 0.01
