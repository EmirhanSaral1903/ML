import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"


def test_interval_contains_estimate_and_better_method_wins(tmp_path):
    rng = np.random.default_rng(0); n = 400; xy = rng.uniform(0, 4444, (n, 2))
    for name, hit in (("a", 0.8), ("b", 0.4)):
        d = tmp_path / name; d.mkdir(); k = np.flatnonzero(rng.random(n) < hit)
        pd.DataFrame(dict(cx=xy[:, 0], cy=xy[:, 1])).to_csv(d / "gt_matches.csv", index=False)
        pd.DataFrame(dict(cx=xy[k, 0], cy=xy[k, 1], tp=True, score=0.9, matched_gt=k)).to_csv(d / "matches.csv", index=False)
        (d / "report.json").write_text(json.dumps(dict(score_threshold=0.5)))
    subprocess.run([sys.executable, SRC / "bootstrap_ci.py", "--pairs", f"t={tmp_path / 'a'},{tmp_path / 'b'}", "--draws", "500",
                    "--out", tmp_path / "ci.csv"], check=True)
    r = pd.read_csv(tmp_path / "ci.csv").iloc[0]
    assert r.blocks == 16 and r.craters == n
    assert r.a_low < r.f1_a < r.a_high and r.diff_low > 0
