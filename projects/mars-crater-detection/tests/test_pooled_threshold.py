import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pooled_threshold import pooled_threshold  # noqa: E402


def _region(path, scores, tp, n_gt):
    path.mkdir()
    pd.DataFrame(dict(score=scores, tp=tp)).to_csv(path / "matches.csv", index=False)
    (path / "report.json").write_text(json.dumps(dict(n_gt=n_gt)))
    return path


def test_pools_regions_before_choosing(tmp_path):
    a = _region(tmp_path / "a", [0.9, 0.8, 0.2], [True, True, False], 2)
    b = _region(tmp_path / "b", [0.5, 0.4, 0.1], [True, True, False], 2)
    assert pooled_threshold([a]) == 0.8                 # tek bölgede eşik yüksek kalır
    assert pooled_threshold([a, b]) == 0.4              # ikinci bölge eşiği aşağı çeker
