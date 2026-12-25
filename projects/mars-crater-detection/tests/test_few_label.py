import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from few_label_threshold import block_counts


def test_block_counts_sum_to_scene_totals(tmp_path):
    pd.DataFrame(dict(cx=[90, 110, 300], cy=[50, 50, 300], tp=[True, True, False], score=[0.9, 0.4, 0.8],
                      matched_gt=[0, 1, -1])).to_csv(tmp_path / "matches.csv", index=False)
    # 0. krater 2x2 blokların sınırının öte yanında: tespit solda, katalog sağda
    pd.DataFrame(dict(cx=[210, 110, 399], cy=[50, 50, 399])).to_csv(tmp_path / "gt_matches.csv", index=False)
    TP, FP, N = block_counts(tmp_path, [0.3, 0.5], 2)
    assert N.tolist() == [1, 1, 0, 1] and TP.sum(0).tolist() == [2, 1] and FP.sum(0).tolist() == [1, 1]
    assert (TP <= N[:, None]).all()
    assert TP[1].tolist() == [1, 1]          # TP, kraterin bulunduğu bloğa yazılır
