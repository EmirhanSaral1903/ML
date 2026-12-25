import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import MSL_SOL_SECONDS, confusion, metrics_from_confusion, sol_group


def test_metrics_ignore_unlabeled_and_absent_classes():
    gt = np.array([[0, 0, 1, 1], [255, 255, 255, 255]], np.uint8); pred = np.array([[0, 1, 1, 1], [3, 3, 3, 3]], np.uint8)
    m = metrics_from_confusion(confusion(pred, gt))
    assert m["pixel_acc"] == 0.75
    assert np.isclose(m["iou"]["soil"], 1 / 2) and np.isclose(m["iou"]["bedrock"], 2 / 3)
    assert np.isclose(m["miou"], (1 / 2 + 2 / 3) / 2)             # etikette bulunmayan sınıflar ortalamaya girmez


def test_same_martian_day_stays_in_one_group():
    # Gerçek görüntülerde çekimler sol'ün 0.29-0.77 aralığında; grup sınırı (0.0) geceye düşüyor
    day = 5000 * MSL_SOL_SECONDS
    g = {sol_group(f"NLB_{int(day + f * MSL_SOL_SECONDS)}EDR_F0") for f in (0.29, 0.5, 0.77)}
    assert g == {5000}
    assert sol_group(f"NLB_{int(day + 1.3 * MSL_SOL_SECONDS)}EDR_F0") == 5001
