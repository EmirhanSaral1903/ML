import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traverse import graph, ground_length, path


def test_route_goes_around_hazard_wall():
    haz = np.zeros((21, 21), bool); haz[:18, 10] = True          # altında geçit olan duvar
    v = np.ones_like(haz); s, g = 10 * 21 + 2, 10 * 21 + 18
    for h, crosses in ((haz, False), (np.zeros_like(haz), True)):
        _, p = dijkstra(graph(np.where(h, 50.0, 1.0), v, 10, 20), directed=False, indices=[s], return_predecessors=True)
        assert haz.ravel()[path(p[0], g)].any() == crosses


def test_ground_length_uses_latitude_scaling():
    assert ground_length(np.array([0, 1, 2]), 21, 10, 20) == 20 and ground_length(np.array([0, 21]), 21, 10, 20) == 20
    assert np.isclose(ground_length(np.array([0, 22]), 21, 10, 20), np.hypot(10, 20))
