"""Hangi boydaki kraterler kaçıyor? Recall'ı katalog çapına göre aralıklara böler.

Her düzen bir ya da birden çok koşudan (tohum) oluşur; recall koşuların ortalamasıdır. Güven aralığı için
kraterler değil ~111 km'lik bloklar yeniden örneklenir (bootstrap_ci.py ile aynı bloklar).

Örnek:
    python src/size_recall.py --out reports/size --setups \\
        "Hough=results/mc12/hough_eval" "YOLO, one region=results/seeds/mc22_42/mc12,results/seeds/mc22_0/mc12"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EDGES = [1.5, 2, 3, 5, 10, 20, np.inf]
COLORS = ["#8a8a8a", "#257de0", "#f47230"]
INK, MUTED = "#191919", "#666666"


def names(edges):
    return [f"{a:g}–{b:g}" if np.isfinite(b) else f"≥{a:g}" for a, b in zip(edges, edges[1:])]


def size_table(runs, edges=EDGES, n_side=8, draws=5000, seed=0):
    """runs: aynı katalogla değerlendirilmiş gt_matches tabloları. Çap aralığı başına recall ve %95 GA."""
    g = runs[0]
    assert all(np.allclose(g.diam_km, r.diam_km) for r in runs), "koşular aynı katalogla değerlendirilmeli"
    hit = np.mean([r.detected.to_numpy(float) for r in runs], axis=0)
    size = g[["cx", "cy"]].max().max() + 1
    block = (g.cy * n_side // size).astype(int).to_numpy() * n_side + (g.cx * n_side // size).astype(int).to_numpy()
    k = np.digitize(g.diam_km, edges) - 1; m = len(edges) - 1
    N, H = (np.stack([np.bincount(block[k == i], w[k == i], n_side ** 2) for i in range(m)], 1) for w in (np.ones(len(g)), hit))
    use = np.flatnonzero(N.sum(1)); I = np.random.default_rng(seed).choice(use, (draws, len(use)))
    with np.errstate(invalid="ignore"):
        B = H[I].sum(1) / N[I].sum(1)
    each = np.array([[r.detected[k == i].mean() for i in range(m)] for r in runs])
    return pd.DataFrame(dict(diam_km=names(edges), craters=N.sum(0).astype(int), recall=H.sum(0) / np.maximum(N.sum(0), 1),
                             ci_low=np.nanquantile(B, .025, 0), ci_high=np.nanquantile(B, .975, 0),
                             run_min=each.min(0), run_max=each.max(0)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setups", nargs="+", required=True, help="ad=klasör1,klasör2  (evaluate.py çıktı klasörleri)")
    p.add_argument("--out", required=True)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); T = []
    for q in a.setups:
        name, dirs = q.split("=")
        T.append(size_table([pd.read_csv(Path(d) / "gt_matches.csv") for d in dirs.split(",")]).assign(setup=name))
    d = pd.concat(T)[["setup", *T[0].columns[:-1]]]
    d.round(3).to_csv(out / "recall_by_size.csv", index=False); print(d.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150); x = np.arange(len(T[0]))
    for i, (t, c) in enumerate(zip(T, COLORS)):
        s = (i - (len(T) - 1) / 2) * 0.12
        ax.vlines(x + s, t.ci_low, t.ci_high, color=c, lw=2, alpha=0.45)
        ax.plot(x + s, t.recall, "-o", color=c, lw=2, ms=7, mec="white", mew=1.2, label=t.setup.iloc[0])
    ax.set_xticks(x, [f"{n}\nn = {k:,}" for n, k in zip(T[0].diam_km, T[0].craters)])
    ax.set_xlabel("Catalog diameter (km)", color=INK); ax.set_ylabel("Share of craters found", color=INK)
    ax.set_ylim(0, 1); ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=3); fig.tight_layout(); fig.savefig(out / "recall_by_size.png"); plt.close(fig)


if __name__ == "__main__":
    main()
