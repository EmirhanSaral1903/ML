"""Yeni bir bölgede skor eşiğini düzeltmek için kaç etiketli krater yeter?

Sahne kare bloklara bölünür. k rastgele blok "etiketlenmiş" sayılır, F1'i en yükselten eşik orada seçilir ve
KALAN bloklarda ölçülür. Çok sayıda çekilişle tekrarlanır. Karşılaştırma aynı kalan bloklarda yapılır:
    fixed    eğitim bölgesinin validation eşiği (yeni etiket yok)
    oracle   kalan blokların kendisinde seçilen eşik (ulaşılamaz üst sınır)

Girdi, evaluate.py'nin çıktı klasörüdür (matches.csv, gt_matches.csv).

Örnek:
    python src/few_label_threshold.py --eval results/mc12/yolo_eval results/mc20/yolo_eval \
        --names MC-12 MC-20 --fixed 0.5924 --out reports/few_label
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def block_counts(folder, thresholds, n_side, size=None):
    """(blok, eşik) başına TP ve FP; blok başına katalog krateri."""
    p, g = pd.read_csv(Path(folder) / "matches.csv"), pd.read_csv(Path(folder) / "gt_matches.csv")
    # TP, tespitin değil katalog kraterinin bloğuna yazılır; böylece TP + FN = blok kraterleri
    hit = p.tp.to_numpy(bool); cx, cy = p.cx.to_numpy().copy(), p.cy.to_numpy().copy()
    cx[hit], cy[hit] = g.cx.to_numpy()[p.matched_gt[hit]], g.cy.to_numpy()[p.matched_gt[hit]]
    size = size or max(p[["cx", "cy"]].max().max(), g[["cx", "cy"]].max().max()) + 1
    b = lambda x, y: (np.clip(y, 0, size - 1) * n_side // size).astype(int) * n_side + (np.clip(x, 0, size - 1) * n_side // size).astype(int)
    pb, gb, n = b(cx, cy), b(g.cx.to_numpy(), g.cy.to_numpy()), n_side ** 2
    s = p.score.to_numpy()
    TP = np.stack([np.bincount(pb[hit & (s >= t)], minlength=n) for t in thresholds], 1)
    FP = np.stack([np.bincount(pb[~hit & (s >= t)], minlength=n) for t in thresholds], 1)
    return TP, FP, np.bincount(gb, minlength=n)


def f1(tp, fp, n):
    return 2 * tp / np.maximum(tp + fp + n, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", nargs="+", required=True); p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--fixed", type=float, required=True); p.add_argument("--out", required=True)
    p.add_argument("--n-side", type=int, default=8, help="Sahne n x n bloğa bölünür (8 -> ~111 km)")
    p.add_argument("--k", type=int, nargs="+", default=[1, 2, 4, 8, 16]); p.add_argument("--draws", type=int, default=2000)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    th = np.r_[GRID, a.fixed]; rows = []; rng = np.random.default_rng(0)
    for folder, name in zip(a.eval, a.names):
        TP, FP, N = block_counts(folder, th, a.n_side)
        for k in a.k:
            R = []
            for _ in range(a.draws):
                m = np.zeros(len(N), bool); m[rng.choice(len(N), k, replace=False)] = True
                c = f1(TP[m].sum(0), FP[m].sum(0), N[m].sum())[:-1]
                # eşitlikte ortadaki eşik: az etikette F1 eğrisi basamaklıdır
                i = int(np.median(np.flatnonzero(c >= c.max() - 1e-12)))
                r = f1(TP[~m].sum(0), FP[~m].sum(0), N[~m].sum())
                R.append((N[m].sum(), th[i], r[-1], r[i], r[:-1].max()))
            R = np.array(R)
            rows.append(dict(region=name, blocks=k, labeled_craters=int(np.median(R[:, 0])), threshold=np.median(R[:, 1]), fixed_f1=R[:, 2].mean(),
                             few_label_f1=R[:, 3].mean(), p10=np.quantile(R[:, 3], .1), p90=np.quantile(R[:, 3], .9),
                             oracle_f1=R[:, 4].mean(), share_better=(R[:, 3] > R[:, 2]).mean()))
    T = pd.DataFrame(rows).round(3); T.to_csv(out / "few_label_threshold.csv", index=False); print(T.to_string(index=False))

    fig, ax = plt.subplots(1, len(a.names), figsize=(5.2 * len(a.names), 4), dpi=150, sharey=True, squeeze=False)
    for q, name in zip(ax[0], a.names):
        t = T[T.region == name]; x = t.labeled_craters
        q.fill_between(x, t.p10, t.p90, color="#257de0", alpha=0.15, lw=0)
        q.plot(x, t.few_label_f1, "o-", color="#257de0", lw=2, ms=8, mec="white", label="threshold from a few labels")
        q.plot(x, t.fixed_f1, color="#8a8a8a", lw=2, label="threshold from the training region")
        q.plot(x, t.oracle_f1, color="#8a8a8a", lw=1.5, ls=":", label="best possible threshold")
        q.set_xscale("log"); q.set_xticks(x, x); q.minorticks_off(); q.set_xlabel("Labeled craters in the new region"); q.set_title(name, loc="left", fontsize=11)
        q.grid(color="#e6e6e6", lw=0.8); q.set_axisbelow(True)
        for e in ("top", "right"):
            q.spines[e].set_visible(False)
    ax[0, 0].set_ylabel("F1 on the rest of the region"); ax[0, 0].legend(frameon=False, loc="center right", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "few_label_threshold.png")


if __name__ == "__main__":
    main()
