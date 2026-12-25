"""Daha çok saha işe yarar mı? Ağaç modeli artan sayıda eğitim sahasıyla eğitilir; test sahaları hep aynıdır.

Örnek:
    python src/learning_curve.py --data data/sites --out reports
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import FEATURES, ap, folds, load_sites
from report import INK, MUTED, style
from run_cv import fit_hgb


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/sites"); p.add_argument("--out", default="reports")
    p.add_argument("--sizes", type=int, nargs="+", default=[2, 4, 8, 16, 32]); p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--n-val", type=int, default=6); p.add_argument("--folds", type=int, nargs="+")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sites = load_sites(a.data); cols = list(range(len(FEATURES))); rows = []
    A = lambda i, q: ap(sites[i].y[sites[i].valid], q[sites[i].valid])
    for k, tr, _, te in folds(sites, n_val=a.n_val):
        if a.folds and k not in a.folds:
            continue
        rows += [dict(train_sites=0, repeat=0, site=sites[i].name, ap=A(i, sites[i].slope)) for i in te]
        for n in a.sizes:
            for r in range(a.repeats if n < len(tr) else 1):      # bütün sahalar kullanılınca tek olası alt küme var
                sub = np.random.default_rng(100 * k + r).permutation(tr)[:n]       # iç içe alt kümeler
                f = fit_hgb(sites, sub, cols, r)
                rows += [dict(train_sites=min(n, len(tr)), repeat=r, site=sites[i].name, ap=A(i, f(sites[i]))) for i in te]
        print(f"kat {k} bitti", flush=True)
    d = pd.DataFrame(rows); S = d.groupby(["train_sites", "site"]).ap.mean().unstack(0)
    e = S.sub(S[0], axis=0); I = np.random.default_rng(0).integers(0, len(S), (10000, len(S)))
    T = pd.DataFrame([dict(train_sites=n, mean_ap=S[n].mean(), gain_over_slope=e[n].mean(), ci_low=np.quantile(e[n].to_numpy()[I].mean(1), .025),
                           ci_high=np.quantile(e[n].to_numpy()[I].mean(1), .975), sites_better=int((e[n] > 0).sum())) for n in S.columns if n])
    T.round(4).to_csv(out / "learning_curve.csv", index=False); print(T.round(3).to_string(index=False))
    n = S.columns[S.columns > 0]
    if len(n) > 1:                                                 # son iki boyut arasındaki eşleştirilmiş fark: eğri düzleşti mi?
        x = (S[n[-1]] - S[n[-2]]).to_numpy(); b = np.quantile(x[I].mean(1), [.025, .975])
        print(f"{n[-2]} -> {n[-1]} saha: {x.mean():+.4f} [{b[0]:+.4f}, {b[1]:+.4f}]")

    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=150)
    ax.fill_between(T.train_sites, T.ci_low, T.ci_high, color="#f47230", alpha=0.15, lw=0)
    ax.plot(T.train_sites, T.gain_over_slope, "o-", color="#f47230", lw=2, ms=8, mec="white"); ax.axhline(0, color=MUTED, lw=1)
    ax.set_xscale("log"); ax.set_xticks(T.train_sites, T.train_sites); ax.minorticks_off()
    ax.set_xlabel("Training sites", color=INK); ax.set_ylabel("AP gain over the CTX slope", color=INK); style(ax)
    ax.set_title("Boosted trees, mean over the same test sites (95% CI)", loc="left", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(out / "learning_curve.png")


if __name__ == "__main__":
    main()
