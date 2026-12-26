"""Tahmin edilen olasılıklar güvenilir mi? "%80 tehlikeli" denen hücrelerin gerçekten %80'i tehlikeli mi?

Test tahminleri havuzda ve saha bazında gerçekleşen oranla karşılaştırılır. Ağaçlar ayrıca katın 6 DOĞRULAMA
sahasında öğrenilen iki düzeltmeyle (Platt, izotonik) yeniden ölçülür; test sahası düzeltmeye girmez.
Eğim eşiği olasılık vermez; eğitim sahalarında olasılığa çevrilmiş hâli (traverse.py) karşılaştırma içindir.

Örnek:
    python src/calibration.py --data data/sites --runs runs/cv --out reports
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from data import FEATURES, cat, folds, load_sites
from report import INK, MUTED, style
from run_cv import fit_hgb
from traverse import slope_calibration

EDGES = np.linspace(0, 1, 11)
LABEL = {"slope": "CTX slope as probability", "hgb": "Boosted trees", "hgb_platt": "Boosted trees + Platt",
         "hgb_isotonic": "Boosted trees + isotonic", "unet": "U-Net"}
COL = {"slope": "#8a8a8a", "hgb": "#f47230", "unet": "#257de0"}


def bins(y, p):
    """Eşit genişlikte 10 aralık: hücre sayısı, olasılık toplamı, tehlikeli hücre sayısı."""
    i = np.clip(np.digitize(p, EDGES) - 1, 0, len(EDGES) - 2)
    return np.stack([np.bincount(i, w, len(EDGES) - 1) for w in (None, p, y.astype(float))])


def ece(b):
    """Beklenen kalibrasyon hatası: |ortalama tahmin - gerçekleşen oran|, hücre sayısıyla ağırlıklı."""
    return float(np.abs(b[1] - b[2]).sum() / b[0].sum())


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def platt(y, p):
    m = LogisticRegression().fit(logit(p)[:, None], y)
    return lambda q: m.predict_proba(logit(q)[:, None])[:, 1]


def isotonic(y, p):
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y).predict


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/sites"); p.add_argument("--runs", default="runs/cv")
    p.add_argument("--out", default="reports"); p.add_argument("--n-val", type=int, default=6)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--folds", type=int, nargs="+")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sites = load_sites(a.data); curve = slope_calibration(a.data, a.n_val); rows, B = [], {}

    def add(m, s, q):
        y = s.y[s.valid]; b = bins(y, q); B.setdefault(m, []).append(b)
        rows.append(dict(site=s.name, method=m, cells=y.size, hazard_share=y.mean(), predicted_share=q.mean(),
                         ece=ece(b), brier=np.mean((q - y) ** 2)))

    for k, tr, va, te in folds(sites, n_val=a.n_val):
        if a.folds and k not in a.folds:
            continue
        f = fit_hgb(sites, tr, list(range(len(FEATURES))), a.seed)
        yv, pv = cat(sites, va, {i: f(sites[i]) for i in va}); fix = dict(platt=platt(yv, pv), isotonic=isotonic(yv, pv))
        for i in te:
            s = sites[i]; q = f(s)[s.valid]
            old = np.load(Path(a.runs) / f"pred_hgb_s{a.seed}_{s.name}.npy")[s.valid]
            assert np.abs(old - q).max() < 2e-3, f"{s.name}: ağaçlar run_cv.py tahminlerini üretmiyor"
            add("slope", s, np.interp(s.slope[s.valid], *curve[s.name])); add("hgb", s, q)
            for n, g in fix.items():
                add(f"hgb_{n}", s, g(q))
            u = Path(a.runs) / f"pred_unet_s{a.seed}_{s.name}.npy"
            if u.exists():
                add("unet", s, np.load(u)[s.valid].astype(float))
        print(f"kat {k} bitti", flush=True)

    R = pd.DataFrame(rows); R["share_error"] = R.predicted_share - R.hazard_share
    R.round(4).to_csv(out / "calibration_per_site.csv", index=False)
    T = pd.DataFrame([dict(method=m, pooled_ece=ece(sum(B[m])), median_site_ece=g.ece.median(), worst_site_ece=g.ece.max(),
                           mean_site_brier=g.brier.mean(), median_abs_share_error=g.share_error.abs().median(),
                           sites_share_off_over_5pp=int((g.share_error.abs() > .05).sum()), sites=len(g))
                      for m, g in R.groupby("method", sort=False)]).round(4)
    T.to_csv(out / "calibration.csv", index=False); print(T.to_string(index=False))
    P = {m: sum(b) for m, b in B.items()}
    C = pd.DataFrame([dict(method=m, bin=f"{100 * lo:.0f}-{100 * hi:.0f}%", cells=int(n), mean_predicted=s / max(n, 1), observed=h / max(n, 1))
                      for m, b in P.items() for lo, hi, (n, s, h) in zip(EDGES, EDGES[1:], b.T)]).round(4)
    C.to_csv(out / "calibration_bins.csv", index=False); print("\n", C[C.method == "hgb"].to_string(index=False))

    # Eşleştirilmiş saha bootstrap'ı: negatif fark, düzeltmenin (ya da yöntemin) daha iyi olduğu anlamına gelir
    for col in ("brier", "ece"):
        Q = R.pivot(index="site", columns="method", values=col)
        I = np.random.default_rng(0).integers(0, len(Q), (10000, len(Q)))
        for m in [c for c in LABEL if c in Q and c != "hgb"]:
            e = (Q[m] - Q.hgb).to_numpy(); b = e[I].mean(1)
            print(f"{col} {m} - hgb: {e.mean():+.4f}, %95 GA [{np.quantile(b, .025):+.4f}, {np.quantile(b, .975):+.4f}], daha iyi {int((e < 0).sum())}/{len(e)}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.9), dpi=150)
    for x in ax:
        x.plot([0, 1], [0, 1], color="#b5b5b5", lw=1, ls="--", zorder=1); x.set_xlim(0, 1); x.set_ylim(0, 1); x.set_aspect("equal"); style(x)
    for m in [m for m in COL if m in P]:
        n, s, h = P[m][:, P[m][0] > 0]
        ax[0].plot(s / n, h / n, "-o", color=COL[m], lw=2, ms=6, mec="white", mew=1, label=LABEL[m], zorder=3)
    ax[0].legend(frameon=False, loc="upper left")
    ax[0].set_xlabel("Predicted probability", color=INK); ax[0].set_ylabel("Observed hazardous share", color=INK)
    ax[0].set_title("All test sites pooled", loc="left", color=INK, fontsize=11)
    g = R[R.method == "hgb"]
    ax[1].scatter(g.predicted_share, g.hazard_share, s=44, color=COL["hgb"], ec="white", lw=1, zorder=3)
    ax[1].set_xlabel("Predicted hazardous share of the site", color=INK); ax[1].set_ylabel("Actual hazardous share", color=INK)
    ax[1].set_title("Boosted trees, one point per site", loc="left", color=INK, fontsize=11)
    ax[1].text(0.97, 0.04, "dashed: perfect calibration", ha="right", color=MUTED, fontsize=9, transform=ax[1].transAxes)
    fig.tight_layout(); fig.savefig(out / "calibration.png"); plt.close(fig)


if __name__ == "__main__":
    main()
