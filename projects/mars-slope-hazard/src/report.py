"""run_cv.py çıktılarını toplar: yöntem tablosu, saha bazında karşılaştırma, bootstrap, haritalar.

Örnek:
    python src/report.py --data data/sites --runs runs/cv --out reports --maps 4
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, ListedColormap

from data import KEEP, load_sites, prf

NAMES = {"slope": "CTX slope threshold", "hgb_dem": "Boosted trees, DEM only", "hgb": "Boosted trees, DEM + image",
         "unet": "U-Net"}
COL = {"slope": "#8a8a8a", "hgb": "#f47230", "unet": "#257de0"}
INK, MUTED = "#191919", "#666666"


def load(runs):
    """{yöntem: {tohum: {saha: kayıt}}}"""
    d = defaultdict(lambda: defaultdict(dict))
    for f in sorted(Path(runs).glob("*_s*_f*.json")):
        r = json.loads(f.read_text())
        d[r["method"]][r["seed"]].update(r["sites"])
    return d


def pooled(sites, key):
    c = {k: sum(s[key][k] for s in sites) for k in ("tp", "fp", "fn", "tn")}
    p, r, f = prf(c)
    return dict(precision=p, recall=r, f1=f, safe_kept=c["tn"] / max(c["tn"] + c["fp"], 1))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, length=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/sites"); p.add_argument("--runs", default="runs/cv")
    p.add_argument("--out", default="reports"); p.add_argument("--maps", type=int, default=4)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = load(a.runs)
    methods = [m for m in NAMES if m in d]
    names = sorted(set.intersection(*[set(s) for m in methods for s in d[m].values()]))

    # 1) Havuzlanmış tablo; birden çok tohum varsa ortalama ve aralık
    rows = []
    for m in methods:
        for key, lab in (("c_fixed", "fixed 15°"), ("c_f1", "max F1 on validation"), ("c_r95", "95% recall on validation")):
            R = [pooled([s[n] for n in names], key) for s in d[m].values() if key in next(iter(s.values()))]
            if R:
                rows.append(dict(method=m, operating_point=lab, seeds=len(R),
                                 **{k: round(np.mean([r[k] for r in R]), 3) for k in R[0]},
                                 f1_range="–".join(f"{f([r['f1'] for r in R]):.3f}" for f in (min, max)),
                                 ap_range="–".join(f"{f(np.mean([s[n]['ap'] for n in names]) for s in d[m].values()):.3f}" for f in (min, max))))
    T = pd.DataFrame(rows); T.to_csv(out / "pooled.csv", index=False)
    print(T.to_string(index=False))

    # 2) Saha bazında AP (tohum ortalaması)
    S = pd.DataFrame({m: [np.mean([s[n]["ap"] for s in d[m].values()]) for n in names] for m in methods}, index=names)
    F = pd.DataFrame({f"f1_{m}": [np.mean([prf(s[n]["c_f1"])[2] for s in d[m].values()]) for n in names] for m in methods}, index=names)
    S.insert(0, "hazard_share", [d[methods[0]][min(d[methods[0]])][n]["prev"] for n in names])
    pd.concat([S, F], axis=1).round(4).rename_axis("site").to_csv(out / "per_site.csv")
    print("\nSaha bazında medyan / ortalama AP\n", S[methods].agg(["median", "mean"]).round(3).to_string())

    # 3) Eşleştirilmiş bootstrap: örnekleme birimi hücre değil saha (komşu hücreler bağımsız değil)
    rng = np.random.default_rng(0); I = rng.integers(0, len(names), (10000, len(names))); B = []
    pairs = [(x, y) for x, y in (("hgb_dem", "slope"), ("hgb", "slope"), ("hgb", "hgb_dem"), ("unet", "slope"), ("unet", "hgb"))
             if x in methods and y in methods]
    for x, y in pairs:
        e = (S[x] - S[y]).to_numpy(); b = np.nanmean(e[I], 1)
        B.append(dict(a=x, b=y, mean_ap_diff=round(np.nanmean(e), 4), ci_low=round(np.quantile(b, .025), 4),
                      ci_high=round(np.quantile(b, .975), 4), sites_better=int((e > 0).sum()), sites=len(e)))
    B = pd.DataFrame(B); B.to_csv(out / "bootstrap.csv", index=False); print("\n", B.to_string(index=False))

    # 4) Şekil: saha bazında AP, tehlike oranına göre sıralı
    O = S.sort_values("hazard_share"); show = [m for m in COL if m in methods]
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150); x = np.arange(len(O))
    lo, hi = O[show].min(axis=1), O[show].max(axis=1)
    ax.vlines(x, lo, hi, color="#d5d5d5", lw=2, zorder=1)
    for m in show:
        ax.scatter(x, O[m], s=44, color=COL[m], ec="white", lw=1.2, label=NAMES[m], zorder=3)
    k = np.unique(np.linspace(0, len(O) - 1, min(9, len(O))).round().astype(int))
    ax.set_xticks(k, [f"{100 * O.hazard_share.iloc[i]:.0f}%" for i in k])
    ax.set_xlabel("Test sites, sorted by share of hazardous cells", color=INK); ax.set_ylabel("Average precision", color=INK)
    ax.set_ylim(0, 1.02); style(ax); ax.legend(frameon=False, loc="lower right")
    ax.set_title("Every site tested once by a model that never saw it", loc="left", color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(out / "per_site_ap.png"); plt.close(fig)

    # 5) Haritalar: en iyi yöntemin eğim eşiğine göre en çok kazandığı ve kaybettiği (ya da en az kazandığı) sahalar
    best = S[[m for m in methods if m != "slope"]].mean().idxmax()
    gain = (F[f"f1_{best}"] - F["f1_slope"]).sort_values()
    pick = [*gain.index[::-1][:a.maps - a.maps // 2], *gain.index[:a.maps // 2]]
    seed = min(d[best]); sites = {s.name: s for s in load_sites(a.data) if s.name in pick}
    th = {}
    for f in Path(a.runs).glob("*_f*.json"):
        r = json.loads(f.read_text())
        for n in r["sites"]:
            th[r["method"], r["seed"], n] = r["thresholds"]["f1"]
    fig, ax = plt.subplots(len(pick), 4, figsize=(11, 2.9 * len(pick)), dpi=130, squeeze=False)
    cm = ListedColormap(["#f1f1f1", "#257de0", "#f47230", "#191919"])
    for i, n in enumerate(pick):
        s = sites[n]; ys, xs = np.where(s.valid)
        r0 = int(np.clip(np.median(ys) - 120, 0, max(0, s.y.shape[0] - 240))); w = (slice(r0, r0 + 240), slice(None, 240))
        z = np.load(Path(a.data) / f"{n}.npz"); dem = z["dem"].astype(float)[KEEP:-KEEP, KEEP:-KEEP]
        dem = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
        ax[i, 0].imshow(LightSource(315, 35).hillshade(dem, dx=s.meta["res"], dy=s.meta["res"])[w], cmap="gray", vmin=0, vmax=1)
        ax[i, 1].imshow(np.where(s.valid, s.frac, np.nan)[w], cmap="Blues", vmin=0, vmax=1)
        for j, m in ((2, "slope"), (3, best)):
            q = s.slope if m == "slope" else np.load(Path(a.runs) / f"pred_{m}_s{seed}_{n}.npy")
            h = q >= th[m, seed if m != "slope" else min(d["slope"]), n]
            c = np.where(s.y & h, 1, np.where(~s.y & h, 2, np.where(s.y & ~h, 3, 0))).astype(float)
            ax[i, j].imshow(np.where(s.valid, c, np.nan)[w], cmap=cm, vmin=-0.5, vmax=3.5, interpolation="nearest")
            ax[i, j].set_xlabel(f"F1 {F.loc[n, 'f1_' + m]:.2f}", color=INK)
        ax[i, 0].set_ylabel(f"{s.meta['lat']:.0f}°, {s.meta['lon']:.0f}°E", color=INK)
        for q in ax[i]:
            q.set_xticks([]); q.set_yticks([])
    for q, t in zip(ax[0], ("CTX DEM (input)", "HiRISE hazard fraction (label)", NAMES["slope"], NAMES[best])):
        q.set_title(t, fontsize=9, color=INK)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in cm.colors[1:]], ["hit", "false alarm", "missed hazard"],
               loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out / "maps.png"); plt.close(fig)

    # 6) Hangi tehlikeler kaçıyor: hücredeki dik alan oranına göre recall (en yüksek F1 eşiği)
    b = np.array([0.1, 0.25, 0.5, 0.75, 1.01]); R = {m: np.zeros((len(b) - 1, 2)) for m in ("slope", best)}
    for s in load_sites(a.data):
        if s.name in names:
            for m in R:
                q = s.slope if m == "slope" else np.load(Path(a.runs) / f"pred_{m}_s{seed}_{s.name}.npy")
                h = q >= th[m, seed if m != "slope" else min(d["slope"]), s.name]
                for i in range(len(b) - 1):
                    k = s.valid & (s.frac >= b[i]) & (s.frac < b[i + 1]); R[m][i] += (h & k).sum(), k.sum()
    L = pd.DataFrame({"steep_share_of_cell": [f"{100 * x:.0f}-{min(100 * y, 100):.0f}%" for x, y in zip(b, b[1:])],
                      "cells": R["slope"][:, 1].astype(int), **{f"recall_{m}": (v[:, 0] / np.maximum(v[:, 1], 1)).round(3) for m, v in R.items()}})
    L.to_csv(out / "recall_by_steep_share.csv", index=False); print("\n", L.to_string(index=False))

    # 7) Yanlış alarmların kaynağı: CTX modelindeki yapay dikliklerin payı ve sınırda kalan hücreler
    c = np.zeros(3, np.int64)
    for s in load_sites(a.data):
        if s.name in names:
            h = np.load(Path(a.runs) / f"pred_{best}_s{seed}_{s.name}.npy") >= th[best, seed, s.name]
            fp = h & ~s.y & s.valid; hi = np.load(Path(a.data) / f"{s.name}.npz")["slope5"]
            c += fp.sum(), (fp & (s.slope > 15) & (hi < s.slope - 8)).sum(), (fp & (s.frac > 0)).sum()
    A = pd.DataFrame([dict(method=best, false_alarms=c[0], ctx_much_steeper_than_hirise=round(c[1] / max(c[0], 1), 3),
                           some_steep_ground_below_10pct=round(c[2] / max(c[0], 1), 3))])
    A.to_csv(out / "false_alarms.csv", index=False); print("\n", A.to_string(index=False))


if __name__ == "__main__":
    main()
