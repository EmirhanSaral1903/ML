"""Model gerektirmeyen iki inceleme: eş-kayıtın etkisi ve CTX eğiminin gerçek eğimi ne kadar küçümsediği.

Örnek:
    python src/analysis.py --data data/sites --out reports
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import ap, load_sites
from report import INK, MUTED, style


def overlap(a, b, dr, dc):
    """a[r, c] ile b[r + dr, c + dc] çiftlerinin ortak alanı."""
    h, w = a.shape
    r0, r1, c0, c1 = max(0, -dr), min(h, h - dr), max(0, -dc), min(w, w - dc)
    return a[r0:r1, c0:c1], b[r0 + dr:r1 + dr, c0 + dc:c1 + dc]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/sites"); p.add_argument("--out", default="reports")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sites = load_sites(a.data); z = [np.load(Path(a.data) / f"{s.name}.npz") for s in sites]

    # 1) Eş-kayıt yapılmasaydı: etiket, bulunan kayma kadar geri kaydırılır
    rows = []
    for s in sites:
        m = s.meta; k = np.cos(np.radians(m["lat"]))
        dr, dc = -m["shift_n_m"] / m["res"], m["shift_e_m"] / k / m["res"]
        dr, dc = int(round(dr)), int(round(dc))
        # düzeltilmiş ızgarada (r, c)'de duran etiket, düzeltme olmadan (r - dr, c - dc)'de olurdu
        y, sl = overlap(s.y, s.slope, -dr, -dc); v1, v2 = overlap(s.valid, s.valid, -dr, -dc); v = v1 & v2
        same = ap(s.y[s.valid], s.slope[s.valid])
        rows.append(dict(site=s.name, lat=m["lat"], shift_n_m=m["shift_n_m"], shift_e_m=m["shift_e_m"],
                         shift_m=round(float(np.hypot(m["shift_n_m"], m["shift_e_m"])), 1), hazard_share=round(float(s.y[s.valid].mean()), 4),
                         ap_registered=round(same, 4), ap_unregistered=round(ap(y[v], sl[v]), 4)))
    R = pd.DataFrame(rows); R.to_csv(out / "coregistration.csv", index=False)
    print("medyan kayma (m)", R.shift_m.median(), "en büyük", R.shift_m.max(),
          "| CTX eğimi AP: eş-kayıtlı", R.ap_registered.mean().round(3), "eş-kayıtsız", R.ap_unregistered.mean().round(3))
    print("enlem–kuzey kayması Spearman", R[["lat", "shift_n_m"]].corr("spearman").iloc[0, 1].round(2))

    # 2) 20 m eğim, 5 m eğime göre ne kadar küçük
    ctx = np.concatenate([s.slope[s.valid] for s in sites]); hi = np.concatenate([q["slope5"][s.valid] for q, s in zip(z, sites)])
    y = np.concatenate([s.y[s.valid] for s in sites])
    b = [0, 2, 5, 10, 15, 20, 25, 30, 90]; i = np.digitize(hi, b) - 1
    B = pd.DataFrame([dict(hirise_mean_slope=f"{b[j]}-{b[j + 1]}", cells=int((i == j).sum()), hirise_median=round(float(np.median(hi[i == j])), 2),
                           ctx_median=round(float(np.median(ctx[i == j])), 2)) for j in range(len(b) - 1) if (i == j).any()])
    B["ratio"] = (B.ctx_median / B.hirise_median).round(2); B.to_csv(out / "slope_bias.csv", index=False); print(B.to_string(index=False))
    t = [5, 6, 7, 8, 9, 10, 12, 15]
    P = pd.DataFrame([dict(ctx_threshold=q, hazard_found=round(float((ctx[y] >= q).mean()), 3), safe_flagged=round(float((ctx[~y] >= q).mean()), 3)) for q in t])
    P.to_csv(out / "ctx_threshold.csv", index=False); print(P.to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    ax[0].scatter(R.lat, R.shift_n_m, s=44, color="#257de0", ec="white", lw=1.2)
    ax[0].axhline(0, color=MUTED, lw=1); ax[0].set_xlabel("Latitude (°)", color=INK); ax[0].set_ylabel("Northward shift applied to HiRISE (m)", color=INK)
    ax[0].set_title("HiRISE–CTX offset depends on latitude", loc="left", fontsize=11, color=INK)
    x = np.arange(len(B))
    for col, c, lab in (("hirise_median", "#8a8a8a", "HiRISE, 5 m"), ("ctx_median", "#257de0", "CTX, 20 m")):
        ax[1].plot(x, B[col], "o-", color=c, lw=2, ms=8, mec="white", label=lab)
    ax[1].legend(frameon=False, loc="upper left")
    ax[1].set_xticks(x, B.hirise_mean_slope); ax[1].set_xlabel("HiRISE slope class (°)", color=INK); ax[1].set_ylabel("Median slope (°)", color=INK)
    ax[1].set_title("CTX underestimates steep slopes", loc="left", fontsize=11, color=INK)
    for q in ax:
        style(q)
    fig.tight_layout(); fig.savefig(out / "coregistration_and_bias.png")


if __name__ == "__main__":
    main()
