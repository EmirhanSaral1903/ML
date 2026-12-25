"""Tehlike haritası rota planlamasında ne kazandırıyor?

Her test sahasında rastgele başlangıç–hedef çiftleri arasında en düşük maliyetli rota aranır (8 komşu,
Dijkstra). Maliyet: hücre yöntemce tehlikeli işaretlenmişse yol uzunluğu `--penalty` katı sayılır. Rota,
HiRISE'dan gelen GERÇEK tehlike haritasıyla değerlendirilir. İki sınır da raporlanır:
  none    haritasız, düz gitmeye çalışan rota
  oracle  gerçek tehlike haritasıyla planlanmış rota (ulaşılabilecek en iyi)

Örnek:
    python src/traverse.py --data data/sites --runs runs/cv --methods slope hgb --out reports
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.isotonic import IsotonicRegression

from data import Site, folds, load_sites


def graph(cost, valid, dx, dy):
    """Hücreler arası kenar ağırlığı = yer mesafesi x iki uç hücrenin ortalama maliyeti."""
    h, w = cost.shape; idx = np.arange(h * w).reshape(h, w); I, J, W = [], [], []
    for r, c, L in ((0, 1, dx), (1, 0, dy), (1, 1, np.hypot(dx, dy)), (1, -1, np.hypot(dx, dy))):
        a = (slice(0, h - r), slice(max(0, -c), w - max(0, c))); b = (slice(r, h), slice(max(0, c), w + min(0, c)))
        ok = valid[a] & valid[b]
        I.append(idx[a][ok]); J.append(idx[b][ok]); W.append(L * 0.5 * (cost[a][ok] + cost[b][ok]))
    return coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(h * w, h * w)).tocsr()


def path(prev, goal):
    p = [goal]
    while prev[p[-1]] >= 0:
        p.append(prev[p[-1]])
    return np.array(p)


def ground_length(p, w, dx, dy):
    r, c = np.divmod(p, w)
    return float(np.hypot(np.diff(r) * dy, np.diff(c) * dx).sum())


def pick_pairs(s, n, dx, dy, min_km, rng):
    """Başlangıç ve hedef gerçekten güvenli hücrelerden, aralarında en az min_km."""
    k = np.flatnonzero((s.valid & ~s.y).ravel()); w = s.y.shape[1]; out = []
    for _ in range(200):
        a, b = rng.choice(k, 2); (r0, c0), (r1, c1) = divmod(a, w), divmod(b, w)
        if np.hypot((r1 - r0) * dy, (c1 - c0) * dx) >= min_km * 1000:
            out.append((a, b))
            if len(out) == n:
                break
    return out


def slope_calibration(data, n_val):
    """Her test sahası için, o katın EĞİTİM sahalarında öğrenilmiş monoton eğim -> tehlike olasılığı eğrisi."""
    sites = load_sites(data); b = np.linspace(0, 60, 241); H = []
    for s in sites:
        i = np.clip(np.digitize(s.slope[s.valid], b) - 1, 0, len(b) - 2); y = s.y[s.valid]
        H.append((np.bincount(i, minlength=len(b) - 1), np.bincount(i[y], minlength=len(b) - 1)))
    out = {}
    for _, tr, _, te in folds(sites, n_val=n_val):
        n, k = (sum(H[i][j] for i in tr) for j in (0, 1)); u = n > 0; x = (b[:-1] + b[1:]) / 2
        p = IsotonicRegression(y_min=0, y_max=1).fit(x[u], k[u] / n[u], sample_weight=n[u]).predict(x[u])
        out.update({sites[i].name: (x[u], p) for i in te})
    return out


def run_site(name, a, thr):
    s = Site(Path(a.data) / f"{name}.npz"); rows = []
    dy = s.meta["res"]; dx = dy * np.cos(np.radians(s.meta["lat"])); w = s.y.shape[1]
    pairs = pick_pairs(s, a.pairs, dx, dy, a.min_km, np.random.default_rng(0))
    haz = {"none": np.zeros_like(s.y), "oracle": s.y}
    for m in a.methods:
        q = s.slope if m == "slope" else np.load(Path(a.runs) / f"pred_{m}_s{a.seed}_{name}.npy")
        if a.point == "soft":                             # eğim olasılık değildir: eğitim sahalarında olasılığa çevrilir
            haz[m] = np.interp(q, *thr[m, name]) if m == "slope" else np.clip(q.astype(float), 0, 1)
        else:
            haz[m] = q >= thr[m, name]
    for m, hz in haz.items():
        g = graph(1 + (a.penalty - 1) * hz.astype(float), s.valid, dx, dy)
        _, prev = dijkstra(g, directed=False, indices=[i for i, _ in pairs], return_predecessors=True)
        for k, (_, j) in enumerate(pairs):
            if prev[k, j] < 0:                            # veri boşluğu iki noktayı ayırıyor
                continue
            q = path(prev[k], j)
            rows.append(dict(site=name, pair=k, method=m, km=ground_length(q, w, dx, dy) / 1000,
                             hazard_cells=int(s.y.ravel()[q].sum())))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/sites"); p.add_argument("--runs", default="runs/cv"); p.add_argument("--out", default="reports")
    p.add_argument("--methods", nargs="+", default=["slope", "hgb"]); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4); p.add_argument("--n-val", type=int, default=6); p.add_argument("--pairs", type=int, default=5); p.add_argument("--min-km", type=float, default=2.0)
    p.add_argument("--point", choices=["f1", "r95", "soft"], default="f1",
                   help="Doğrulamada seçilen eşik (en yüksek F1 ya da %%95 yakalama); soft: eşik yok, maliyet olasılıkla orantılı")
    p.add_argument("--penalty", type=float, default=20.0)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    thr = {}
    for f in Path(a.runs).glob(f"*_s{a.seed}_f*.json"):
        r = json.loads(f.read_text())
        for n in r["sites"]:
            thr[r["method"], n] = r["thresholds"].get(a.point)
    if a.point == "soft" and "slope" in a.methods:
        for n, xy in slope_calibration(a.data, a.n_val).items():
            thr["slope", n] = xy
    names = [f.stem for f in sorted(Path(a.data).glob("*.npz")) if all((m, f.stem) in thr for m in a.methods)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(partial(run_site, a=a, thr=thr), names) for r in part]
    d = pd.DataFrame(rows)
    d["base_km"] = d.groupby(["site", "pair"]).km.transform("min")
    g = d.groupby("method").agg(routes=("km", "size"), km=("km", "sum"), hazard_cells=("hazard_cells", "sum"),
                                hazard_free=("hazard_cells", lambda x: (x == 0).mean()), base=("base_km", "sum"))
    g["hazard_cells_per_km"] = g.hazard_cells / g.km; g["detour"] = g.km / g.base - 1
    g = g.loc[["none", *a.methods, "oracle"], ["routes", "hazard_cells_per_km", "hazard_free", "detour"]].round(3)
    g.to_csv(out / f"traverse_{a.point}.csv"); d.round(3).to_csv(Path(a.runs) / f"traverse_routes_{a.point}.csv", index=False)
    print(g.to_string())
    # Belirsizlik: saha bazında eşleştirilmiş bootstrap, rota başına tehlikeli hücre farkı
    q = d.pivot_table(index="site", columns="method", values="hazard_cells", aggfunc="mean")
    I = np.random.default_rng(0).integers(0, len(q), (10000, len(q)))
    for m in a.methods[1:]:
        e = (q[m] - q[a.methods[0]]).to_numpy(); b = e[I].mean(1)
        print(f"{m} - {a.methods[0]}: rota başına {e.mean():+.2f} tehlikeli hücre, %95 GA [{np.quantile(b, .025):+.2f}, {np.quantile(b, .975):+.2f}]")


if __name__ == "__main__":
    main()
