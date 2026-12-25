"""Uzamsal bağlam ne kadar kazandırıyor? Aynı ağaç modeli, iki öznitelik kümesiyle.

    pix   yalnızca pikselin kendi VV ve VH değeri
    ctx   + 3-31 px pencerelerde yerel ortalama ve standart sapma (bağlam)

Tek eşik -> pix -> ctx -> U-Net sırası, kazancın nereden geldiğini ayırır: iki bandın birlikte kullanımı,
komşuluk ya da öğrenilmiş öznitelikler. Protokoller evaluate.py ile aynı: 11 kat LOEO + resmi bölme;
karar eşiği protokolün val karelerinde seçilir, test bütün piksellerde yapılır.

Örnek:
    python src/baseline_trees.py --data data/sen1floods11 --splits data/splits --out reports/trees
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier

from common import DB_CLIP, IGNORE, chip_paths, protocol_split, read_jrc, read_label, read_s1

SETS = {"pix": 2, "ctx": 14}          # ilk n öznitelik kullanılır


def features(s1: np.ndarray) -> np.ndarray:
    """(14, H, W): VV, VH; sonra her bant için 3/7/15/31 px ortalama ve 7/15 px std."""
    f = []
    x = np.clip(s1, *DB_CLIP)
    x = np.stack([np.where(np.isfinite(b), b, np.nanmean(b) if np.isfinite(b).any() else 0) for b in x]).astype("float32")
    for b in x:
        m = {n: uniform_filter(b, n) for n in (3, 7, 15, 31)}
        f += [*m.values(), *(np.sqrt(np.maximum(uniform_filter(b * b, n) - m[n] ** 2, 0)) for n in (7, 15))]
    return np.concatenate([x, np.stack(f)]).astype("float32")


def cnt(p, y):
    return np.array([(p & y).sum(), (p & ~y).sum(), (~p & y).sum()], np.int64)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True); p.add_argument("--splits", required=True); p.add_argument("--out", required=True)
    p.add_argument("--per-chip", type=int, default=1500, help="Kare başına eğitim pikseli")
    p.add_argument("--iters", type=int, default=120); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--events", nargs="+", help="Yalnızca bu katlar (varsayılan: hepsi)")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    chips = pd.read_csv(Path(a.splits) / "chips.csv"); rng = np.random.default_rng(a.seed)
    grid = np.round(np.arange(0.05, 0.951, 0.05), 2)

    S = {}                                               # kare -> (öznitelik örneği, etiket örneği)
    for c in chips.chip_id:
        q = chip_paths(a.data, c); s1 = read_s1(q["S1Hand"]); y = read_label(q["LabelHand"], s1).ravel()
        k = np.flatnonzero(y != IGNORE); k = rng.choice(k, min(4 * a.per_chip, k.size), replace=False) if k.size else k
        S[c] = (features(s1).reshape(14, -1)[:, k].T, y[k] == 1)
    print(f"{len(S)} kareden örnek alındı", flush=True)

    # Bolivia hiçbir resmi eğitim kümesinde olmadığı için loeo:Bolivia modeli resmi modelle aynıdır
    ev = a.events or sorted(chips.event.unique()); jobs = {}
    for e in ev:
        sp = protocol_split(chips, f"loeo:{e}"); models = {}
        for name, n in SETS.items():
            X = np.concatenate([S[c][0][: a.per_chip, :n] for c in sp["train"]]); Y = np.concatenate([S[c][1][: a.per_chip] for c in sp["train"]])
            m = HistGradientBoostingClassifier(max_iter=a.iters, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100,
                                               early_stopping=False, random_state=a.seed).fit(X, Y)
            # eşik: val karelerinde, kare başına geçerli piksel sayısıyla ağırlıklı örnek
            K = np.zeros((len(grid), 3)); L = chips.set_index("chip_id").labeled
            for c in sp["val"]:
                x, y = S[c]
                if len(y):
                    r = m.predict_proba(x[:, :n])[:, 1]; K += np.stack([cnt(r >= t, y) for t in grid]) * (L[c] / len(y))
            models[name] = (m, n, float(grid[(K[:, 0] / K.sum(1)).argmax()]))
        jobs[e] = models
        print(f"{e}: eşikler", {k: v[2] for k, v in models.items()}, flush=True)

    off = protocol_split(chips, "official"); rows = []
    for r in chips.itertuples():
        todo = [("loeo", r.event)] if r.event in jobs else []
        if "Bolivia" in jobs and r.chip_id in off["test"] + off["bolivia"]:
            todo.append(("official", "Bolivia"))
        if not todo:
            continue
        q = chip_paths(a.data, r.chip_id); s1 = read_s1(q["S1Hand"]); y = read_label(q["LabelHand"], s1).ravel(); v = y != IGNORE
        X = features(s1).reshape(14, -1)[:, v].T; g = y[v] == 1; nj = ~read_jrc(q["JRCWaterHand"]).ravel()[v]
        for proto, e in todo:
            for name, (m, n, t) in jobs[e].items():
                h = m.predict_proba(X[:, :n])[:, 1] >= t if len(X) else np.zeros(0, bool); k = cnt(h, g)
                rows.append(dict(protocol=proto, method=f"trees_{name}", chip_id=r.chip_id, event=r.event, split=r.split, threshold=t,
                                 tp=k[0], fp=k[1], fn=k[2], flood_tp=int((h & g & nj).sum()), flood_fn=int((~h & g & nj).sum())))
    d = pd.DataFrame(rows); d.to_csv(out / "per_chip.csv", index=False)

    def agg(g):
        s = g[["tp", "fp", "fn", "flood_tp", "flood_fn"]].sum()
        return pd.Series(dict(iou=s.tp / (s.tp + s.fp + s.fn), precision=s.tp / max(s.tp + s.fp, 1), recall=s.tp / max(s.tp + s.fn, 1),
                              flood_recall=s.flood_tp / max(s.flood_tp + s.flood_fn, 1), n=len(g)))
    L = d[d.protocol == "loeo"]
    E = L.groupby(["event", "method"])[d.columns.tolist()].apply(agg).reset_index(); E.round(4).to_csv(out / "loeo_per_event.csv", index=False)
    T = L.groupby("method")[d.columns.tolist()].apply(agg); T["mean_event_iou"] = E.groupby("method").iou.mean(); T.round(4).to_csv(out / "loeo_summary.csv")
    print(T.round(3).to_string()); print(E.pivot(index="event", columns="method", values="iou").round(3).to_string())
    O = d[d.protocol == "official"]
    if len(O):
        G = O.groupby(["split", "method"])[d.columns.tolist()].apply(agg); G.round(4).to_csv(out / "official.csv"); print(G.round(3).to_string())


if __name__ == "__main__":
    main()
