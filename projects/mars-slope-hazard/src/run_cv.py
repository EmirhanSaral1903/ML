"""Saha bazında 5 katlı çapraz test: CTX eğim eşiği, gradyan artırmalı ağaçlar, U-Net.

Her saha tam bir kez test edilir; eşikler ve erken durdurma yalnızca doğrulama sahalarında seçilir.

Örnek:
    python src/run_cv.py --data data/sites --out runs/cv --methods slope hgb hgb_dem unet --seed 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data import FEATURES, ORTHO, ap, best_f1_threshold, cat, counts, folds, load_sites, recall_threshold


def fit_hgb(sites, tr, cols, seed, n_per_site=6000):
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(seed); X, Y = [], []
    for i in tr:
        s = sites[i]; k = np.flatnonzero(s.valid.ravel())
        k = rng.choice(k, min(n_per_site, k.size), replace=False)
        X.append(s.f.reshape(len(FEATURES), -1)[cols][:, k].T); Y.append(s.y.ravel()[k])
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=200,
                                       l2_regularization=1.0, early_stopping=False, random_state=seed)
    m.fit(np.concatenate(X), np.concatenate(Y))
    return lambda s: m.predict_proba(s.f.reshape(len(FEATURES), -1)[cols].T)[:, 1].reshape(s.y.shape)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/sites"); p.add_argument("--out", default="runs/cv")
    p.add_argument("--methods", nargs="+", default=["slope", "hgb", "hgb_dem", "unet"])
    p.add_argument("--thr", type=int, default=15); p.add_argument("--min-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--n-val", type=int, default=6); p.add_argument("--folds", type=int, nargs="+")
    p.add_argument("--threads", type=int)
    p.add_argument("--save-preds", action="store_true")
    a = p.parse_args()
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sites = load_sites(a.data, thr=a.thr, min_frac=a.min_frac)
    print(f"{len(sites)} saha, {sum(s.valid.sum() for s in sites):,} hücre, "
          f"tehlikeli oran {np.mean(np.concatenate([s.y[s.valid] for s in sites])):.3f}", flush=True)
    for k, tr, va, te in folds(sites, n_val=a.n_val):       # bölme tohumdan bağımsız: tohum yalnızca modeli değiştirir
        if a.folds and k not in a.folds:
            continue
        for m in a.methods:
            f = out / f"{m}_s{a.seed}_f{k}.json"
            if f.exists():
                continue
            if m == "slope":
                pred = lambda s: s.slope
            elif m.startswith("hgb"):
                cols = [i for i, c in enumerate(FEATURES) if m == "hgb" or c not in ORTHO]
                pred = fit_hgb(sites, tr, cols, a.seed)
            else:
                from unet import predict, train_unet
                net = train_unet(sites, tr, va, seed=a.seed, steps=a.steps, log=lambda x: print(x, flush=True))
                pred = lambda s: predict(net, s)
            P = {i: pred(sites[i]) for i in [*va, *te]}
            yv, pv = cat(sites, va, P)
            t = dict(f1=best_f1_threshold(yv, pv), r95=recall_threshold(yv, pv))
            if m == "slope":
                t["fixed"] = float(a.thr)
            r = dict(method=m, seed=a.seed, fold=k, thresholds=t, val_ap=ap(yv, pv), sites={})
            for i in te:
                y, q = sites[i].y[sites[i].valid], P[i][sites[i].valid]
                r["sites"][sites[i].name] = dict(n=int(y.size), prev=float(y.mean()), ap=ap(y, q),
                                                 **{f"c_{n}": counts(y, q, v) for n, v in t.items()})
                if a.save_preds:
                    np.save(out / f"pred_{m}_s{a.seed}_{sites[i].name}.npy", P[i].astype("float16"))
            r["test_ap"] = ap(*cat(sites, te, P))
            f.write_text(json.dumps(r))
            print(f"kat {k} {m:8s} val AP {r['val_ap']:.3f}  test AP {r['test_ap']:.3f}", flush=True)


if __name__ == "__main__":
    main()
