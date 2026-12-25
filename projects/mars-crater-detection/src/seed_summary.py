"""run_seeds.sh çıktılarını tohumlar üzerinden özetler: ortalama, standart sapma ve düzenler arası fark.

Örnek:
    python src/seed_summary.py --runs results/seeds --out reports/mixed
"""
import argparse
import json
from pathlib import Path

import pandas as pd

TESTS = dict(mc12="MC-12", test20="MC-20 test", test22="MC-22 test", mc12_best="MC-12, en iyi eşik")


def collect(runs):
    rows = []
    for f in sorted(Path(runs).glob("*/done")):
        setup, seed = f.parent.name.rsplit("_", 1)
        for k in TESTS:
            r = json.loads((f.parent / k / "report.json").read_text())
            rows.append(dict(test=k, setup=setup, seed=int(seed), threshold=r["score_threshold"],
                             **{m: r[m] for m in ("precision", "recall", "f1", "ap")}))
    return pd.DataFrame(rows)


def summarize(d):
    """Her test için düzenlerin ortalama ± std'si ve en kötü durum farkı (karışık en düşük − tek bölge en yüksek)."""
    rows = []
    for t in d.test.unique():
        for m in ("f1", "ap"):
            a, b = (d[(d.test == t) & (d.setup == s)][m] for s in ("mc22", "mixed"))
            rows.append(dict(test=t, metric=m, n_mc22=len(a), n_mixed=len(b), mc22_mean=a.mean(), mc22_std=a.std(),
                             mixed_mean=b.mean(), mixed_std=b.std(), diff=b.mean() - a.mean(), worst_case_diff=b.min() - a.max()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="results/seeds"); p.add_argument("--out", default="reports/mixed")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = collect(a.runs); d.round(3).to_csv(out / "seeds.csv", index=False)
    s = summarize(d); s.round(3).to_csv(out / "seeds_summary.csv", index=False)
    print(d.round(3).to_string(index=False)); print(); print(s.round(3).to_string(index=False))
