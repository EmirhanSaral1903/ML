"""Sahne sonuçları için uzamsal blok bootstrap: F1 güven aralığı ve iki yöntemin eşleştirilmiş farkı.

Komşu kraterler bağımsız değildir (aynı yüzey, aynı görüntü şeridi). Bu yüzden tek tek kraterler değil,
~111 km'lik bloklar yeniden örneklenir. Aralık yalnızca test alanının seçiminden gelen belirsizliği verir;
modelin yeniden eğitilmesinden (tohum, bölme) gelen belirsizliği içermez.

Örnek:
    python src/bootstrap_ci.py --pairs MC-12=results/mc12/yolo_eval,results/mc12/hough_eval --out reports/bootstrap.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from few_label_threshold import block_counts, f1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", nargs="+", required=True, help="ad=yontemA,yontemB  (evaluate.py çıktı klasörleri)")
    p.add_argument("--block-px", type=int, default=1111); p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--out", required=True)
    a = p.parse_args(); rows = []; rng = np.random.default_rng(0)
    for q in a.pairs:
        name, dirs = q.split("="); C = []
        dirs = dirs.split(",")
        size = max(pd.read_csv(Path(d) / f)[["cx", "cy"]].max().max() for d in dirs for f in ("matches.csv", "gt_matches.csv")) + 1
        side = max(2, int(round(size / a.block_px)))
        for d in dirs:
            thr = json.loads((Path(d) / "report.json").read_text())["score_threshold"]
            tp, fp, n = block_counts(d, [thr], side, size); C.append((tp[:, 0], fp[:, 0], n))
        assert (C[0][2] == C[1][2]).all(), "iki yöntem aynı katalogla değerlendirilmeli"
        use = np.flatnonzero((C[0][2] + C[0][1] + C[1][1]) > 0); I = rng.choice(use, (a.draws, len(use)))
        F = [f1(tp[I].sum(1), fp[I].sum(1), n[I].sum(1)) for tp, fp, n in C]
        ci = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
        f0 = [float(f1(tp.sum(), fp.sum(), n.sum())) for tp, fp, n in C]
        rows.append(dict(test=name, craters=int(C[0][2].sum()), blocks=len(use), f1_a=round(f0[0], 3), a_low=ci(F[0])[0], a_high=ci(F[0])[1],
                         f1_b=round(f0[1], 3), b_low=ci(F[1])[0], b_high=ci(F[1])[1], diff=round(f0[0] - f0[1], 3),
                         diff_low=ci(F[0] - F[1])[0], diff_high=ci(F[0] - F[1])[1]))
    T = pd.DataFrame(rows); Path(a.out).parent.mkdir(parents=True, exist_ok=True); T.to_csv(a.out, index=False); print(T.to_string(index=False))


if __name__ == "__main__":
    main()
