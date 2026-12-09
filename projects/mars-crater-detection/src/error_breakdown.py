"""FP ve FN'leri nedenlerine göre sayısal olarak ayırır (evaluate.py çıktıları üzerinde).

FP nedenleri:
  near_catalog_small  : yakınında (merkez <= 0.5·D) çapı min-diam altında kalan bir katalog krateri var
                        -> büyük olasılıkla gerçek krater; çap eşiği sınır etkisi
  near_catalog_diam   : yakınında min-diam üstü bir katalog krateri var ama çap/konum toleransı aşılmış
  raster_edge         : kutu raster kenarına değiyor (kesik krater)
  no_catalog          : yakınında katalog krateri yok (gerçek FP ya da katalogda eksik krater)
FN nedenleri:
  large_gt30km        : çap >= --large-km (tarama ayarlarının kapsamı dışında)
  pred_below_thr      : yakınında eşiğin altında skorlu bir tespit var
  pred_diam_mismatch  : yakınında eşik üstü bir tespit var ama çap/konum toleransı aşılmış
  no_pred             : yakınında hiç tespit yok

Örnek:
    python src/error_breakdown.py --eval results/s42/yolo_test_eval --gt-all data/processed/craters_gt.csv \
        --preds-all results/s42/yolo_test_preds.csv --width 8891 --height 8891
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from common import MARS_RADIUS_M, lonlat_to_unit


def ang_km(u, v):
    return 2 * np.arcsin(np.clip(np.linalg.norm(u - v, axis=-1) / 2, 0, 1)) * MARS_RADIUS_M / 1000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", required=True)
    p.add_argument("--gt-all", required=True, help="Filtrelenmemiş katalog (craters_gt.csv)")
    p.add_argument("--preds-all", required=True, help="Filtrelenmemiş tespitler")
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--large-km", type=float, default=16.0)
    p.add_argument("--near", type=float, default=0.5, help="Yakınlık: merkez uzaklığı <= near·D")
    a = p.parse_args()
    ev = Path(a.eval)
    rep = json.loads((ev / "report.json").read_text())
    thr, dmin = rep["score_threshold"], rep["params"]["min_diam_km"]
    m = pd.read_csv(ev / "matches.csv")
    g = pd.read_csv(ev / "gt_matches.csv")
    gall = pd.read_csv(a.gt_all)
    pall = pd.read_csv(a.preds_all)

    gu = lonlat_to_unit(gall["lon"], gall["lat"])
    gtree = cKDTree(gu)
    fp = m[m["selected"] & ~m["tp"]]
    fp_c = []
    for _, r in fp.iterrows():
        u = lonlat_to_unit([r["lon"]], [r["lat"]])[0]
        if r["x1"] <= 1 or r["y1"] <= 1 or r["x2"] >= a.width - 1 or r["y2"] >= a.height - 1:
            fp_c.append("raster_edge"); continue
        idx = gtree.query_ball_point(u, 2 * np.sin(a.near * r["diam_km"] * 1.5 / (MARS_RADIUS_M / 1000) / 2))
        near = [j for j in idx if ang_km(u, gu[j]) <= a.near * max(r["diam_km"], gall["diam_km"].iloc[j])]
        if not near:
            fp_c.append("no_catalog")
        elif any(gall["diam_km"].iloc[j] < dmin for j in near):
            fp_c.append("near_catalog_small")
        else:
            fp_c.append("near_catalog_diam")

    pu = lonlat_to_unit(pall["lon"], pall["lat"])
    ptree = cKDTree(pu)
    fn = g[~g["detected"]]
    fn_c = []
    for _, r in fn.iterrows():
        if r["diam_km"] >= a.large_km:
            fn_c.append("large_gt"); continue
        u = lonlat_to_unit([r["lon"]], [r["lat"]])[0]
        idx = ptree.query_ball_point(u, 2 * np.sin(a.near * r["diam_km"] / (MARS_RADIUS_M / 1000) / 2))
        if not idx:
            fn_c.append("no_pred")
        elif all(pall["score"].iloc[j] < thr for j in idx):
            fn_c.append("pred_below_thr")
        else:
            fn_c.append("pred_diam_mismatch")
    out = dict(fp_total=len(fp), fp=pd.Series(fp_c, dtype=str).value_counts().to_dict(),
               fn_total=len(fn), fn=pd.Series(fn_c, dtype=str).value_counts().to_dict(),
               params=dict(near=a.near, large_km=a.large_km, thr=thr, min_diam_km=dmin))
    (ev / "error_breakdown.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
