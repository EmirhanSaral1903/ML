"""Colab sonuçlarını sohbete yapıştırılabilecek kısa, tek satırlık bir JSON metnine paketler.

Örnek:
    python src/pack_results.py --official reports/official/metrics.json --log runs/official/log.csv \
        --loeo reports/loeo --loeo-runs runs/loeo
Çıktı: <<<{...}>>>  (yaklaşık 20 KB)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

KEEP = ["iou", "precision", "recall", "f1", "flood_recall", "flood_iou", "perm_recall", "per_chip_iou_median",
        "tp", "fp", "fn", "tn", "n_chips"]


def rnd(v):
    return round(v, 4) if isinstance(v, float) else v


def slim(r, by_event=True):
    d = {k: rnd(r.get(k)) for k in KEEP}
    if by_event:
        d["by_event_iou"] = {e: rnd(s["iou"]) for e, s in r.get("by_event", {}).items()}
    return d


def methods_info(m):
    return {k: {kk: rnd(vv) for kk, vv in v.items() if kk != "val_curve"} for k, v in m.get("methods", {}).items()}


def log_summary(path):
    d = pd.read_csv(path)
    b = d.loc[d.val_iou.idxmax()]
    return dict(epochs=len(d), best_epoch=int(b.epoch), best_val_iou=rnd(float(b.val_iou)),
                sec_per_epoch=rnd(float(d.seconds.mean())))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--official"); p.add_argument("--log"); p.add_argument("--loeo"); p.add_argument("--loeo-runs")
    a = p.parse_args()
    pack = {}
    if a.official:
        m = json.loads(Path(a.official).read_text())
        pack["official"] = dict(methods=methods_info(m), results={
            s: {k: slim(v) for k, v in res.items()} for s, res in m["results"].items()})
    if a.log:
        pack["log"] = pd.read_csv(a.log).round(4).to_csv(index=False)
    if a.loeo:
        pack["loeo"] = {}
        for f in sorted(Path(a.loeo).glob("*/metrics.json")):
            m = json.loads(f.read_text())
            pack["loeo"][f.parent.name] = dict(methods=methods_info(m), test={
                k: slim(v, by_event=False) for k, v in m["results"]["test"].items()})
    if a.loeo_runs:
        pack["loeo_runs"] = {f.parent.name: log_summary(f) for f in sorted(Path(a.loeo_runs).glob("*/log.csv"))}
    print("<<<" + json.dumps(pack, separators=(",", ":"), ensure_ascii=False) + ">>>")


if __name__ == "__main__":
    main()
