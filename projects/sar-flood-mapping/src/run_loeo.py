"""Bir olayı dışarıda bırakarak çapraz test (leave-one-event-out, 11 kat).

Her olay E için: model, E dışındaki olayların resmi train kareleriyle eğitilir, eşik E dışındaki
valid karelerinde seçilir, E'nin tüm karelerinde test edilir. Böylece her olay, modelin hiç
görmediği bir sel olarak değerlendirilir. Klasik yöntemler de aynı katlarla değerlendirilir
(global eşik her katta o katın train karelerinde yeniden seçilir).

Bolivia katı resmi bölmeyle aynıdır (Bolivia zaten hiçbir eğitim kümesinde yok): --official-run
verilirse o model yeniden eğitilmez.

Kesintiye dayanıklı: biten katlar atlanır (eğitim --resume, değerlendirme metrics.json varsa atlanır).

Örnek:
    python src/run_loeo.py --data data/sen1floods11 --splits data/splits --runs runs/loeo \
        --reports reports/loeo --official-run runs/official
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import EVENTS, load_json, save_json, scores

HERE = Path(__file__).resolve().parent


def run(cmd):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--reports", required=True)
    p.add_argument("--official-run", help="Bolivia katı için yeniden kullanılacak resmi eğitim klasörü")
    p.add_argument("--events", nargs="+", default=EVENTS)
    p.add_argument("--train-args", default="", help="train.py'ye aynen geçirilecek ek argümanlar")
    p.add_argument("--methods", nargs="+", default=["jrc", "otsu_vh", "otsu_given", "thr_vh", "thr_vv", "unet"])
    a = p.parse_args()

    for ev in a.events:
        rdir = Path(a.runs) / ev
        if ev == "Bolivia" and a.official_run and (Path(a.official_run) / "best.pt").exists():
            rdir = Path(a.official_run)
        if "unet" in a.methods:
            run([HERE / "train.py", "--data", a.data, "--splits", a.splits, "--protocol", f"loeo:{ev}",
                 "--out", rdir, "--resume", *a.train_args.split()])
        edir = Path(a.reports) / ev
        if not (edir / "metrics.json").exists():
            cmd = [HERE / "evaluate.py", "--data", a.data, "--splits", a.splits, "--protocol", f"loeo:{ev}",
                   "--out", edir, "--methods", *a.methods, "--samples", "4"]
            if "unet" in a.methods:
                cmd += ["--ckpt", rdir / "best.pt"]
            run(cmd)

    # Toplama: her olayın test sonucu + tüm olaylar birlikte (piksel sayıları toplanarak)
    rows, pooled, pooled_flood = [], {}, {}
    for ev in a.events:
        m = load_json(Path(a.reports) / ev / "metrics.json")
        for meth, r in m["results"]["test"].items():
            rows.append(dict(event=ev, method=meth, iou=r["iou"], precision=r["precision"], recall=r["recall"],
                             flood_recall=r["flood_recall"], n=r["n_chips"],
                             threshold=m["methods"].get(meth, {}).get("threshold",
                                                                     m["methods"].get(meth, {}).get("threshold_db"))))
            pooled.setdefault(meth, np.zeros(4, np.int64))
            pooled[meth] += np.array([r["tp"], r["fp"], r["fn"], r["tn"]], np.int64)
    per_event = pd.DataFrame(rows)
    per_event.to_csv(Path(a.reports) / "per_event.csv", index=False)
    summ = []
    for meth, c in pooled.items():
        s = scores(c)
        ev_iou = per_event.loc[per_event.method == meth, "iou"].astype(float)
        summ.append(dict(method=meth, pooled_iou=s["iou"], pooled_precision=s["precision"],
                         pooled_recall=s["recall"], mean_event_iou=ev_iou.mean(), min_event_iou=ev_iou.min(),
                         worst_event=per_event.loc[ev_iou.idxmin(), "event"]))
    summ = pd.DataFrame(summ)
    summ.to_csv(Path(a.reports) / "summary.csv", index=False)
    save_json(dict(events=a.events, summary=summ.to_dict("records")), Path(a.reports) / "summary.json")
    with pd.option_context("display.width", 160):
        print(per_event.pivot(index="event", columns="method", values="iou").round(3).to_string())
        print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
