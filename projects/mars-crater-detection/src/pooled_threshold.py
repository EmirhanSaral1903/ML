"""Birden çok doğrulama bölgesinin sonuçlarını birleştirip F1'i en yükselten tek skor eşiğini seçer.

Örnek:
    python src/pooled_threshold.py results/mixed/val_mc22 results/mixed/val_mc20
Girdi, evaluate.py çıktı klasörleridir. Yalnızca eşiği yazdırır (kabukta değişkene atanabilsin diye).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def pooled_threshold(folders):
    d = pd.concat([pd.read_csv(Path(f) / "matches.csv")[["score", "tp"]] for f in folders]).sort_values("score", ascending=False)
    n = sum(json.loads((Path(f) / "report.json").read_text())["n_gt"] for f in folders)
    tp = d.tp.astype(bool).cumsum().to_numpy(); k = np.arange(1, len(d) + 1)
    return float(d.score.to_numpy()[np.argmax(2 * tp / (k + n))])


if __name__ == "__main__":
    print(pooled_threshold(sys.argv[1:]))
