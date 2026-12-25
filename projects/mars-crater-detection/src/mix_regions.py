"""Birden çok bölgenin karolarından, istenen toplam boyutta karışık bir YOLO eğitim kümesi kurar.

Amaç çeşitliliğin etkisini veri miktarından ayırmak: `--n-train` tek bölgeli eğitimdeki karo sayısına
eşit tutulursa tek değişen, karoların kaç farklı bölgeden geldiğidir. Doğrulama karolarının hepsi alınır.

Örnek:
    python src/mix_regions.py --regions data/processed data/mc20/processed --n-train 152 --out data/mixed
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--regions", nargs="+", required=True, help="split.py çalıştırılmış processed klasörleri")
    p.add_argument("--n-train", type=int, required=True, help="Toplam eğitim karosu (bölgelere eşit paylaştırılır)")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out); shutil.rmtree(out, ignore_errors=True); rng = np.random.default_rng(a.seed); k = len(a.regions)
    for split in ("train", "val"):
        for d in ("images", "labels"):
            (out / split / d).mkdir(parents=True)
        for i, r in enumerate(a.regions):
            src = Path(r) / "yolo" / split; f = sorted((src / "images").glob("*.png"))
            if split == "train":
                n = a.n_train // k + (i < a.n_train % k)
                if n > len(f):
                    raise SystemExit(f"{r}: {n} karo istendi, {len(f)} var")
                f = [f[j] for j in sorted(rng.choice(len(f), n, replace=False))]
            for q in f:                                  # bölge öneki: farklı bölgelerde aynı karo adı olabilir
                os.symlink(q.resolve(), out / split / "images" / f"R{i}_{q.name}")
                os.symlink((src / "labels" / f"{q.stem}.txt").resolve(), out / split / "labels" / f"R{i}_{q.stem}.txt")
            print(f"{split}: {r}: {len(f)} karo")
    (out / "data.yaml").write_text(yaml.safe_dump(dict(path=str(out.resolve()), train="train/images", val="val/images",
                                                       test="val/images", names={0: "crater"})))


if __name__ == "__main__":
    main()
