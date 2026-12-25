"""Kare listelerini ve normalizasyon istatistiklerini üretir.

Resmi bölme (Bonafilia ve ark. 2020): train 252, valid 89, test 90, Bolivia 15.
Dikkat: resmi test kümesindeki kareler, eğitimdeki 10 sel olayının **aynılarından** rastgele
seçilmiş. Komşu kareler aynı sahne/aynı gün olduğundan bu test, görülmemiş bir sele genellemeyi
ölçmez. Bolivia ise hiçbir eğitim kümesinde yok: gerçek olaylar arası test o.
Bu yüzden train.py ayrıca "bir olayı dışarıda bırak" (--holdout-event) modunu destekler.

Örnek:
    python src/make_splits.py --data data/sen1floods11 --out data/splits
Çıktılar: chips.csv (chip_id, event, split), stats.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import BANDS, DB_CLIP, chip_paths, event_of, read_jrc, read_label, read_s1, save_json

SPLIT_FILES = {"train": "flood_train_data.csv", "valid": "flood_valid_data.csv",
               "test": "flood_test_data.csv", "bolivia": "flood_bolivia_data.csv"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for split, fn in SPLIT_FILES.items():
        for line in (root / "flood_handlabeled" / fn).read_text().split():
            cid = line.split(",")[0].replace("_S1Hand.tif", "")
            rows.append(dict(chip_id=cid, event=event_of(cid), split=split))
    df = pd.DataFrame(rows)
    missing = [c for c in df.chip_id if not all(p.exists() for p in chip_paths(root, c).values())]
    if missing:
        raise SystemExit(f"{len(missing)} karenin dosyası eksik, ör. {missing[:3]}")

    # İstatistikler (yalnızca resmi train) + tüm kareler için su / kalıcı su oranları
    sums = {}                                            # olay -> [n, toplam VV, VH, kareler toplamı VV, VH]
    per = []
    for r in df.itertuples():
        pth = chip_paths(root, r.chip_id)
        s1 = read_s1(pth["S1Hand"])
        y = read_label(pth["LabelHand"], s1)
        jrc = read_jrc(pth["JRCWaterHand"])
        lab = y != 255
        per.append(dict(chip_id=r.chip_id, labeled=int(lab.sum()), water=int((y == 1).sum()),
                        perm_water=int((jrc & (y == 1)).sum())))
        if r.split == "train":
            x = np.clip(s1, *DB_CLIP)
            v = ~np.isnan(x).any(0)
            x = x[:, v].astype(np.float64)
            sums[r.event] = sums.get(r.event, 0) + np.r_[v.sum(), x.sum(1), (x ** 2).sum(1)]
    df = df.merge(pd.DataFrame(per), on="chip_id")
    df.to_csv(out / "chips.csv", index=False)
    s = sum(sums.values())
    mean = s[1:3] / s[0]
    std = np.sqrt(s[3:5] / s[0] - mean ** 2)

    g = df.groupby("split")[["labeled", "water", "perm_water"]].sum()
    g["water_frac"] = g.water / g.labeled
    g["perm_share_of_water"] = g.perm_water / g.water.clip(lower=1)
    ev = df.groupby("event")[["labeled", "water", "perm_water"]].sum()
    ev["n_chips"] = df.groupby("event").size()
    ev["water_frac"] = ev.water / ev.labeled
    ev["perm_share_of_water"] = ev.perm_water / ev.water.clip(lower=1)
    stats = dict(bands=BANDS, db_clip=DB_CLIP, mean=mean.tolist(), std=std.tolist(),
                 train_sums={k: v.tolist() for k, v in sums.items()},
                 splits={k: {kk: float(vv) for kk, vv in v.items()} for k, v in g.to_dict("index").items()},
                 events={k: {kk: float(vv) for kk, vv in v.items()} for k, v in ev.to_dict("index").items()},
                 n_chips=df.split.value_counts().to_dict())
    save_json(stats, out / "stats.json")
    print(df.split.value_counts().to_string())
    print(f"ortalama (dB) {dict(zip(BANDS, mean.round(2)))}  std {dict(zip(BANDS, std.round(2)))}")
    print(g.round(4).to_string())
    print(ev.round(4).to_string())


if __name__ == "__main__":
    main()
