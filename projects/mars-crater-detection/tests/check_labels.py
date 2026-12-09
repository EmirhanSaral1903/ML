"""make_labels.py'nin izdüşüm hesabını sentetik verinin bilinen piksel değerleriyle karşılaştırır.

Kabul ölçütü: merkez hatası < 0.5 px, kutu genişliği/yüksekliği göreli hatası < %1.
Genişlik testi, equirectangular 1/cos(enlem) uzamasının doğru uygulandığını doğrular.
"""
import argparse
import sys

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--catalog", required=True)
p.add_argument("--gt", required=True)
a = p.parse_args()

cat = pd.read_csv(a.catalog, sep="\t")
gt = pd.read_csv(a.gt)
# Sentetik kraterlerin hepsi raster içinde; make_labels sırayı korur -> konumsal eşleme
assert len(gt) == len(cat), f"Raster içinde beklenen {len(cat)} krater, bulunan {len(gt)}"
assert np.allclose(cat["DIAM_CIRCLE_IMAGE"], gt["diam_km"]), "Sıra/çap uyuşmuyor"
m = pd.concat([cat.reset_index(drop=True), gt.reset_index(drop=True)], axis=1)
ec = np.hypot(m["cx"] - m["TRUE_COL"], m["cy"] - m["TRUE_ROW"])
ew = np.abs((m["x2"] - m["x1"]) / m["TRUE_W_PX"] - 1)
eh = np.abs((m["y2"] - m["y1"]) / m["TRUE_H_PX"] - 1)
print(f"Merkez hatası maks {ec.max():.4f} px | genişlik göreli hata maks {ew.max():.5f} | "
      f"yükseklik göreli hata maks {eh.max():.5f}")
ok = ec.max() < 0.5 and ew.max() < 0.01 and eh.max() < 0.01
print("ETİKET GEOMETRİSİ:", "OK" if ok else "HATALI")
sys.exit(0 if ok else 1)
