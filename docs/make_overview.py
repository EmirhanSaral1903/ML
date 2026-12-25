"""Ana sayfadaki görseli üretir: her projeden bir girdi ve modelin çıktısı. Yerel veri ve sonuç dosyaları gerekir."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.patches import Rectangle
from PIL import Image
from rasterio.windows import Window

P = Path(__file__).resolve().parents[1] / "projects"
sys.path.insert(0, str(P / "mars-slope-hazard/src"))
from data import KEEP, Site  # noqa: E402

BLUE, ORANGE, INK = "#257de0", "#f47230", "#191919"
fig, ax = plt.subplots(2, 4, figsize=(12, 6.5), dpi=130)

# 1) Krater: MC-20'den (eğitimde görülmemiş bölge) bir kesit
r0, c0, n = 2560, 8192, 640
C = P / "mars-crater-detection"
with rasterio.open(C / "data/mc20/raw/themis_region.tif") as s:
    im = s.read(1, window=Window(c0, r0, n, n))
m, g = pd.read_csv(C / "results/mc20/yolo_eval/matches.csv"), pd.read_csv(C / "results/mc20/yolo_eval/gt_matches.csv")
inside = lambda d: d[(d.x1 > c0) & (d.x2 < c0 + n) & (d.y1 > r0) & (d.y2 < r0 + n)]
for a in ax[:, 0]:
    a.imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99))
for d, col in ((inside(m[m.selected & m.tp]), BLUE), (inside(m[m.selected & ~m.tp]), ORANGE), (inside(g[~g.detected]), INK)):
    for b in d.itertuples():
        ax[1, 0].add_patch(Rectangle((b.x1 - c0, b.y1 - r0), b.x2 - b.x1, b.y2 - b.y1, fill=False, ec=col, lw=1.8))

# 2) Zemin ve 3) sel: rapor görsellerinden kesit
t = Image.open(P / "mars-terrain-segmentation/reports/samples_test_min1.jpg")
f = Image.open(P / "sar-flood-mapping/reports/errors/worst_India.png").convert("RGB")
ax[0, 1].imshow(t.crop((31, 412, 308, 688))); ax[1, 1].imshow(t.crop((673, 412, 950, 688)))
ax[0, 2].imshow(f.crop((293, 813, 527, 1046)))
q = np.array(f.crop((790, 813, 1024, 1046))).astype(int); out = np.full(q.shape, 241, np.uint8)
for src, col in (((27, 102, 230), (37, 125, 224)), ((230, 26, 26), (244, 114, 48)), ((255, 204, 0), (25, 25, 25))):
    out[np.abs(q - src).sum(2) < 90] = col            # renkler diğer panellerle aynı anlama gelsin
ax[1, 2].imshow(out)

# 4) Eğim tehlikesi
S = P / "mars-slope-hazard"; name = sys.argv[1] if len(sys.argv) > 1 else "DTEEC_028532_1790_028387_1790_A01"
import json  # noqa: E402
s = Site(S / f"data/sites/{name}.npz"); dem = np.load(S / f"data/sites/{name}.npz")["dem"].astype(float)[KEEP:-KEEP, KEEP:-KEEP]
th = next(r["thresholds"]["f1"] for r in (json.loads(x.read_text()) for x in (S / "runs/cv").glob("hgb_s0_f*.json")) if name in r["sites"])
h = np.load(S / f"runs/cv/pred_hgb_s0_{name}.npy") >= th
ys, xs = np.where(s.valid); a0 = int(np.clip(np.median(ys) - 110, 0, s.y.shape[0] - 220)); b0 = int(np.clip(np.median(xs) - 110, 0, max(0, s.y.shape[1] - 220)))
w = (slice(a0, a0 + 220), slice(b0, b0 + 220))
ax[0, 3].imshow(LightSource(315, 35).hillshade(np.nan_to_num(dem, nan=np.nanmedian(dem)), dx=20, dy=20, vert_exag=1.5)[w], cmap="gray")
c = np.where(s.y & h, 1, np.where(~s.y & h, 2, np.where(s.y & ~h, 3, 0))).astype(float)
ax[1, 3].imshow(np.where(s.valid, c, np.nan)[w], cmap=ListedColormap(["#f1f1f1", BLUE, ORANGE, INK]), vmin=-0.5, vmax=3.5, interpolation="nearest")

for a, title in zip(ax[0], ("Craters (THEMIS)", "Rover terrain (Navcam)", "Floods (Sentinel-1)", "Slope hazard (CTX)")):
    a.set_title(title, fontsize=12, color=INK, loc="left")
for a, title in zip(ax[1], ("only craters ≥ 1.5 km count", "yellow: sand, purple: bedrock,\nred-orange: big rock", "water", "slopes > 15°")):
    if title:
        a.set_xlabel(title, fontsize=9, color=INK)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
    for e in a.spines.values():
        e.set_visible(False)
ax[0, 0].set_ylabel("Input", fontsize=11, color=INK); ax[1, 0].set_ylabel("Model output", fontsize=11, color=INK)
fig.legend([Rectangle((0, 0), 1, 1, color=x) for x in (BLUE, ORANGE, INK)], ["correct", "false alarm", "missed"], loc="lower center", ncol=3, frameon=False, fontsize=11)
fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.2); fig.savefig(Path(__file__).with_name("overview.png")); print("ok")
