"""U-Net'in olaylar arası testte zayıf kaldığı olaylarda hataların nereden geldiğini inceler.

İki adım:
  export  (Colab, GPU): her olayın kendi LOEO modeliyle o olayın tüm karelerini tahmin eder ve şunları
          tek satırlık bir pakete yazar:
            - kare bazında TP/FP/FN; yanlış alarmların ve kaçırılan suyun ne kadarının gerçek su kenarına
              yakın (<= --near piksel) olduğu
            - TP/FP/FN/TN piksellerinin VV ve VH (dB) histogramları
            - en çok yanlış alarm ve en çok kaçırma olan karelerin tahmin maskeleri (sıkıştırılmış)
  render  (yerel): paketi ve yerel veriyi kullanarak tabloları ve şekilleri üretir.

Örnek:
    python src/analyze_errors.py export --data DATA --splits SPLITS --runs RUNS/loeo --reports REPORTS/loeo \
        --events India Somalia --out errors.json
    python src/analyze_errors.py render --data data/sen1floods11 --pack errors.json --out reports/errors
"""
from __future__ import annotations

import argparse
import base64
import json
import lzma
from pathlib import Path

import numpy as np
import pandas as pd

from common import IGNORE, protocol_split

VV, VH = 0, 1
BINS = np.arange(-50, 5.01, 1.0)
CLASSES = ("tp", "fp", "fn", "tn")


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Kare yapı elemanıyla ikili genişletme (2r+1 piksel), ek bağımlılık olmadan."""
    import torch
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    return torch.nn.functional.max_pool2d(t, 2 * r + 1, stride=1, padding=r)[0, 0].numpy() > 0


def encode_mask(m: np.ndarray) -> str:
    return base64.b64encode(lzma.compress(np.packbits(m.astype(bool)).tobytes(), preset=9)).decode()


def decode_mask(s: str, shape) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(lzma.decompress(base64.b64decode(s)), np.uint8))
    return bits[: shape[0] * shape[1]].reshape(shape).astype(bool)


def chip_stats(pred, y, s1, near):
    valid = y != IGNORE
    water = (y == 1) & valid
    cls = dict(tp=pred & water, fp=pred & valid & ~water, fn=~pred & water, tn=~pred & valid & ~water)
    zone = dilate(water, near)
    d = {k: int(v.sum()) for k, v in cls.items()}
    d["fp_near"] = int((cls["fp"] & zone).sum())
    d["water_px"] = int(water.sum()); d["valid_px"] = int(valid.sum())
    hist = {k: [np.histogram(np.clip(s1[b][v], BINS[0], BINS[-1] - 1e-3), BINS)[0] for b in (VV, VH)]
            for k, v in cls.items()}
    return d, hist


def export(a):
    import torch
    from evaluate import Chips, unet_probs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chips = Chips(a.data)
    table = pd.read_csv(Path(a.splits) / "chips.csv")
    pack = dict(bins=BINS.tolist(), near=a.near, events={})
    for ev in a.events:
        run = Path(a.official_run) if ev == "Bolivia" and a.official_run else Path(a.runs) / ev
        thr = json.loads((Path(a.reports) / ev / "metrics.json").read_text())["methods"]["unet"]["threshold"]
        ids = protocol_split(table, f"loeo:{ev}")["test"]
        probs, _ = unet_probs(run / "best.pt", chips, ids, device)
        rows, hist = [], {k: np.zeros((2, len(BINS) - 1), np.int64) for k in CLASSES}
        for cid in ids:
            c = chips.get(cid)
            pred = probs[cid] >= thr
            d, h = chip_stats(pred, c["y"], c["s1"], a.near)
            rows.append(dict(chip_id=cid, **d))
            for k in CLASSES:
                hist[k] += np.stack(h[k])
        df = pd.DataFrame(rows)
        keep = list(dict.fromkeys(df.nlargest(a.n_masks, "fp").chip_id.tolist()
                                  + df.nlargest(a.n_masks, "fn").chip_id.tolist()))
        pack["events"][ev] = dict(
            threshold=thr, chips=df.to_dict("list"),
            hist={k: v.tolist() for k, v in hist.items()},
            masks={cid: encode_mask(probs[cid] >= thr) for cid in keep},
            shape=list(next(iter(probs.values())).shape))
        print(f"{ev}: {len(ids)} kare, FP {df.fp.sum():,}, kenara yakın FP oranı "
              f"{df.fp_near.sum() / max(df.fp.sum(), 1):.2f}")
    txt = json.dumps(pack, separators=(",", ":"))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt)
    print(f"Paket boyutu: {len(txt) / 1024:.0f} KB")


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from evaluate import Chips
    pack = json.loads(Path(a.pack).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    chips = Chips(a.data)
    bins = np.array(pack["bins"]); mids = (bins[:-1] + bins[1:]) / 2
    summary = []
    for ev, e in pack["events"].items():
        df = pd.DataFrame(e["chips"])
        df["event"] = ev
        df["iou"] = df.tp / (df.tp + df.fp + df.fn).replace(0, np.nan)
        df["water_frac"] = df.water_px / df.valid_px.replace(0, np.nan)
        # aynı karelerde veri setiyle gelen Otsu, karşılaştırma için
        og = [(lambda c: (c["otsu_given"] & (c["y"] == 0)).sum())(chips.get(cid)) for cid in df.chip_id]
        df["fp_otsu_given"] = og
        df.to_csv(out / f"chips_{ev}.csv", index=False)
        fp = df.fp.sum()
        top = df.sort_values("fp", ascending=False)
        h = {k: np.array(v) for k, v in e["hist"].items()}
        med = {}
        for k in ("tp", "fp", "fn"):
            for b, name in ((0, "VV"), (1, "VH")):
                cdf = np.cumsum(h[k][b]); med[f"{k}_{name}"] = float(mids[np.searchsorted(cdf, cdf[-1] / 2)]) \
                    if cdf[-1] else None
        summary.append(dict(
            event=ev, threshold=e["threshold"], chips=len(df), tp=int(df.tp.sum()), fp=int(fp), fn=int(df.fn.sum()),
            fp_near_share=round(df.fp_near.sum() / max(fp, 1), 3),
            fp_top5_chip_share=round(top.fp.head(5).sum() / max(fp, 1), 3),
            fp_otsu_given=int(df.fp_otsu_given.sum()),
            chips_iou_lt_0_2=int((df.iou < 0.2).sum()), **{f"median_{k}": v for k, v in med.items()}))

        # histogram: doğru su, yanlış alarm, kaçırılan su ve kara
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        style = dict(tp=("doğru su (TP)", "tab:blue"), fp=("yanlış alarm (FP)", "tab:red"),
                     fn=("kaçırılan su (FN)", "goldenrod"), tn=("doğru kara (TN)", "0.5"))
        for b, name in ((0, "VV"), (1, "VH")):
            for k, (lab, col) in style.items():
                v = h[k][b]
                if v.sum():
                    ax[b].plot(mids, v / v.sum(), color=col, label=f"{lab}, {v.sum() / 1e6:.2f} M px")
            ax[b].set_xlabel(f"{name} (dB)"); ax[b].set_xlim(-40, 0); ax[b].set_ylabel("piksel oranı")
            ax[b].grid(alpha=.3)
        ax[1].legend(fontsize=8)
        fig.suptitle(f"{ev}: U-Net (LOEO) piksel sınıflarının geri saçılım dağılımı", fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"hist_{ev}.png", dpi=110); plt.close(fig)

        # en çok yanlış alarm ve kaçırma olan kareler
        shape = tuple(e["shape"])
        ids = list(e["masks"])
        fig, axs = plt.subplots(len(ids), 4, figsize=(10.4, 2.6 * len(ids)), squeeze=False)
        for r, cid in enumerate(ids):
            c = chips.get(cid); y = c["y"]
            row = df.set_index("chip_id").loc[cid]
            axs[r, 0].imshow(np.clip(c["s1"][VV], -25, 0), cmap="gray")
            axs[r, 1].imshow(np.clip(c["s1"][VH], -30, -5), cmap="gray")
            for j, p in ((2, c["otsu_given"]), (3, decode_mask(e["masks"][cid], shape))):
                img = np.ones(y.shape + (3,))
                img[p & (y == 1)] = (0.1, 0.4, 0.9); img[p & (y == 0)] = (0.9, 0.1, 0.1)
                img[~p & (y == 1)] = (1.0, 0.8, 0.0); img[y == IGNORE] = (0.6,) * 3
                img[c["jrc"] & (y == 1) & p] = (0.0, 0.15, 0.45)
                axs[r, j].imshow(img)
            axs[r, 0].set_ylabel(f"{cid}\nIoU {row.iou:.2f}, su %{100 * row.water_frac:.1f}", fontsize=7)
            for j, t in enumerate(["VV (dB)", "VH (dB)", "Otsu (veri setiyle gelen)", "U-Net"]):
                axs[r, j].set_xticks([]); axs[r, j].set_yticks([])
                if r == 0:
                    axs[r, j].set_title(t, fontsize=9)
        fig.suptitle(f"{ev}: en çok yanlış alarm / kaçırma olan kareler — mavi: doğru su (koyu: kalıcı), "
                     "kırmızı: yanlış alarm, sarı: kaçırılan, gri: veri yok", fontsize=8)
        fig.tight_layout(); fig.savefig(out / f"worst_{ev}.png", dpi=100); plt.close(fig)
    s = pd.DataFrame(summary)
    s.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(s.T.to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--data", required=True); e.add_argument("--splits", required=True)
    e.add_argument("--runs", required=True, help="LOEO eğitim klasörü (olay alt klasörleri)")
    e.add_argument("--reports", required=True, help="LOEO değerlendirme klasörü (eşik buradan okunur)")
    e.add_argument("--official-run", help="Bolivia için resmi model klasörü")
    e.add_argument("--events", nargs="+", default=["India", "Somalia"])
    e.add_argument("--near", type=int, default=5, help="Su kenarına yakınlık yarıçapı (piksel, 10 m)")
    e.add_argument("--n-masks", type=int, default=3)
    e.add_argument("--out")
    r = sub.add_parser("render")
    r.add_argument("--data", required=True); r.add_argument("--pack", required=True); r.add_argument("--out", required=True)
    a = p.parse_args()
    export(a) if a.cmd == "export" else render(a)


if __name__ == "__main__":
    main()
