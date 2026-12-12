"""Su haritalama yöntemlerini aynı protokol ve metriklerle değerlendirir.

Yöntemler:
    jrc          Yalnızca JRC kalıcı su maskesi (sel bilgisi sıfır olan alt sınır)
    otsu_vh      Her karede VH bandına ayrı Otsu eşiği (klasik, eğitimsiz)
    otsu_given   Veri setiyle gelen S1OtsuLabelHand etiketleri
    thr_vh       Tek global VH eşiği (dB); protokolün train karelerinde IoU'yu en yükselten değer
    thr_vv       Aynı, VV bandı
    unet         --ckpt ile verilen model; karar eşiği protokolün val karelerinde seçilir (0.5 de raporlanır)

Metrikler (su = pozitif sınıf, veri yok/NaN pikseller dışarıda; tüm pikseller birlikte sayılır):
    IoU, precision, recall, F1; ayrıca
    flood_recall: JRC'de kalıcı su OLMAYAN su piksellerinde recall (asıl sel suyunu yakalama oranı)
    perm_recall : JRC kalıcı su piksellerinde recall
    olay bazında IoU ve kare bazında IoU medyanı

Örnek:
    python src/evaluate.py --data data/sen1floods11 --splits data/splits --protocol official \
        --methods jrc otsu_vh thr_vh thr_vv unet --ckpt runs/official/best.pt --out reports/official
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import (IGNORE, chip_paths, counts, event_of, normalize, protocol_split, read_jrc,  # noqa: E402
                    read_label, read_s1, save_json, scores)

VH, VV = 1, 0


def otsu(values: np.ndarray, bins: int = 256) -> float:
    v = values[np.isfinite(values)]
    if v.size < 2:
        return -np.inf
    hist, edges = np.histogram(v, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1)
    m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(mids[np.argmax(between)])


class Chips:
    """Kare önbelleği: S1, etiket, JRC."""

    def __init__(self, root):
        self.root, self.cache = Path(root), {}

    def get(self, cid):
        if cid not in self.cache:
            p = chip_paths(self.root, cid)
            s1 = read_s1(p["S1Hand"])
            self.cache[cid] = dict(s1=s1, y=read_label(p["LabelHand"], s1), jrc=read_jrc(p["JRCWaterHand"]),
                                   otsu_given=self._otsu_given(p["S1OtsuLabelHand"]))
        return self.cache[cid]

    @staticmethod
    def _otsu_given(path):
        import rasterio
        with rasterio.open(path) as r:
            return r.read(1) == 1


def tune_band_threshold(chips: Chips, ids, band: int, grid=np.arange(-35, -4.99, 0.25)) -> float:
    """Train karelerinde havuzlanmış IoU'yu en yükselten global dB eşiği (piksel su <=> değer < t)."""
    tp = np.zeros(len(grid)); fp = np.zeros(len(grid)); fn = np.zeros(len(grid))
    for cid in ids:
        c = chips.get(cid)
        m = c["y"] != IGNORE
        v, g = c["s1"][band][m], c["y"][m].astype(bool)
        # her eşik için: tahmin = v < t ; sıralı histogramla hızlı hesap
        hw = np.histogram(v[g], bins=np.r_[-np.inf, grid, np.inf])[0]   # su piksellerinin dağılımı
        hn = np.histogram(v[~g], bins=np.r_[-np.inf, grid, np.inf])[0]  # su olmayanların
        cw, cn = np.cumsum(hw)[:-1], np.cumsum(hn)[:-1]                  # değeri < grid[k] olanlar
        tp += cw; fp += cn; fn += g.sum() - cw
    iou = tp / np.maximum(tp + fp + fn, 1)
    return float(grid[int(np.argmax(iou))])


@torch.no_grad()
def unet_probs(ckpt, chips: Chips, ids, device, tta=True):
    from train import build_model
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["arch"], cfg["encoder"], "none").to(device).eval()
    model.load_state_dict(ck["model"])
    out = {}
    for cid in ids:
        x = torch.from_numpy(normalize(chips.get(cid)["s1"], ck["mean"], ck["std"]))[None].to(device)
        lg = model(x)
        if tta:  # 4 yön (çevirme) ortalaması
            lg = (lg + model(x.flip(3)).flip(3) + model(x.flip(2)).flip(2) + model(x.flip(2, 3)).flip(2, 3)) / 4
        out[cid] = torch.softmax(lg.float(), 1)[0, 1].cpu().numpy()
    return out, dict(epoch=ck["epoch"], protocol=cfg.get("protocol"))


def tune_prob_threshold(probs, chips, ids, grid=np.round(np.arange(0.05, 0.951, 0.05), 2)):
    c = np.zeros((len(grid), 4), np.int64)
    for cid in ids:
        for k, t in enumerate(grid):
            c[k] += counts(probs[cid] >= t, chips.get(cid)["y"])
    ious = [scores(x)["iou"] or 0 for x in c]
    return float(grid[int(np.argmax(ious))]), dict(zip(grid.tolist(), ious))


def evaluate_set(pred_fn, chips: Chips, ids):
    tot, flood, perm = np.zeros(4, np.int64), np.zeros(4, np.int64), np.zeros(4, np.int64)
    by_event, per_chip = {}, []
    for cid in ids:
        c = chips.get(cid)
        pr = pred_fn(cid)
        k = counts(pr, c["y"])
        tot += k
        flood += counts(pr, c["y"], ~c["jrc"])
        perm += counts(pr, c["y"], c["jrc"])
        by_event.setdefault(event_of(cid), np.zeros(4, np.int64))
        by_event[event_of(cid)] += k
        s = scores(k)
        if s["iou"] is not None:
            per_chip.append(dict(chip_id=cid, iou=s["iou"], water_px=int(k[0] + k[2])))
    res = scores(tot)
    res["flood_recall"] = scores(flood)["recall"]
    res["flood_iou"] = scores(flood)["iou"]
    res["perm_recall"] = scores(perm)["recall"]
    res["by_event"] = {e: scores(v) for e, v in sorted(by_event.items())}
    res["per_chip_iou_median"] = float(np.median([d["iou"] for d in per_chip])) if per_chip else None
    res["n_chips"] = len(ids)
    return res, per_chip


def plot_samples(chips, ids, preds: dict, path, title, n=6, seed=0):
    """Her satır: VH (dB), uzman etiketi, her yöntemin hata haritası (mavi TP, kırmızı FP, sarı FN)."""
    ids = [i for i in ids if (chips.get(i)["y"] == 1).any()]
    pick = random.Random(seed).sample(ids, min(n, len(ids)))
    cols = ["VH (dB)", "Etiket"] + list(preds)
    fig, ax = plt.subplots(len(pick), len(cols), figsize=(2.6 * len(cols), 2.6 * len(pick)), squeeze=False)
    for r, cid in enumerate(pick):
        c = chips.get(cid)
        ax[r, 0].imshow(np.clip(c["s1"][VH], -30, -5), cmap="gray")
        lab = np.zeros(c["y"].shape + (3,)); lab[c["y"] == 1] = (0.1, 0.4, 0.9); lab[c["y"] == IGNORE] = (0.6,) * 3
        ax[r, 1].imshow(lab)
        for j, (name, fn) in enumerate(preds.items()):
            p, y = fn(cid).astype(bool), c["y"]
            e = np.ones(y.shape + (3,))
            e[(p) & (y == 1)] = (0.1, 0.4, 0.9); e[(p) & (y == 0)] = (0.9, 0.1, 0.1)
            e[(~p) & (y == 1)] = (1.0, 0.8, 0.0); e[y == IGNORE] = (0.6,) * 3
            ax[r, 2 + j].imshow(e)
        ax[r, 0].set_ylabel(cid, fontsize=7)
        for j in range(len(cols)):
            ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
            if r == 0:
                ax[r, j].set_title(cols[j], fontsize=9)
    fig.suptitle(f"{title}  —  mavi: doğru su, kırmızı: yanlış alarm, sarı: kaçırılan su, gri: veri yok",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--protocol", default="official")
    p.add_argument("--methods", nargs="+", default=["jrc", "otsu_vh", "otsu_given", "thr_vh", "thr_vv", "unet"])
    p.add_argument("--ckpt")
    p.add_argument("--out", required=True)
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    sp = protocol_split(pd.read_csv(Path(a.splits) / "chips.csv"), a.protocol)
    eval_sets = [k for k in sp if k not in ("train",)]
    chips = Chips(a.data)

    preds, info = {}, {}
    if "jrc" in a.methods:
        preds["jrc"] = lambda cid: chips.get(cid)["jrc"]
    if "otsu_vh" in a.methods:
        preds["otsu_vh"] = lambda cid: chips.get(cid)["s1"][VH] < otsu(chips.get(cid)["s1"][VH])
    if "otsu_given" in a.methods:
        preds["otsu_given"] = lambda cid: chips.get(cid)["otsu_given"]
    for name, band in (("thr_vh", VH), ("thr_vv", VV)):
        if name in a.methods:
            t = tune_band_threshold(chips, sp["train"], band)
            info[name] = dict(threshold_db=t, tuned_on="train")
            preds[name] = (lambda b, t: (lambda cid: chips.get(cid)["s1"][b] < t))(band, t)
            print(f"{name}: train'de seçilen eşik {t:.2f} dB")
    if "unet" in a.methods:
        if not a.ckpt:
            raise SystemExit("unet için --ckpt gerekli")
        ids = sorted(set(sum((sp[k] for k in eval_sets), [])))
        probs, meta = unet_probs(a.ckpt, chips, ids, device, tta=not a.no_tta)
        t, curve = tune_prob_threshold(probs, chips, sp["val"])
        info["unet"] = dict(threshold=t, tuned_on="val", val_curve=curve, **meta)
        info["unet@0.5"] = dict(threshold=0.5)
        preds["unet@0.5"] = lambda cid: probs[cid] >= 0.5
        preds["unet"] = lambda cid: probs[cid] >= t
        print(f"unet: val'de seçilen olasılık eşiği {t}")

    results, rows = {}, []
    for s in eval_sets:
        results[s] = {}
        for name, fn in preds.items():
            r, per_chip = evaluate_set(fn, chips, sp[s])
            results[s][name] = r
            pd.DataFrame(per_chip).to_csv(out / f"per_chip_{s}_{name}.csv", index=False)
            rows.append(dict(set=s, method=name, iou=r["iou"], precision=r["precision"], recall=r["recall"],
                             f1=r["f1"], flood_recall=r["flood_recall"], perm_recall=r["perm_recall"],
                             chip_iou_median=r["per_chip_iou_median"], n=r["n_chips"]))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "summary.csv", index=False)
    save_json(dict(protocol=a.protocol, methods=info, results=results, tta=not a.no_tta), out / "metrics.json")
    with pd.option_context("display.width", 160):
        print(tab.round(3).to_string(index=False))
    if a.samples:
        show = {k: v for k, v in preds.items() if k in ("otsu_vh", "thr_vh", "unet")}
        for s in eval_sets:
            if s != "val" and show:
                plot_samples(chips, sp[s], show, out / f"samples_{s}.png", f"{a.protocol} / {s}", n=a.samples)
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
