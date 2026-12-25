"""Tespitleri katalogla krater bazında eşleştirip değerlendirir; boyut-frekans dağılımı (SFD) çizer.

Eşleştirme küre üzerinde yapılır (piksel uzayında değil), böylece sonuç
izdüşümden bağımsızdır. Bir tespit ile katalog krateri şu iki koşul
sağlanırsa eşleşir:
    merkez uzaklığı          <= --center-tol * D_katalog
    |D_tespit - D_katalog|   <= --diam-tol   * D_katalog
Eşleştirme açgözlüdür: tespitler skora göre azalan sırada işlenir, her katalog
krateri en fazla bir kez eşleşir.

Değerlendirme alanı: --split-csv verilirse sadece o kümedeki karoların
kapsadığı pikseller. Hem tespitler hem katalog bu alana ve --min-diam-km
eşiğine göre aynı şekilde filtrelenir.

Örnek:
    python src/evaluate.py --pred results/yolo_preds.csv --gt data/processed/craters_gt.csv \
        --raster data/raw/themis_region.tif --split-csv data/processed/split.csv --split test \
        --min-diam-km 1.5 --out results/yolo_eval
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from common import Projector, lonlat_to_unit, save_json  # noqa: E402

DEFAULT_BINS = (1.5, 3.0, 5.0, 10.0, 20.0, 50.0, 1e9)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True, help="infer_large.py / hough_baseline.py çıktısı")
    p.add_argument("--gt", required=True, help="make_labels.py craters_gt.csv")
    p.add_argument("--raster", required=True, help="Alan hesabı ve piksel->coğrafi dönüşüm için")
    p.add_argument("--out", required=True, help="Çıktı klasörü (rapor + grafikler)")
    p.add_argument("--split-csv")
    p.add_argument("--split", default="test")
    p.add_argument("--min-diam-km", type=float, default=1.5,
                   help="Katalog tamlık sınırının üstünde tut (Robbins için >= ~1 km)")
    p.add_argument("--center-tol", type=float, default=0.25)
    p.add_argument("--diam-tol", type=float, default=0.25)
    p.add_argument("--boundary", choices=("strict", "ignore"), default="strict",
                   help="strict: çap eşiği katalog ve tespitlere ayrı ayrı. ignore: eşleştirme eşiksiz, eşik yalnızca "
                        "katalog çapına; eşiğin altındaki bir kraterle eşleşen tespit ne TP ne FP sayılır")
    p.add_argument("--score-thr", type=float, default=None,
                   help="Sabit eşik; boşsa F1'i en yüksek yapan eşik seçilir")
    p.add_argument("--bins", type=float, nargs="+", default=list(DEFAULT_BINS))
    p.add_argument("--label", default="model", help="Grafik lejantındaki ad")
    return p.parse_args()


def region_mask(split_csv, split, width, height, cell=16):
    """Değerlendirme alanını kaba bir ızgarada temsil eder (cell px çözünürlük)."""
    mw, mh = int(np.ceil(width / cell)), int(np.ceil(height / cell))
    mask = np.zeros((mh, mw), bool)
    if split_csv is None:
        mask[:] = True
        return mask, cell
    s = pd.read_csv(split_csv)
    s = s[s["split"] == split]
    if s.empty:
        raise ValueError(f"'{split}' kümesinde karo yok")
    for _, t in s.iterrows():
        r0, c0, n = int(t["row0"]), int(t["col0"]), int(t["size"])
        mask[r0 // cell:(r0 + n) // cell, c0 // cell:(c0 + n) // cell] = True
    return mask, cell


def in_mask(mask, cell, cx, cy):
    ix = np.clip((np.asarray(cx) // cell).astype(int), 0, mask.shape[1] - 1)
    iy = np.clip((np.asarray(cy) // cell).astype(int), 0, mask.shape[0] - 1)
    inside = (np.asarray(cx) >= 0) & (np.asarray(cy) >= 0)
    return inside & mask[iy, ix]


def mask_area_km2(proj, mask, cell):
    rows, cols = np.nonzero(mask)
    return float(proj.cell_area_km2(cols * cell, rows * cell, (cols + 1) * cell, (rows + 1) * cell).sum())


def match(pred, gt, center_tol, diam_tol, radius_m):
    """Açgözlü eşleştirme. Dönüş: pred için eşleşen gt indeksi (-1 = FP)."""
    if len(pred) == 0 or len(gt) == 0:
        return np.full(len(pred), -1)
    R_km = radius_m / 1000.0
    gu = lonlat_to_unit(gt["lon"].to_numpy(), gt["lat"].to_numpy())
    pu = lonlat_to_unit(pred["lon"].to_numpy(), pred["lat"].to_numpy())
    gD = gt["diam_km"].to_numpy()
    pD = pred["diam_km"].to_numpy()
    tree = cKDTree(gu)
    # Aday arama yarıçapı: D_gt <= D_pred / (1 - diam_tol) üst sınırından
    max_gD = pD / max(1 - diam_tol, 1e-3)
    search = 2 * np.sin(np.minimum(center_tol * max_gD / R_km, np.pi) / 2)  # kiriş uzunluğu
    used = np.zeros(len(gt), bool)
    out = np.full(len(pred), -1)
    for i in np.argsort(-pred["score"].to_numpy(), kind="stable"):
        cand = tree.query_ball_point(pu[i], search[i])
        best, best_d = -1, np.inf
        for j in cand:
            if used[j]:
                continue
            ang = 2 * np.arcsin(min(np.linalg.norm(pu[i] - gu[j]) / 2, 1.0))
            dist_km = ang * R_km
            if dist_km <= center_tol * gD[j] and abs(pD[i] - gD[j]) <= diam_tol * gD[j]:
                nd = dist_km / gD[j]
                if nd < best_d:
                    best, best_d = j, nd
        if best >= 0:
            used[best] = True
            out[i] = best
    return out


def match_ignore(pred, gt, min_d, center_tol, diam_tol, radius_m):
    """Eşik sınırında yapay hata üretmeyen eşleştirme (COCO'daki "ignore" mantığı).

    Bütün tespitler bütün katalogla eşleştirilir. Sonra:
      katalog çapı >= min_d ile eşleşen            -> TP
      katalog çapı <  min_d ile eşleşen            -> sayılmaz
      eşleşmeyen ve tespit çapı >= min_d           -> FP
      eşleşmeyen ve tespit çapı <  min_d           -> sayılmaz
    """
    m = match(pred, gt, center_tol, diam_tol, radius_m)
    big = (gt["diam_km"] >= min_d).to_numpy()
    hit = m >= 0
    keep = np.where(hit, big[m] if len(gt) else False, (pred["diam_km"] >= min_d).to_numpy())
    new = np.cumsum(big) - 1                       # süzülmüş katalogdaki yeni indeks
    m2 = np.where(hit, new[m] if len(gt) else -1, -1)
    return pred[keep].reset_index(drop=True), gt[big].reset_index(drop=True), m2[keep]


def pr_curve(scores, is_tp, n_gt):
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(n_gt, 1)
    # Tüm noktalı (all-point) interpolasyonlu AP
    mrec = np.concatenate([[0], rec, [rec[-1] if len(rec) else 0]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
    return scores[order], prec, rec, ap


def cumulative_sfd(d, area):
    d = np.sort(np.asarray(d))[::-1]
    return d, np.arange(1, len(d) + 1) / area


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(args.pred)
    gt = pd.read_csv(args.gt)

    with rasterio.open(args.raster) as src:
        proj = Projector(src)
        mask, cell = region_mask(args.split_csv, args.split, src.width, src.height)
        area = mask_area_km2(proj, mask, cell)

    gt = gt[in_mask(mask, cell, gt["cx"], gt["cy"])].reset_index(drop=True)
    pred = pred[in_mask(mask, cell, pred["cx"], pred["cy"])].reset_index(drop=True)
    if args.boundary == "strict":
        gt = gt[gt["diam_km"] >= args.min_diam_km].reset_index(drop=True)
        pred = pred[pred["diam_km"] >= args.min_diam_km].reset_index(drop=True)
        m = match(pred, gt, args.center_tol, args.diam_tol, proj.radius_m)
    else:
        pred, gt, m = match_ignore(pred, gt, args.min_diam_km, args.center_tol, args.diam_tol, proj.radius_m)
    is_tp = m >= 0
    print(f"Değerlendirme alanı: {area:,.0f} km²  |  katalog: {len(gt):,}  |  tespit: {len(pred):,}")
    sc, prec, rec, ap = pr_curve(pred["score"].to_numpy(), is_tp, len(gt))

    if args.score_thr is not None:
        thr = args.score_thr
    elif len(sc):
        f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        thr = float(sc[int(np.argmax(f1s))])
    else:
        thr = 0.0
    sel = pred["score"].to_numpy() >= thr
    tp, fp = int((is_tp & sel).sum()), int((~is_tp & sel).sum())
    fn = len(gt) - tp
    P = tp / max(tp + fp, 1)
    R = tp / max(len(gt), 1)
    F1 = 2 * P * R / max(P + R, 1e-9)

    matched = pred[is_tp & sel].copy()
    gm = gt.iloc[m[is_tp & sel]].reset_index(drop=True)
    rel_diam_err = (matched["diam_km"].to_numpy() - gm["diam_km"].to_numpy()) / gm["diam_km"].to_numpy()
    cu = lonlat_to_unit(matched["lon"].to_numpy(), matched["lat"].to_numpy())
    gu = lonlat_to_unit(gm["lon"].to_numpy(), gm["lat"].to_numpy())
    cdist = 2 * np.arcsin(np.clip(np.linalg.norm(cu - gu, axis=1) / 2, 0, 1)) * proj.radius_m / 1000
    norm_center = cdist / gm["diam_km"].to_numpy() if len(gm) else np.array([])

    # Çap aralıklarına göre recall (katalog çapına göre) ve precision (tespit çapına göre)
    bins = sorted(args.bins)
    if args.min_diam_km < bins[0]:
        bins = [args.min_diam_km] + bins
    gt_matched = np.zeros(len(gt), bool)
    gt_matched[m[is_tp & sel]] = True
    per_bin = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        g = gt["diam_km"].between(lo, hi, inclusive="left").to_numpy()
        pp = (pred["diam_km"].between(lo, hi, inclusive="left").to_numpy()) & sel
        per_bin.append(dict(bin=f"[{lo:g}, {hi:g})", n_gt=int(g.sum()),
                            recall=float(gt_matched[g].mean()) if g.any() else None,
                            n_pred=int(pp.sum()),
                            precision=float(is_tp[pp].mean()) if pp.any() else None))

    report = dict(label=args.label, area_km2=area, n_gt=len(gt), n_pred_total=len(pred),
                  score_threshold=thr, tp=tp, fp=fp, fn=fn, precision=P, recall=R, f1=F1, ap=ap,
                  median_rel_diam_err=float(np.median(rel_diam_err)) if len(rel_diam_err) else None,
                  median_abs_rel_diam_err=float(np.median(np.abs(rel_diam_err))) if len(rel_diam_err) else None,
                  median_center_offset_over_D=float(np.median(norm_center)) if len(norm_center) else None,
                  per_bin=per_bin,
                  params=dict(min_diam_km=args.min_diam_km, center_tol=args.center_tol, diam_tol=args.diam_tol, boundary=args.boundary,
                              split=args.split if args.split_csv else "all"))
    save_json(report, out / "report.json")
    # selected = seçilen eşiğin üstünde; FP = selected & ~tp
    pred.assign(matched_gt=m, tp=is_tp, selected=sel).to_csv(out / "matches.csv", index=False)
    gt.assign(detected=gt_matched).to_csv(out / "gt_matches.csv", index=False)  # FN = ~detected

    print(f"Eşik {thr:.3f}: P={P:.3f} R={R:.3f} F1={F1:.3f}  (TP {tp}, FP {fp}, FN {fn})  AP={ap:.3f}")
    print(pd.DataFrame(per_bin).to_string(index=False))
    if report["median_rel_diam_err"] is not None:
        print(f"Medyan göreli çap hatası: {report['median_rel_diam_err']:+.3f}  "
              f"| medyan merkez kayması / D: {report['median_center_offset_over_D']:.3f}")

    # --- Grafikler ---
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    ax[0].plot(rec, prec, lw=1.5)
    ax[0].scatter([R], [P], c="k", zorder=3, label=f"eşik={thr:.2f}")
    ax[0].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
              title=f"PR eğrisi ({args.label}), AP={ap:.3f}")
    ax[0].legend()

    if len(gt):
        d, n = cumulative_sfd(gt["diam_km"], area)
        ax[1].step(d, n, where="post", label=f"Katalog (N={len(gt)})", lw=2)
    if sel.any():
        d, n = cumulative_sfd(pred.loc[sel, "diam_km"], area)
        ax[1].step(d, n, where="post", label=f"{args.label} (N={int(sel.sum())})", lw=1.5)
    ax[1].set(xscale="log", yscale="log", xlabel="Çap D (km)", ylabel="N(≥D) / km²",
              title="Kümülatif boyut-frekans dağılımı")
    ax[1].grid(True, which="both", alpha=0.3)
    ax[1].legend()

    if len(rel_diam_err):
        ax[2].scatter(gm["diam_km"], matched["diam_km"], s=6, alpha=0.5)
        lim = [args.min_diam_km * 0.8, max(gm["diam_km"].max(), matched["diam_km"].max()) * 1.2]
        ax[2].plot(lim, lim, "k--", lw=1)
        ax[2].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Katalog çapı (km)",
                  ylabel="Tahmin edilen çap (km)", title="Çap tahmini (eşleşen kraterler)")
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    for a_ in ax[1:]:  # log eksenlerde ara etiketler üst üste biniyor; sadece ana etiketler
        for axis in (a_.xaxis, a_.yaxis) if a_ is ax[2] else (a_.xaxis,):
            axis.set_major_formatter(ScalarFormatter())
            axis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=130)
    print(f"Rapor: {out / 'report.json'}  |  grafik: {out / 'evaluation.png'}")


if __name__ == "__main__":
    main()
