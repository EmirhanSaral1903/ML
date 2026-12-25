"""HiRISE DTM (etiket) ve CTX DTM + ortofoto (girdi) çiftlerinden 20 m'lik eğitim ızgaraları üretir.

Ham dosyalar diske inmez; bulut-optimize GeoTIFF'lerden yalnızca gereken pencere okunur.
Her saha için:
  1. HiRISE DTM'i kapsayan CTX DTM'i bulunur (USGS STAC).
  2. HiRISE ~5 m'ye ortalanır, CTX'e göre yatay kayması bulunup düzeltilir.
  3. ~5 m ızgarada eğim hesaplanır; her 20 m hücrede eğimi eşiği aşan alt hücre oranı etikettir.

Örnek:
    python src/build_dataset.py --out data/sites --n-sites 48 --seed 0
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds

from geo import FINE, block_mean, find_shift, slope_deg

STAC = "https://stac.astrogeology.usgs.gov/api/collections"
BUCKET = "https://astrogeo-ard.s3.us-west-2.amazonaws.com/"
R_MARS = 3396190.0
PAD = 60          # eş-kayıt araması: ±60 hücre (~±1.2 km)
KEEP = 16         # girdinin saklanan kenar payı (öznitelik pencereleri için)
GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
            GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", GDAL_HTTP_TIMEOUT="60")


def get(url, **kw):
    for k in range(4):
        try:
            r = requests.get(url, timeout=60, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if k == 3:
                raise


def list_hirise() -> dict[str, dict]:
    """STAC kaydı (konum, çözünürlük) + kovadaki gerçek dosya yolu.

    STAC'taki bazı bağlantılar kovada olmayan yollara gidiyor (404); bu yüzden yol, kovanın
    kendi listesinden alınır.
    """
    keys, tok = {}, None
    while True:
        q = {"list-type": 2, "prefix": "mars/mro/hirise/controlled/dtm/", "max-keys": 1000}
        if tok:
            q["continuation-token"] = tok
        t = get(BUCKET, params=q).text
        for k in re.findall(r"<Key>([^<]+)</Key>", t):
            if re.search(r"/DT\w+\.tif$", k) and "hillshade" not in k:
                keys[Path(k).stem] = k
        m = re.search(r"<NextContinuationToken>([^<]+)", t)
        if not m:
            break
        tok = m.group(1)
    items, url = {}, f"{STAC}/mro_hirise_socet_dtms/items?limit=100"
    while url:
        d = get(url).json()
        for f in d["features"]:
            if f["id"] in keys:
                items[f["id"]] = dict(bbox=f["bbox"], gsd=f["properties"].get("gsd") or 0, key=keys[f["id"]])
        url = next((l["href"] for l in d["links"] if l["rel"] == "next"), None)
    return items


def pick_sites(items, max_lat, min_sep_deg, seed):
    """Aralarında en az min_sep_deg açısal mesafe olan sahalar (rastgele sırayla, açgözlü seçim)."""
    names = sorted(n for n, v in items.items() if 0.9 < v["gsd"] < 1.2)
    xyz, out = [], []
    for i in np.random.default_rng(seed).permutation(len(names)):
        b = items[names[i]]["bbox"]
        lon, lat = np.radians((b[0] + b[2]) / 2), np.radians((b[1] + b[3]) / 2)
        if abs(np.degrees(lat)) > max_lat or b[2] - b[0] > 2:
            continue
        v = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        if xyz and np.degrees(np.arccos(np.clip(np.array(xyz) @ v, -1, 1))).min() < min_sep_deg:
            continue
        xyz.append(v); out.append(names[i])
    return out


def ctx_candidates(bbox, k=3):
    w, s, e, n = bbox
    d = get(f"{STAC}/mro_ctx_controlled_usgs_dtms/items", params={"limit": 50, "bbox": f"{w},{s},{e},{n}"}).json()
    c = []
    for f in d.get("features", []):
        a, b = f["assets"], f["bbox"]
        dem = a.get("dtm") or a.get("dem")
        if dem is None or "orthoimage" not in a:
            continue
        ov = max(0, min(e, b[2]) - max(w, b[0])) * max(0, min(n, b[3]) - max(s, b[1])) / ((e - w) * (n - s))
        c.append((round(ov, 3), f["id"], dem["href"], a["orthoimage"]["href"]))
    return sorted(c, reverse=True)[:k]


def vsi(url):
    return "/vsicurl/" + url.replace("s3-us-west-2", "s3.us-west-2")


def read_float(src, **kw):
    a = src.read(1, masked=True, **kw).astype("float32")
    a = a.filled(np.nan)
    a[np.abs(a) > 1e5] = np.nan
    return a


def build_site(name, item, out: Path, min_corr=0.7):
    f = out / f"{name}.npz"
    if f.exists():
        return json.loads(str(np.load(f)["meta"]))
    cands = [c for c in ctx_candidates(item["bbox"]) if c[0] > 0.5]
    if not cands:
        return dict(site=name, status="CTX yok")
    with rasterio.Env(**GDAL):
        # 2 m'lik ara katman, 1 m'nin 2x2 ortalamasına eşdeğer; indirme 4 kat azalır
        with rasterio.open(vsi(BUCKET + item["key"]), overview_level=0) as s:
            hz, ht, hcrs, hb = read_float(s), s.transform, s.crs, s.bounds
        best = None
        for ov, cid, dem, ortho in cands:
            with rasterio.open(vsi(dem)) as s:
                w = from_bounds(*hb, transform=s.transform)
                r0, c0 = int(np.floor(w.row_off)), int(np.floor(w.col_off))
                r1, c1 = int(np.ceil(w.row_off + w.height)), int(np.ceil(w.col_off + w.width))
                w = Window(c0 - PAD, r0 - PAD, c1 - c0 + 2 * PAD, r1 - r0 + 2 * PAD)
                cz = read_float(s, window=w, boundless=True, fill_value=s.nodata)
                ct, ccrs, res = s.window_transform(w), s.crs, s.res[0]
            v = float(np.isfinite(cz).mean())
            if best is None or v > best[0] + 0.02:
                best = (v, cid, cz, ct, ccrs, res, ortho, dem)
        _, cid, cz, ct, ccrs, res, ortho, _ = best
        with rasterio.open(vsi(ortho)) as s:      # ortofoto DTM ile aynı ızgaraya ortalanır
            co = np.full(cz.shape, np.nan, "float32")
            reproject(rasterio.band(s, 1), co, dst_transform=ct, dst_crs=ccrs, dst_nodata=np.nan,
                      resampling=Resampling.average)
    core = (cz.shape[0] - 2 * PAD, cz.shape[1] - 2 * PAD)
    t0 = ct * Affine.translation(PAD, PAD)

    def fine(dr, dc):
        """HiRISE'ı ince ızgaraya ortalar; (dr, dc) CTX hücresi cinsinden HiRISE'a uygulanacak kayma."""
        z = np.full((core[0] * FINE, core[1] * FINE), np.nan, "float32")
        src_t = Affine.translation(dc * res, -dr * res) * ht
        reproject(hz, z, src_transform=src_t, src_crs=hcrs, dst_transform=t0 * Affine.scale(1 / FINE), dst_crs=ccrs,
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average)
        return z

    dr, dc, corr, edge = find_shift(cz, block_mean(fine(0, 0)), PAD)
    z5 = fine(dr, dc)
    rr, rc, corr2, _ = find_shift(cz[PAD - 3:3 - PAD, PAD - 3:3 - PAD], block_mean(z5), 3)          # düzeltme sonrası artık kayma
    lat = np.degrees((t0 * (0, core[0] / 2))[1] / R_MARS)
    k = np.cos(np.radians(lat))
    s5 = slope_deg(z5, res / FINE * k, res / FINE)
    ok = np.isfinite(s5)
    lab = {}
    for d in (10, 15, 20, 25):
        lab[f"frac{d}"] = block_mean(np.where(ok, s5 > d, np.nan)).astype("float32")
    c = (slice(PAD, -PAD),) * 2
    dz = block_mean(z5) - cz[c]
    meta = dict(site=name, ctx=cid, lon=round((item["bbox"][0] + item["bbox"][2]) / 2, 3), lat=round(lat, 3), res=res,
                shift_n_m=round(-dr * res, 1), shift_e_m=round(dc * res * k, 1), corr=round(corr2, 3),
                resid_cells=round(float(np.hypot(rr, rc)), 2),
                nmad_m=round(float(1.4826 * np.nanmedian(np.abs(dz - np.nanmedian(dz)))), 2))
    valid = np.isfinite(lab["frac15"]) & np.isfinite(cz[c]) & np.isfinite(co[c]) & (co[c] != 0)
    meta.update(n_cells=int(valid.sum()), haz=round(float((lab["frac15"][valid] >= 0.1).mean()), 4) if valid.any() else 0)
    meta["status"] = ("arama sınırında" if edge else "düşük korelasyon" if corr2 < min_corr else
                      "artık kayma" if meta["resid_cells"] > 0.5 else "az geçerli hücre" if valid.sum() < 20000 else "ok")
    # CTX girdisi KEEP kadar geniş saklanır: komşuluk öznitelikleri kenarda bozulmaz
    x = (slice(PAD - KEEP, KEEP - PAD),) * 2
    np.savez_compressed(f, meta=json.dumps(meta), dem=cz[x], ortho=co[x], valid=valid,
                        **{a: (b * FINE * FINE).round().astype("float32") for a, b in lab.items()},
                        slope5=block_mean(s5).astype("float32"))
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/sites")
    p.add_argument("--n-sites", type=int, default=48)
    p.add_argument("--max-lat", type=float, default=50)
    p.add_argument("--min-sep", type=float, default=5.0, help="Sahalar arası en az açısal mesafe (derece; 5° ~ 296 km)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    idx = out.parent / "hirise_index.json"
    if not idx.exists():
        idx.write_text(json.dumps(list_hirise()))
    items = json.loads(idx.read_text())
    names = pick_sites(items, a.max_lat, a.min_sep, a.seed)
    print(f"{len(items)} HiRISE DTM, {len(names)} aday saha", flush=True)

    def job(n):
        try:
            m = build_site(n, items[n], out)
        except Exception as e:                                  # tek bozuk dosya bütün işi durdurmasın
            m = dict(site=n, status=f"hata: {type(e).__name__}: {str(e)[:80]}")
        print(m["status"], n, m.get("corr"), m.get("haz"), flush=True)
        return m

    rows = []
    with ThreadPoolExecutor(a.workers) as ex:
        for i in range(0, len(names), a.workers * 2):
            rows += ex.map(job, names[i:i + a.workers * 2])
            if sum(r["status"] == "ok" for r in rows) >= a.n_sites:
                break
    d = pd.DataFrame(rows)
    d.to_csv(out.parent / "sites_all.csv", index=False)
    ok = d[d.status == "ok"].head(a.n_sites)
    ok.to_csv(out.parent / "sites.csv", index=False)
    print(d.status.str.split(":").str[0].value_counts().to_string(), f"\nkullanılan saha: {len(ok)}")


if __name__ == "__main__":
    main()
