"""Sen1Floods11 v1.1'in elle etiketlenmiş kısmını Google Cloud Storage'dan indirir (~0.7 GB).

Kova herkese açık; gsutil ya da hesap gerekmez, düz HTTPS kullanılır.
İndirilen klasörler: S1Hand (Sentinel-1 VV/VH, dB), LabelHand (uzman etiketi), S1OtsuLabelHand,
JRCWaterHand (kalıcı su), flood_handlabeled (resmi bölme listeleri) ve olay meta verisi.
Tamamlanmış dosyalar (boyutu tutan) atlanır; yarıda kalırsa tekrar çalıştırın.

Kaynak: Bonafilia ve ark., "Sen1Floods11", CVPR Workshops 2020. Lisans koşulları için veri setinin GitHub deposuna bakın.

Örnek:
    python src/download_data.py --out data/sen1floods11
"""
from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "sen1floods11"
PREFIXES = {  # kovadaki önek -> yerel klasör
    "v1.1/data/flood_events/HandLabeled/S1Hand/": "S1Hand",
    "v1.1/data/flood_events/HandLabeled/LabelHand/": "LabelHand",
    "v1.1/data/flood_events/HandLabeled/S1OtsuLabelHand/": "S1OtsuLabelHand",
    "v1.1/data/flood_events/HandLabeled/JRCWaterHand/": "JRCWaterHand",
    "v1.1/splits/flood_handlabeled/": "flood_handlabeled",
    "v1.1/Sen1Floods11_Metadata.geojson": "",
}


def _ctx():
    caf = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    return ssl.create_default_context(cafile=caf) if caf else ssl.create_default_context()


def _open(url, retries=6):
    for i in range(retries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "sen1floods11-dl"}),
                                          context=_ctx(), timeout=120)
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(2 ** i)
            print(f"  [tekrar {i + 1}] {e}", file=sys.stderr)


def list_objects(prefix):
    items, token = [], None
    while True:
        q = {"prefix": prefix, "fields": "items(name,size),nextPageToken", "maxResults": "1000"}
        if token:
            q["pageToken"] = token
        with _open(f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?" + urllib.parse.urlencode(q)) as r:
            d = json.load(r)
        items += [(o["name"], int(o["size"])) for o in d.get("items", []) if not o["name"].endswith("/")]
        token = d.get("nextPageToken")
        if not token:
            return items


def fetch(name, size, dest: Path):
    if dest.exists() and dest.stat().st_size == size:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with _open(f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(name)}") as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if tmp.stat().st_size != size:
        raise IOError(f"Eksik indirme: {name}")
    tmp.replace(dest)
    return size


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="Deneme için klasör başına en fazla N dosya")
    a = p.parse_args()
    out = Path(a.out)
    jobs = []
    for prefix, sub in PREFIXES.items():
        objs = list_objects(prefix)
        if a.limit and sub not in ("flood_handlabeled", ""):
            objs = sorted(objs)[:a.limit]
        jobs += [(n, s, out / sub / Path(n).name) for n, s in objs]
    total = sum(s for _, s, _ in jobs)
    print(f"{len(jobs)} dosya, {total / 1e9:.2f} GB")
    done = got = 0
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(fetch, *j) for j in jobs]):
            got += fut.result(); done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)}  {got / 1e9:.2f} GB  {got / 1e6 / max(time.time() - t0, 1e-6):.1f} MB/s",
                      flush=True)
    print(f"Tamamlandı: {out}")


if __name__ == "__main__":
    main()
