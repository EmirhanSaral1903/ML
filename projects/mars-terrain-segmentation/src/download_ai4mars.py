"""AI4Mars veri setinden sadece Curiosity (MSL) Navcam kısmını indirir.

Kaynak: Zenodo kaydı 15995036, `ai4mars-dataset-merged-0.6.zip` (16.2 GB, CC-BY-4.0).
Zip dosyasının tamamı indirilmez: Zenodo HTTP range isteklerini desteklediği için
zip'in içindekiler listesi okunur ve sadece seçilen klasörlerdeki dosyalar tek tek
çekilip açılır. MSL Navcam için toplam ~6.1 GB.

İndirilen klasörler (varsayılan):
    msl/ncam/images/edr/       görüntüler (1024x1024, gri, JPG)
    msl/ncam/images/mxy/       rover maskesi
    msl/ncam/images/rng-30m/   30 m menzil maskesi
    msl/ncam/labels/train/     kitle kaynaklı birleştirilmiş etiketler
    msl/ncam/labels/test/      uzman (JPL) etiketleri: min1/min2/min3

Örnek:
    python src/download_ai4mars.py --out data/ai4mars                 # tamamı (~6.1 GB)
    python src/download_ai4mars.py --out data/ai4mars_small --limit 300  # test için küçük alt küme

--limit verildiğinde: rastgele N eğitim etiketi + tüm test etiketlerinden en fazla N/4
tanesi ve bunların görüntüleri/maskeleri indirilir.
Yarıda kesilirse tekrar çalıştır: var olan ve boyutu doğru dosyalar atlanır.
"""
from __future__ import annotations

import argparse
import io
import os
import random
import ssl
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://zenodo.org/api/records/15995036/files/ai4mars-dataset-merged-0.6.zip/content"
ROOT = "ai4mars-dataset-merged-0.6/"
UA = {"User-Agent": "ai4mars-subset-downloader/1.0"}


def _ctx():
    cafile = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    return ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()


def _get(url, headers, retries=8):
    """Zenodo istek sınırı aşılınca 429 döner: Retry-After kadar (yoksa artan sürede) bekleyip tekrar dener."""
    import urllib.error
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={**UA, **headers})
            with urllib.request.urlopen(req, context=_ctx(), timeout=120) as r:
                return r.read(), r.geturl()
        except Exception as e:
            if i == retries - 1:
                raise
            wait = 2 ** i * 2
            if isinstance(e, urllib.error.HTTPError) and e.code == 429:
                ra = e.headers.get("Retry-After")
                wait = max(float(ra) if ra and ra.replace(".", "", 1).isdigit() else 30.0, wait) + random.random() * 5
            if i >= 1:
                print(f"  [tekrar {i + 1}, {wait:.0f} s] {e}", file=sys.stderr)
            time.sleep(wait)


class HTTPRangeFile(io.RawIOBase):
    """Uzak bir dosyayı HTTP Range istekleriyle seekable bir dosya gibi okur."""

    def __init__(self, url):
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, context=_ctx(), timeout=60) as r:
            self.url = r.geturl()
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        data, _ = _get(self.url, {"Range": f"bytes={self.pos}-{end}"})
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def fetch_member(url, info: zipfile.ZipInfo, dest: Path):
    """Tek bir zip üyesini range isteğiyle çekip açar (zip'i baştan okumadan)."""
    import struct
    import zlib
    # Yerel dosya başlığı: 30 bayt + dosya adı + ekstra alan. Ekstra alanın uzunluğu yalnızca
    # yerel başlıkta yazar; tek istekte başlık + veri + SLACK bayt pay alınır (istek sayısı yarıya iner).
    SLACK = 512
    off = info.header_offset
    need = 30 + len(info.filename.encode()) + SLACK + info.compress_size
    buf, _ = _get(url, {"Range": f"bytes={off}-{off + need - 1}"})
    n_name, n_extra = struct.unpack("<HH", buf[26:30])
    s = 30 + n_name + n_extra
    if s + info.compress_size <= len(buf):
        raw = buf[s:s + info.compress_size]
    else:  # ekstra alan beklenenden uzun: veriyi ayrıca çek
        raw, _ = _get(url, {"Range": f"bytes={off + s}-{off + s + info.compress_size - 1}"}) if info.compress_size \
            else (b"", None)
    if info.compress_type == zipfile.ZIP_STORED:
        data = raw
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(raw, -15)
    else:
        raise ValueError(f"Desteklenmeyen sıkıştırma: {info.compress_type}")
    if len(data) != info.file_size or (zlib.crc32(data) & 0xFFFFFFFF) != info.CRC:
        raise IOError(f"Bozuk indirme: {info.filename}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return len(data)


def stem_of(name: str) -> str:
    """Etiket/görüntü adından ortak kök: NLA_<sclk>EDR_..._M1 biçimi."""
    s = Path(name).stem.replace("_merged", "")
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="Çıktı klasörü; içinde msl/ncam/... yapısı oluşur")
    p.add_argument("--limit", type=int, default=None, help="Küçük alt küme: N eğitim etiketi")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4,
                   help="Paralel indirme sayısı. Zenodo çok paralel isteği 429 ile reddeder; 4 üstü önerilmez")
    p.add_argument("--url", default=URL)
    a = p.parse_args()

    print("Zip içindekiler listesi okunuyor (birkaç istek)...")
    rf = HTTPRangeFile(a.url)
    z = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20))
    infos = [i for i in z.infolist() if not i.is_dir()]
    url = rf.url
    pre = ROOT + "msl/ncam/"
    ncam = [i for i in infos if i.filename.startswith(pre)]
    train = [i for i in ncam if i.filename.startswith(pre + "labels/train/")]
    test = [i for i in ncam if i.filename.startswith(pre + "labels/test/")]
    imgs = {stem_of(i.filename): i for i in ncam if i.filename.startswith(pre + "images/edr/")}
    mxy = {stem_of(i.filename).replace("MXY", "EDR"): i for i in ncam if "/images/mxy/" in i.filename}
    rng = {stem_of(i.filename).replace("RNG", "EDR"): i for i in ncam if "/images/rng-30m/" in i.filename}
    docs = [i for i in infos if i.filename.count("/") == 1]  # info.md, label_keys.json ...

    if a.limit:
        rnd = random.Random(a.seed)
        train = rnd.sample(train, min(a.limit, len(train)))
        test_stems = sorted({stem_of(i.filename) for i in test})
        keep = set(rnd.sample(test_stems, min(max(a.limit // 4, 1), len(test_stems))))
        test = [i for i in test if stem_of(i.filename) in keep or i.filename.endswith(".txt")]

    stems = {stem_of(i.filename) for i in train + test if i.filename.endswith(".png")}
    sel = list(train) + list(test) + docs
    missing = 0
    for s in sorted(stems):
        if s in imgs:
            sel.append(imgs[s])
        else:
            missing += 1
        for d in (mxy, rng):
            if s in d:
                sel.append(d[s])
    total = sum(i.compress_size for i in sel)
    print(f"Seçilen: {len(sel):,} dosya, {total / 1e9:.2f} GB (sıkıştırılmış). "
          f"Etiketi olup görüntüsü bulunmayan: {missing}")

    out = Path(a.out)
    todo = []
    for i in sel:
        dest = out / i.filename[len(ROOT):]
        if dest.exists() and dest.stat().st_size == i.file_size:
            continue
        todo.append((i, dest))
    print(f"İndirilecek: {len(todo):,} (zaten var: {len(sel) - len(todo):,})")
    done, nbytes, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch_member, url, i, d) for i, d in todo]
        for f in as_completed(futs):
            nbytes += f.result()
            done += 1
            if done % 200 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"  {done:,}/{len(todo):,}  {nbytes / 1e9:.2f} GB  {nbytes / 1e6 / max(el, 1e-6):.1f} MB/s")
    print(f"Tamamlandı: {out.resolve()}")


if __name__ == "__main__":
    main()
