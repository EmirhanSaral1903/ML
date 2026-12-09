"""Projeye ortak yardımcılar: katalog okuma, izdüşüm dönüşümleri, karo okuma, NMS.

Tüm koordinat dönüşümleri rasterin kendi CRS'i üzerinden yapılır (pyproj).
Gezegen yarıçapı da CRS'in elipsoidinden okunur; böylece katalog ile raster
arasında yarıçap uyuşmazlığı olmaz.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS, Transformer
from rasterio.windows import Window

MARS_RADIUS_M = 3_396_190.0  # IAU Mars küresi; sadece CRS yarıçap vermezse kullanılır

# Robbins & Hynek (2012) veritabanındaki kolon adları.
# Farklı bir katalog kullanırsan komut satırından değiştir.
DEFAULT_LAT_COL = "LATITUDE_CIRCLE_IMAGE"
DEFAULT_LON_COL = "LONGITUDE_CIRCLE_IMAGE"
DEFAULT_DIAM_COL = "DIAM_CIRCLE_IMAGE"  # km


# --------------------------------------------------------------------------- #
# Katalog
# --------------------------------------------------------------------------- #
def load_catalog(path: str | Path, lat_col: str = DEFAULT_LAT_COL,
                 lon_col: str = DEFAULT_LON_COL, diam_col: str = DEFAULT_DIAM_COL,
                 min_diam_km: float = 0.0) -> pd.DataFrame:
    """Krater kataloğunu okur ve standart kolonlara (lat, lon, diam_km) çevirir.

    Ayırıcı (virgül/tab) otomatik algılanır. Boylam -180..180 aralığına
    normalize edilir; PROJ, rasterin lon_0 değerine göre sarmayı zaten yapar.
    """
    df = pd.read_csv(path, sep=None, engine="python")
    missing = [c for c in (lat_col, lon_col, diam_col) if c not in df.columns]
    if missing:
        raise KeyError(f"Katalogda kolon(lar) yok: {missing}. Mevcut kolonlar: {list(df.columns)}")
    out = pd.DataFrame({
        "lat": df[lat_col].astype(float).to_numpy(),
        "lon": df[lon_col].astype(float).to_numpy(),
        "diam_km": df[diam_col].astype(float).to_numpy(),
    })
    out["lon"] = ((out["lon"] + 180.0) % 360.0) - 180.0
    out = out[np.isfinite(out[["lat", "lon", "diam_km"]]).all(axis=1)]
    out = out[out["diam_km"] >= min_diam_km].reset_index(drop=True)
    return out


# --------------------------------------------------------------------------- #
# İzdüşüm
# --------------------------------------------------------------------------- #
class Projector:
    """Enlem/boylam <-> raster piksel dönüşümü (rasterin CRS'ine göre)."""

    def __init__(self, src: rasterio.io.DatasetReader):
        if src.crs is None:
            raise ValueError("Rasterin CRS bilgisi yok; georeferanssız raster kullanılamaz.")
        self.crs = CRS.from_wkt(src.crs.to_wkt())
        self.geo = self.crs.geodetic_crs
        if self.geo is None:
            raise ValueError(f"CRS'ten coğrafi CRS türetilemedi: {self.crs}")
        ell = self.geo.ellipsoid
        self.radius_m = float(ell.semi_major_metre) if ell is not None else MARS_RADIUS_M
        if ell is not None and abs(ell.semi_major_metre - ell.semi_minor_metre) > 1.0:
            # Mars için elipsoid (3396190 / 3376200 m) de kullanılabiliyor. Krater
            # boyutları için küre yaklaşımı yeterli; sadece uyar.
            print(f"[uyarı] CRS elipsoidi küre değil (a={ell.semi_major_metre}, "
                  f"b={ell.semi_minor_metre}). Çap hesabında a kullanılıyor.")
        self._fwd = Transformer.from_crs(self.geo, self.crs, always_xy=True)
        self._inv = Transformer.from_crs(self.crs, self.geo, always_xy=True)
        self.transform = src.transform
        self.inv_transform = ~src.transform
        self.width, self.height = src.width, src.height

    def lonlat_to_pixel(self, lon, lat):
        x, y = self._fwd.transform(np.asarray(lon, float), np.asarray(lat, float))
        col, row = self.inv_transform * (np.asarray(x), np.asarray(y))
        return np.asarray(col, float), np.asarray(row, float)

    def pixel_to_lonlat(self, col, row):
        x, y = self.transform * (np.asarray(col, float), np.asarray(row, float))
        lon, lat = self._inv.transform(np.asarray(x), np.asarray(y))
        return np.asarray(lon, float), np.asarray(lat, float)

    def crater_boxes(self, lon, lat, diam_km):
        """Kraterlerin piksel uzayındaki eksen hizalı kutularını hesaplar.

        Krater merkezinden kuzey/güney/doğu/batı yönünde D/2 yer mesafesindeki
        dört nokta rastere izdüşürülür; kutu bu noktaları kapsar. Bu yöntem
        izdüşüme bağımsızdır: equirectangular'da doğu-batı genişliği otomatik
        olarak 1/cos(enlem) kadar uzar.

        Dönüş: cx, cy, x1, y1, x2, y2 (piksel, float)
        """
        lon = np.asarray(lon, float)
        lat = np.asarray(lat, float)
        a_deg = np.degrees(np.asarray(diam_km, float) * 500.0 / self.radius_m)  # açısal yarıçap
        coslat = np.clip(np.cos(np.radians(lat)), 1e-6, None)
        lat_n = np.clip(lat + a_deg, -90, 90)
        lat_s = np.clip(lat - a_deg, -90, 90)
        dlon = a_deg / coslat
        cx, cy = self.lonlat_to_pixel(lon, lat)
        cols, rows = [], []
        for lo, la in ((lon, lat_n), (lon, lat_s), (lon + dlon, lat), (lon - dlon, lat)):
            c, r = self.lonlat_to_pixel(lo, la)
            cols.append(c)
            rows.append(r)
        cols, rows = np.stack(cols), np.stack(rows)
        return cx, cy, cols.min(0), rows.min(0), cols.max(0), rows.max(0)

    def boxes_to_craters(self, x1, y1, x2, y2):
        """Piksel kutularından (merkez lon, lat, çap km) hesaplar.

        Çap, kutunun kuzey-güney kenar orta noktaları arasındaki enlem farkından
        bulunur. Kuzey-güney yönü equirectangular'da bozulmaz; doğu-batı
        genişliği ise enleme bağlı uzadığı için çapta kullanılmaz.
        """
        x1, y1, x2, y2 = (np.asarray(v, float) for v in (x1, y1, x2, y2))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        lon, lat = self.pixel_to_lonlat(cx, cy)
        _, lat_top = self.pixel_to_lonlat(cx, y1)
        _, lat_bot = self.pixel_to_lonlat(cx, y2)
        diam_km = np.abs(np.radians(lat_top - lat_bot)) * self.radius_m / 1000.0
        return lon, lat, diam_km

    def cell_area_km2(self, col0, row0, col1, row1):
        """Piksel dikdörtgeninin küre üzerindeki alanı (km²).

        Alan = R² · Δλ · (sin φ2 − sin φ1). Kuzey-yukarı, eksen hizalı
        izdüşümler (equirectangular gibi) için kesin sonuç verir.
        """
        lon_a, lat_a = self.pixel_to_lonlat(col0, row0)
        lon_b, lat_b = self.pixel_to_lonlat(col1, row1)
        dlon = np.radians(np.abs(lon_b - lon_a))
        dsin = np.abs(np.sin(np.radians(lat_a)) - np.sin(np.radians(lat_b)))
        return (self.radius_m / 1000.0) ** 2 * dlon * dsin


# --------------------------------------------------------------------------- #
# Karo okuma
# --------------------------------------------------------------------------- #
def tile_origins(length: int, tile: int, stride: int) -> list[int]:
    """Bir eksen boyunca karo başlangıçları; son karo kenara hizalanır."""
    if length < tile:
        raise ValueError(f"Raster ({length} px) karo boyutundan ({tile} px) küçük.")
    origins = list(range(0, length - tile + 1, stride))
    if origins[-1] != length - tile:
        origins.append(length - tile)
    return origins


def iter_windows(src, tile: int, stride: int):
    for r0 in tile_origins(src.height, tile, stride):
        for c0 in tile_origins(src.width, tile, stride):
            yield r0, c0, Window(c0, r0, tile, tile)


def global_stretch(src, p_lo: float = 1.0, p_hi: float = 99.0, max_side: int = 4096):
    """Kontrast germe sınırlarını tüm sahneden (küçültülmüş okuma ile) hesaplar.

    Karo başına germe yerine sahne geneli tek bir germe kullanılır: aynı yüzey
    farklı karolarda farklı parlaklıkta görünmez ve çıkarımda da aynı değerler
    kullanılabilir.
    """
    scale = max(src.width, src.height) / max_side
    shape = (max(1, int(src.height / max(scale, 1))), max(1, int(src.width / max(scale, 1))))
    arr = src.read(1, out_shape=shape, masked=True).astype(np.float64)
    vals = arr.compressed() if np.ma.isMaskedArray(arr) else arr.ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("Rasterde geçerli piksel yok.")
    lo, hi = np.percentile(vals, (p_lo, p_hi))
    return float(lo), float(hi)


def read_tile_uint8(src, window, lo: float, hi: float):
    """Karoyu okur, 0-255'e gerer. Dönüş: (uint8 görüntü, nodata oranı)."""
    arr = src.read(1, window=window, masked=True, boundless=False)
    if np.ma.isMaskedArray(arr):
        # Önce float'a çevir: tamsayı (ör. uint8) diziler NaN ile doldurulamaz
        data = arr.astype(np.float32).filled(np.nan)
    else:
        data = arr.astype(np.float32)
    invalid = ~np.isfinite(data)
    nodata_frac = float(invalid.mean())
    data[invalid] = lo
    img = np.clip((data - lo) / max(hi - lo, 1e-9), 0, 1)
    return (img * 255).astype(np.uint8), nodata_frac


# --------------------------------------------------------------------------- #
# NMS ve yardımcılar
# --------------------------------------------------------------------------- #
def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Basit numpy NMS. boxes: (N,4) x1,y1,x2,y2. Dönüş: tutulan indeksler."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    try:  # varsa torchvision'ın hızlı NMS'ini kullan
        import torch
        from torchvision.ops import nms as tv_nms
        keep = tv_nms(torch.as_tensor(boxes, dtype=torch.float32),
                      torch.as_tensor(scores, dtype=torch.float32), iou_thr)
        return keep.numpy()
    except ImportError:
        pass
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return np.array(keep, dtype=int)


def lonlat_to_unit(lon, lat) -> np.ndarray:
    lon, lat = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def load_json(path):
    return json.loads(Path(path).read_text())
