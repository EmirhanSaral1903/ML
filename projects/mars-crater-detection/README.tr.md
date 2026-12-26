# Mars Krater Tespiti: THEMIS + Robbins Kataloğu + YOLO

[English](README.md) | **Türkçe**

Mars yüzeyindeki çarpma kraterlerini termal kızılötesi görüntülerden otomatik olarak tespit eden ve sonucu bilimsel bir krater kataloğuyla, krater bazında doğrulayan uçtan uca bir boru hattı.

Projenin iki bileşeni, onu sıradan bir "YOLO ile nesne tespiti" alıştırmasından ayırır:

1. **Etiketler hazır alınmıyor, üretiliyor.** Bilimsel bir krater kataloğu (enlem, boylam, çap) rasterin kendi koordinat sistemine izdüşürülerek etiket elde ediliyor. Harita izdüşümünün getirdiği bozulma (equirectangular'da 1/cos φ yatay uzama) açıkça hesaba katılıyor.
2. **Değerlendirme bilimsel bir çıktıya bağlanıyor.** mAP'nin yanında krater boyut–frekans dağılımı (SFD) katalogla karşılaştırılıyor. SFD, krater sayımıyla yüzey yaşı tahmininin temel girdisi.

> **Durum:** Gerçek veriyle ilk deney tamamlandı. Kullanılan veri USGS THEMIS Day IR kontrollü mozaiği ve Robbins kataloğu; eğitim bölgesi MC-22 Mare Tyrrhenum, ayrıca MC-12 Arabia ve MC-20 Sinus Sabaeus'ta bölgeler arası test yapıldı. Ayrıntılar: [Sonuçlar](#10-sonuçlar).
>
> **Özet** (≥1.5 km kraterler, sahne bazında krater eşleştirmesi, eşik doğrulamada seçildi):
>
> | Test | YOLO11n F1 / AP | Hough F1 / AP |
> |---|---|---|
> | MC-22, split seed 42 | 0.68 / 0.65 | 0.46 / 0.36 |
> | MC-22, split seed 7 | 0.80 / 0.76 | 0.70 / 0.59 |
> | MC-12 (eğitimde görülmemiş bölge) | 0.59 / 0.64 | 0.40 / 0.27 |
> | MC-20 (eğitimde görülmemiş bölge) | 0.65 / 0.66 | 0.51 / 0.36 |
>
> Aynı sayıda karo iki bölgeden (MC-22 + MC-20) seçilince, iki modelin de görmediği MC-12'de F1 ortalama 0.57'den 0.71'e çıkıyor ([10.8](#108-iki-bölgeyle-eğitim); üçer eğitim tohumu).
>
> YOLO her testte Hough'tan iyi. Çap tahmini hatası medyan %3. Gerçek yanlış pozitif çok az; recall'ı sınırlayan başlıca etkenler küçük kraterler, aşınmış kraterler ve farklı bölgede kayan skor kalibrasyonu.

---

## İçindekiler

1. [Problem ve yaklaşım](#1-problem-ve-yaklaşım)
2. [Neden bu veri çifti](#2-neden-bu-veri-çifti-çözünürlük-ve-katalog-tutarlılığı)
3. [Klasör yapısı](#3-klasör-yapısı)
4. [Kurulum](#4-kurulum)
5. [Veri](#5-veri)
6. [Boru hattı: adım adım](#6-boru-hattı-adım-adım)
7. [Yöntem ayrıntıları](#7-yöntem-ayrıntıları)
8. [Değerlendirme metodolojisi](#8-değerlendirme-metodolojisi)
9. [Doğrulama: sentetik veri ile test](#9-doğrulama-sentetik-veri-ile-test)
10. [Sonuçlar](#10-sonuçlar)
11. [Bilinen sınırlamalar](#11-bilinen-sınırlamalar)
12. [Sonraki adımlar](#12-sonraki-adımlar)
13. [Kaynaklar](#13-kaynaklar)

---

## 1. Problem ve yaklaşım

**Girdi:** Georeferanslı, tek bantlı bir Mars görüntü mozaiği (GeoTIFF) ve aynı bölgeyi kapsayan bir krater kataloğu.
**Çıktı:** Her tespit edilen krater için merkez enlem/boylam, çap (km) ve güven skoru. Ayrıca katalogla karşılaştırmalı metrikler ve boyut–frekans dağılımı grafiği.

```
 katalog (lat, lon, D) ─┐
                        ├─► make_labels.py ─► karolar + YOLO etiketleri ─► split.py (uzamsal bölme)
 GeoTIFF (THEMIS) ──────┘                                                     │
                                                    ┌─────────────────────────┴───────────┐
                                                    ▼                                     ▼
                                          hough_baseline.py                       train.py (YOLO)
                                                    │                                     │
                                                    │                             infer_large.py
                                                    ▼                                     ▼
                                          tespitler (lat, lon, D, skor) ◄─── aynı format ───┘
                                                    │
                                                    ▼
                                         evaluate.py: eşleştirme, P/R/F1/AP,
                                         çap aralığına göre recall, SFD grafiği
```

İki yöntem karşılaştırılıyor:

| Yöntem | Rolü |
|---|---|
| **Hough daire dönüşümü** (OpenCV) | Klasik baseline. Derin modelin ne kadar kazandırdığını sayısal olarak göstermek için. |
| **YOLO11** (Ultralytics) | Ana model. Tek sınıflı ("crater") nesne tespiti. |

İki yöntem de aynı sahne tarama kodunu ([`scene.py`](src/scene.py)) ve aynı değerlendirme kurallarını kullanır. Karşılaştırma bu yüzden adil.

---

## 2. Neden bu veri çifti: çözünürlük ve katalog tutarlılığı

Projedeki en önemli tasarım kararı bu. Etiket kaynağı bir katalog olduğu için **görüntüde görünen her krater katalogda da bulunmak zorunda**. Görünen ama katalogda olmayan bir krater:

- eğitimde "arka plan" olarak öğretilir ve modeli doğru tespitten caydırır,
- testte model onu doğru bulduğunda **yanlış pozitif** sayılır ve precision'ı haksız yere düşürür.

| Veri | Çözünürlük | Robbins kataloğu (≥ ~1 km) ile uyum |
|---|---|---|
| **THEMIS Day IR global mozaiği** | ~100 m/px | 1 km'lik krater ≈ 10 px. Katalog tamlık sınırı ile tespit edilebilirlik sınırı aynı seviyede. **Tutarlı.** |
| CTX | ~5 m/px | 1 km'den küçük binlerce krater görünür ama katalogda yok. **Tutarsız.** |
| HiRISE | ~0.25–0.5 m/px | Aynı sorun, çok daha şiddetli. |

Bu yüzden ilk sürümde **THEMIS + Robbins** kullanılıyor. Eğitim ve değerlendirme için iki farklı eşik var:

- **Eğitimde katalogdaki bütün kraterler (≥1 km ≈ 10 px) etiketlenir.** İlk denemede eşik 15 px idi. Etiket kontrolü, 1–1.5 km arasındaki kraterlerin görüntüde açıkça göründüğünü ama etiketsiz kaldığını gösterdi. Bu, modele görünen kraterleri "arka plan" olarak öğretmek demekti; eşik bu yüzden 10 px'e indirildi.
- **Değerlendirme ≥1.5 km kraterlerde yapılır.** Kataloğun ~1 km tamlık sınırının üstünde güvenli bir pay bırakmak ve YOLO'nun zorlandığı ~10 px'lik nesneleri metriklerden ayırmak için.

CTX'e geçmek istersen ya kendi etiketlemen gereken küçük bir bölge seçmelisin ya da daha küçük çaplara inen bölgesel bir katalog bulmalısın.

---

## 3. Klasör yapısı

```
mars-crater-detection/
├── README.md                 # bu dosya
├── requirements.txt
├── run_pipeline.sh           # gerçek veri için tüm adımlar
├── reports/                  # deney sonuçları (git'e GİRER): raporlar, grafikler, eğitim eğrileri
├── src/
│   ├── download_data.py      # USGS'den mozaik kesiti + Robbins kataloğu indirir
│   ├── common.py             # katalog okuma, izdüşüm (Projector), karo okuma, NMS
│   ├── make_labels.py        # katalog -> YOLO karoları + etiketler
│   ├── visualize_labels.py   # etiket kontrolü (eğitimden önce ZORUNLU)
│   ├── split.py              # uzamsal train/val/test bölmesi + data.yaml
│   ├── scene.py              # büyük sahnede kayan pencere tespiti (ortak)
│   ├── hough_baseline.py     # klasik baseline
│   ├── train.py              # YOLO eğitimi
│   ├── infer_large.py        # YOLO ile sahne çıkarımı
│   ├── infer_multiscale.py   # büyük kraterler için ikinci, küçültülmüş tarama
│   ├── evaluate.py           # eşleştirme, metrikler, SFD
│   ├── bootstrap_ci.py       # uzamsal blok bootstrap ile güven aralığı
│   ├── few_label_threshold.py # yeni bölgede eşik için kaç etiket yeter
│   ├── mix_regions.py        # birden çok bölgeden karışık eğitim kümesi
│   ├── pooled_threshold.py   # birden çok doğrulama bölgesinden tek skor eşiği
│   ├── seed_summary.py       # tohum tekrarlarının özeti ve en kötü durum farkı
│   ├── inspect_errors.py     # FP/FN örnek kırpıntıları
│   ├── error_breakdown.py    # FP/FN'lerin nedenlere göre sayısal dağılımı
│   ├── size_recall.py        # krater çapına göre recall ve güven aralığı
│   ├── export_onnx.py        # ONNX FP32 + statik INT8 dışa aktarma
│   └── benchmark_latency.py  # PyTorch / ONNX Runtime süre ölçümü
├── tests/
│   ├── make_synthetic.py     # yapay kraterli Mars GeoTIFF + katalog üretir
│   ├── test_*.py             # eşleştirme, ONNX, eşik ve bootstrap birim testleri
│   ├── check_labels.py       # izdüşüm geometrisini sayısal olarak doğrular
│   └── smoke_test.sh         # boru hattını sentetik veriyle uçtan uca çalıştırır
├── data/                     # (git'e girmez)
│   ├── raw/                  # indirilen raster ve katalog
│   └── processed/            # make_labels / split çıktıları
├── results/                  # (git'e girmez) tahminler, raporlar, grafikler
└── runs/                     # (git'e girmez) YOLO eğitim çıktıları ve ağırlıklar
```

`data/`, `results/`, `runs/`, `*.tif` ve `*.pt` dosyaları `.gitignore` ile depo dışında tutulur. Veri ve ağırlıklar depoya konmaz; bu README nasıl yeniden üretileceklerini anlatır. Raporlanan sonuçların kendisi (JSON raporlar, grafikler, eğitim eğrileri) `reports/` altında depoda tutulur.

---

## 4. Kurulum

```bash
cd projects/mars-crater-detection
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
```

Notlar:

- `ultralytics`, PyTorch'u bağımlılık olarak kurar. GPU kullanacaksan önce kendi CUDA sürümüne uygun PyTorch'u [pytorch.org](https://pytorch.org/get-started/locally/) talimatıyla kur, sonra `requirements.txt`'i kur.
- Windows'ta `rasterio` kurulumu sorun çıkarırsa conda kullan: `conda install -c conda-forge rasterio pyproj`.
- Kurulumu sınamak için önce sentetik testi çalıştır (bkz. [Bölüm 9](#9-doğrulama-sentetik-veri-ile-test)). Bu test veri indirmeyi gerektirmez.

GPU yoksa Kaggle Notebooks ya da Google Colab'ın ücretsiz GPU'su YOLO11n/s eğitimi için yeterli.

---

## 5. Veri

Veri, [`download_data.py`](src/download_data.py) ile USGS Astrogeology sunucularından otomatik olarak indirilir:

```bash
python src/download_data.py --quad mc22_mare_tyrrhenum_dir --bbox 100 -28 115 -13 --out data/raw
```

| Çıktı | İçerik |
|---|---|
| `data/raw/themis_region.tif` | Bölge kesiti, 8-bit GeoTIFF |
| `data/raw/robbins_region.csv` | Katalog. Bbox her yönde 1° genişletilerek indirilir, böylece kenardaki büyük kraterler de dahil olur. |
| `data/raw/download_info.json` | Kaynak URL'ler, bbox, kayıt sayısı, indirme zamanı |

Bu deneyde indirme ~1 dakika sürdü: mozaik kesiti 54 MB, katalog 3 543 kayıt.

### 5.1 Görüntü: USGS THEMIS Day IR kontrollü mozaikleri

- **Kaynak:** STAC koleksiyonu [`mo_themis_controlled_mosaics`](https://stac.astrogeology.usgs.gov/api/collections/mo_themis_controlled_mosaics) ([açıklama](https://stac.astrogeology.usgs.gov/docs/data/mars/themis_controlled_mosaics/)).
- **Kapsam:** Mars dörtgenlerine (MC-01…MC-30) göre bölünmüş mozaikler. Adı `…_dir` ile bitenler gündüz IR, `…_nir` ile bitenler gece IR.
- **Geometri:** Mozaikler fotogrametrik olarak kontrol edilmiş, yani bir kontrol ağına oturtulmuş. Görüntüler arasındaki kayıt hataları düzeltilmiş durumda.
- **Format:** Cloud-Optimized GeoTIFF; 8-bit, nodata = 0, 100 m/px.
- **CRS:** `+proj=eqc +lat_ts=0 +lon_0=0 +R=3396190` (IAU_2015:49910, Mars küresi üzerinde equirectangular). Kodun varsaydığı izdüşüm bu.
- **İndirme:** Dosyalar COG olduğu için script sadece istenen pencereyi HTTP range istekleriyle okuyor. MC-22'nin tamamı 440 MB, kullanılan 15°×15°'lik kesit 54 MB.

### 5.2 Krater kataloğu: Robbins & Hynek (2012)

- **Kaynak:** USGS'nin OGC API – Features servisi, [`robbinsv1`](https://astrogeology.usgs.gov/pygeoapi/collections/mars/robbinsv1) koleksiyonu.
- **Sorgu:** Bbox ile yapılıyor, sayfalama 5 000 kayıt.
- **Kullanılan alanlar:** `lat`, `lon_e` (doğu boylamı) ve `diamkm`. Script bunları Robbins'in orijinal kolon adlarına (`LATITUDE_CIRCLE_IMAGE` vb.) çevirerek yazıyor.
- **Not:** Sunucu Python'un varsayılan `User-Agent` başlığını HTTP 403 ile reddediyor. Script bu yüzden genel bir istemci adı gönderiyor.

### 5.3 Bölge: MC-22 Mare Tyrrhenum, 100–115° D, 13–28° G

- **Enlem bandı:** ±30° içinde. Yatay uzama 1/cos φ en fazla 1.13 (28°'de).
- **Jeoloji:** Bölge, Hesperia Planum'u (Hesperian yaşlı, kırışık sırtlı volkanik ovalar), Tyrrhena Patera volkanını ve çevresindeki Noachian yaylalarını kapsıyor. Bu karışım modele kraterli ve az kraterli yüzeyleri birlikte gösteriyor. Görüntüdeki kanal ve vadi kenarları ile kırışık sırtlar (wrinkle ridges) yanlış pozitif kaynağı olabilir.
- **Boyut:** 8 891 × 8 891 px, yüzeyde yaklaşık 740 bin km² (piksel sayısından çıkan 790 bin km², izdüşümün yatay uzamasını da içerir). Merkezi rasterin içinde kalan 2 657 krater var; bunların 1 103'ünün çapı ≥ 1.5 km.

Etiket kontrol görüntüsü (Adım 2) kutuların kraterlerle hizalı olduğunu gösterdi. Bu, Robbins kataloğu ile USGS kontrollü mozaiğinin bu bölgede aynı koordinat çerçevesinde olduğunu doğruluyor. Gözle fark edilebilir sistematik bir kayma yok; kontrol 100 m/px çözünürlüğünde, yani birkaç piksel hassasiyetinde yapıldı.

---

## 6. Boru hattı: adım adım

Tüm adımları tek seferde çalıştırmak için `bash run_pipeline.sh` kullanabilirsin. Script, etiket kontrol görüntüsünü ürettikten sonra senin onayını bekler. Aşağıda her adım ayrı ayrı anlatılıyor.

### Adım 1: Etiket üretimi ([`make_labels.py`](src/make_labels.py))

```bash
python src/make_labels.py \
    --raster data/raw/themis_region.tif \
    --catalog data/raw/robbins_region.csv \
    --out data/processed --tile 640 --stride 512 --min-px 10
```

Script şunları yapar:

1. Kataloğu okur ve boylamı normalize eder.
2. Her kraterin piksel uzayındaki kutusunu, izdüşümü hesaba katarak hesaplar (bkz. [7.1](#71-izdüşüm-ve-kutu-geometrisi)).
3. Rasteri 640×640 karolara böler; adım 512 olduğu için karolar 128 px örtüşür.
4. Nodata oranı %5'i aşan karoları atlar.
5. Karo kenarında kesilen kraterleri görünen alan oranına göre etiketler (bkz. [7.2](#72-karo-kenarındaki-kraterler)).
6. Tüm sahneye tek bir kontrast germe uygular (bkz. [7.3](#73-kontrast-germe)).

| Çıktı | İçerik |
|---|---|
| `tiles/images/*.png` | 8-bit karo görüntüleri; ad `r<satır>_c<sütun>` |
| `tiles/labels/*.txt` | YOLO etiketi: `0 cx cy w h` (0–1 normalize) |
| `tiles.csv` | Karo indeksi: piksel konumu, merkez enlem/boylam, krater sayısı |
| `craters_gt.csv` | Raster içindeki tüm kraterler, piksel kutularıyla. Değerlendirmede referans olarak kullanılır. |
| `meta.json` | Germe değerleri, çözünürlük, gezegen yarıçapı, parametreler |

`--min-px 10` (THEMIS'te ≈1 km) ile katalogdaki bütün kraterler etiketlenir. Değerlendirme yine ≥1.5 km için yapılır. Eşik 15 px olsaydı, 1–1.5 km arasındaki kraterler görüntüde göründüğü halde etiketsiz kalır ve modele "arka plan" olarak öğretilirdi.

Script konsola CRS'i ve gezegen yarıçapını yazar. **Bunları kontrol et:** yarıçap ~3 396 190 m olmalı. Raster içinde 0 krater bulunursa sorun büyük ihtimalle boylam konvansiyonunda ya da CRS'tedir.

### Adım 2: Etiket kontrolü ([`visualize_labels.py`](src/visualize_labels.py)). Atlama.

```bash
python src/visualize_labels.py --data data/processed --n 16 --only-labeled --out results/label_check.png
```

Görüntüyü aç ve şu soruları sor:

- Kutular kraterlerin üstünde mi, yoksa hepsi aynı yöne mi kaymış? Sistematik kayma izdüşüm ya da boylam hatasına işaret eder.
- Kutu boyutları krater kenarlarıyla uyumlu mu? Uyumsuzluk çap ölçeğinde ya da çözünürlükte hata olduğunu gösterir.
- Görünen ama etiketsiz büyük kraterler var mı? Bu durum katalog eksikliğinden ya da `--min-px` / `--min-visible` filtresinden kaynaklanır.

Model hatalı etiketleri hata vermeden öğrenir ve metrikler anlamsız olur. Bu adım boru hattındaki en ucuz ve en önemli kontrol.

### Adım 3: Uzamsal bölme ([`split.py`](src/split.py))

```bash
python src/split.py --data data/processed --block-px 2560 --ratios 0.7 0.15 0.15 --seed 42
# ya da belirli bir bölgeyi test için ayır:
python src/split.py --data data/processed --test-region <lon_min> <lon_max> <lat_min> <lat_max>
```

Raster 2560×2560 px'lik bloklara bölünür (8 891 px'lik bölgede 16 blok). Her blok tek bir kümeye atanır; iki bloğa taşan karolar "buffer" olarak atılır. Neden böyle yapıldığı [7.4](#74-uzamsal-bölme-ve-veri-sızıntısı)'te anlatılıyor.

Çıktılar:
- `yolo/{train,val,test}/{images,labels}/`: orijinal dosyalara sembolik bağlantı. Windows'ta `--copy` kullan.
- `yolo/data.yaml`: Ultralytics veri tanımı.
- `split.csv`: karo → küme eşlemesi.

Konsoldaki özet tabloda her kümenin karo ve krater sayısı görünür. Bir küme boş kalırsa `--block-px` değerini küçült.

### Adım 4: Hough baseline ([`hough_baseline.py`](src/hough_baseline.py))

```bash
python src/hough_baseline.py --raster data/raw/themis_region.tif --meta data/processed/meta.json \
    --out results/hough_preds.csv --split-csv data/processed/split.csv --split test \
    --min-r 5 --max-r 80 --param1 650 --param2 15
```

Parametreler **validation** kümesinde seçilir, test kümesine dokunulmaz. Ardından seçilen ayar test kümesinde bir kez çalıştırılır. Bu deneyde 24 ayar denendi ([`reports/tuning/hough_val_grid.txt`](reports/tuning/hough_val_grid.txt)). Doğrulamada AP'si en yüksek ayar seçildi (param1 = 650, param2 = 15: AP 0.687, F1 0.764). F1'de param1 = 800 biraz öndeydi (0.775); test kümesinde denenmedi. En iyi sonuçları yüksek Canny eşikleri verdi; yani sadece keskin kenarlar kullanıldığında daha iyi sonuç alındı. `--split-csv` verildiğinde tarama sadece o kümenin karolarında yapılır.

### Adım 5: YOLO eğitimi ([`train.py`](src/train.py))

```bash
python src/train.py --data data/processed/yolo/data.yaml --model yolo11n.pt --epochs 80 --patience 20 \
    --batch 8 --device cpu --name yolo11n_mc22
```

- Bu deneyde GPU yoktu. 4 çekirdekli CPU'da bir epoch ~0.5–1 dakika sürdü; her iki koşu da epoch 69'da erken durdu (en iyi model: epoch 49). Toplam süre 36–46 dakika. GPU varsa `yolo11s.pt` ile denemek mantıklı.
- Ağırlıklar ve eğitim grafikleri `runs/crater/<name>/` altına yazılır. En iyi model: `weights/best.pt`.
- Eğitim bitince model test kümesinde otomatik olarak değerlendirilir ve karo bazında mAP50 / mAP50-95 yazdırılır.
- Augmentasyon ayarlarının gerekçesi [7.5](#75-yolo-eğitim-ayarları)'te.

### Adım 6: Sahne çıkarımı ([`infer_large.py`](src/infer_large.py))

```bash
python src/infer_large.py --raster data/raw/themis_region.tif \
    --weights runs/crater/yolo11n_mc22/weights/best.pt --meta data/processed/meta.json \
    --out results/yolo_preds.csv --split-csv data/processed/split.csv --split test --device cpu
```

Karo bazında mAP, büyük bir sahnede gerçekte ne olacağını göstermez. Bu script tüm test alanını örtüşmeli karolarla tarar, kesik tespitleri eler, global NMS uygular ve her tespiti enlem/boylam/çapa çevirir (bkz. [7.6](#76-büyük-sahnede-çıkarım)).

Çıktı CSV kolonları: `lon, lat, diam_km, score, cx, cy, x1, y1, x2, y2`. Bu tablo QGIS'e "Delimited Text" katmanı olarak yüklenebilir (x=lon, y=lat).

### Adım 7: Değerlendirme ([`evaluate.py`](src/evaluate.py))

```bash
python src/evaluate.py --pred results/yolo_preds.csv --gt data/processed/craters_gt.csv \
    --raster data/raw/themis_region.tif --split-csv data/processed/split.csv --split test \
    --min-diam-km 1.5 --label YOLO --out results/yolo_eval
```

Aynı komutu `results/hough_preds.csv` için `--label Hough` ile de çalıştır.

**Skor eşiği:** Raporlanacak eşik önce validation kümesinde seçilir: komutu `--split val` ile, `--score-thr` vermeden çalıştır; F1'i en yüksek yapan eşik `report.json` içindeki `score_threshold` alanına yazılır. Sonra test kümesinde `--score-thr <bu değer>` ile çalıştır. Bu deneydeki bütün sonuçlar böyle üretildi.

| Çıktı | İçerik |
|---|---|
| `report.json` | P, R, F1, AP, eşik, TP/FP/FN, çap aralığına göre recall/precision, çap ve merkez hataları |
| `matches.csv` | Her tespitin eşleştiği katalog krateri (−1 = yanlış pozitif) |
| `evaluation.png` | PR eğrisi, kümülatif SFD (katalog ve model), tahmin–katalog çap saçılım grafiği |
| `gt_matches.csv` | Değerlendirme alanındaki katalog kraterleri; `detected = False` olanlar kaçırılanlar (FN) |

### Adım 8: Hata analizi ([`inspect_errors.py`](src/inspect_errors.py), [`error_breakdown.py`](src/error_breakdown.py))

```bash
python src/inspect_errors.py --eval results/yolo_eval --raster data/raw/themis_region.tif \
    --meta data/processed/meta.json --n 18 --out results/yolo_eval/errors
python src/error_breakdown.py --eval results/yolo_eval --gt-all data/processed/craters_gt.csv \
    --preds-all results/yolo_preds.csv --width 8891 --height 8891
```

`inspect_errors.py` rastgele FP ve FN örneklerinden kırpıntılar çizer. `error_breakdown.py` ise her hatayı nedenine göre sınıflandırır:
- **FP için:** yakında eşiğin altında kalan bir katalog krateri mi var, çap toleransı mı aşılmış, raster kenarı mı, yoksa yakında hiç katalog krateri yok mu?
- **FN için:** tespit eşiğin altında mı kalmış, çap tutmamış mı, hiç tespit yok mu, yoksa krater tarama kapsamından büyük mü?

---

## 7. Yöntem ayrıntıları

### 7.1 İzdüşüm ve kutu geometrisi

Global Mars mozaikleri genellikle **equirectangular (simple cylindrical, `+proj=eqc`)** izdüşümde dağıtılır:

```
x = R · (λ − λ₀) · cos φ_ts
y = R · φ
```

Burada `φ_ts` standart paraleldir (genellikle 0). Bu izdüşümde kuzey–güney ölçeği her yerde doğrudur. Doğu–batı ölçeği ise enlemle bozulur: φ enlemindeki bir paralel üzerinde 1° boylamın gerçek uzunluğu `R·cos φ·(π/180)`, ama rasterde her enlemde aynı piksel sayısını kaplar. Sonuç olarak dairesel bir krater rasterde yatayda **1/cos φ** kadar uzamış bir elips olarak görünür:

| Enlem | Yatay uzama |
|---|---|
| 0° | 1.00 |
| 30° | 1.15 |
| 45° | 1.41 |
| 60° | 2.00 |

**Uygulama ([`Projector.crater_boxes`](src/common.py)):** Formülü elle yazmak yerine izdüşümden bağımsız bir yöntem kullanılıyor:

1. Krater merkezinden kuzey, güney, doğu ve batı yönünde D/2 yer mesafesindeki dört nokta küre üzerinde hesaplanır. Açısal yarıçap `a = (D/2)/R`; doğu–batı noktaları `λ ± a/cos φ`.
2. Bu noktalar `pyproj` ile **rasterin kendi CRS'ine** dönüştürülür, sonra raster affine dönüşümüyle piksele çevrilir.
3. Kutu bu dört noktayı kapsar.

Avantajları:
- Equirectangular'da 1/cos φ uzaması kendiliğinden ortaya çıkar.
- Raster farklı bir izdüşümde (örneğin sinüzoidal ya da stereografik) olsa da kod değişmeden çalışır.
- Gezegen yarıçapı CRS'in elipsoidinden okunur. Katalog ile raster arasında yarıçap uyuşmazlığı oluşmaz.

**Ters yön ([`Projector.boxes_to_craters`](src/common.py)):** Tespit kutusundan çap hesaplanırken kutunun **yüksekliği** kullanılır: üst ve alt kenarın orta noktalarının enlem farkı × R. Genişlik enleme bağlı olarak uzadığı için kullanılmaz.

### 7.2 Karo kenarındaki kraterler

Karo sınırına denk gelen kraterler için iki kötü seçenek var:

- Hepsini etiketlemek: modele krater çeyreğini "tam krater" diye öğretir.
- Hiçbirini etiketlememek: görünen krater parçası arka plan olarak öğretilir.

Ara çözüm `--min-visible 0.5`: kutu alanının en az %50'si karonun içindeyse etiket kırpılarak yazılır, aksi halde etiketlenmez. Karolar 128 px örtüştüğü için kesik bir krater genellikle komşu karoda tam olarak görünür.

### 7.3 Kontrast germe

THEMIS değerleri 8-bit PNG'ye çevrilirken **tüm sahne için tek bir** 1.–99. persentil germesi kullanılıyor. Bu değerler `meta.json`'a kaydediliyor ve çıkarımda aynen tekrar kullanılıyor.

Karo başına germe yapılsaydı, aynı yüzey farklı karolarda farklı parlaklıkta görünürdü. Ayrıca düz bir ovadaki gürültü, germe ile yapay kontrasta dönüşürdü.

### 7.4 Uzamsal bölme ve veri sızıntısı

Karolar rastgele bölünseydi:

- Örtüşen karolar (128 px ortak alan) farklı kümelere düşerdi. Aynı krater hem eğitimde hem testte bulunurdu.
- Örtüşme olmasa bile komşu karolar aynı jeolojik birimi, aynı aydınlatmayı ve aynı mozaik dikiş izlerini paylaşır.

Sonuç: test metriği iyimser olur. Bu, uzaktan algılama ML çalışmalarında çok yaygın ve kolay fark edilen bir hata.

`split.py` raster'i bloklara böler, her bloğu tek bir kümeye atar ve **iki bloğa taşan karoları atar**. Böylece farklı kümelerdeki karolar tek bir piksel bile paylaşmaz. Bunun bedeli bir miktar veri kaybı: sentetik testte 36 karodan 11'i atıldı. `--block-px` büyüdükçe bu oran azalır, ama küme sayısı az olur ve oranlar hedeften sapar. Bu deneyde 8 891 px'lik bölge için 2560 px (≈ 256 km) kullanıldı: 16 blok, 324 karonun 99'u tampon olarak atıldı.

Daha güçlü bir test için `--test-region` ile jeolojik olarak farklı bir bölge teste ayrılabilir.

### 7.5 YOLO eğitim ayarları

| Ayar | Değer | Gerekçe |
|---|---|---|
| `single_cls` | True | Tek sınıf: krater |
| `hsv_h`, `hsv_s` | 0 | Görüntü gri; renk augmentasyonu anlamsız |
| `hsv_v` | 0.2 | Mozaikteki parlaklık değişkenliğine dayanıklılık |
| `fliplr`, `flipud` | 0.5 | Güneş geliş yönü mozaikte zaten değişken; gölge yönüne invaryans istenen bir özellik |
| `scale` | 0.2 | Sınırlı tutuldu: fiziksel ölçek (m/px) sabit ve küçük kraterler tespit sınırına yakın |
| `mosaic` | 1.0 | Ultralytics varsayılanı; küçük nesnelerde bağlamı çeşitlendirir |
| `seed`, `deterministic` | 42, True | Tekrar üretilebilirlik |
| `patience` | 30 (bu deneylerde 20) | Erken durdurma |

Model boyutu için `yolo11n` (hızlı) ve `yolo11s` (önerilen başlangıç) iyi seçenekler. Daha büyük model denemeden önce veri ve etiket kalitesine bak.

### 7.6 Büyük sahnede çıkarım

[`scene.py`](src/scene.py) her iki yöntem için şunları yapar:

1. Sahneyi 640 px karolara böler; varsayılan örtüşme 160 px.
2. Her karoda dedektörü çalıştırır.
3. **Kenar kuralı:** karo kenarına 2 px'ten yakın kutuları atar (raster kenarındaki karolar hariç). Bunlar kesik kraterlerdir; aynı krater komşu karoda tam olarak görülür.
4. Tüm tespitleri global piksel koordinatlarına taşır ve global NMS uygular.
5. Kutuları enlem/boylam/çapa çevirir.

**Kısıt:** kenar kuralı, örtüşmenin beklenen en büyük kraterin piksel çapından büyük olmasını gerektirir. Aksi halde büyük kraterler hiçbir karoda tam görünmez ve kaybolur. 160 px örtüşme, THEMIS'te ~16 km çapa kadar güvenli. Daha büyük kraterler için `--overlap` değerini artır ya da görüntüyü küçültüp ayrı bir geçiş yap.

### 7.7 Hough baseline

- Görüntü önce medyan filtreyle yumuşatılır, sonra `cv2.HoughCircles` ile daireler aranır.
- Equirectangular uzamayı telafi etmek için görüntü yatayda `cos φ` ile sıkıştırılır (φ = sahne merkez enlemi). Bu yaklaşım dar enlem bantlarında geçerli.
- OpenCV, Hough tepe değerini döndürmez. Bu yüzden her daire, çevresi boyunca Canny kenarlarıyla örtüşen noktaların oranıyla (0–1) puanlanır. Bu sayede PR eğrisi çıkarılabilir.

Başlangıçta Hough'un THEMIS'te zayıf kalacağını tahmin etmiştim, çünkü kraterler net kenar halkası olan daireler değil; gölgeli çanaklar, aşınmış kenarlar ve üst üste binmiş yapılar. Sonuç kısmen farklı çıktı. Canny eşiği yüksek tutulup sadece keskin kenarlar kullanıldığında, Hough MC-22'deki taze ve keskin kenarlı kraterlerde makul çalışıyor. Aşınmış kraterlerin yoğun olduğu MC-12'de ise belirgin şekilde düşüyor (bkz. [Bölüm 10](#10-sonuçlar)).

---

## 8. Değerlendirme metodolojisi

### 8.1 Eşleştirme

Tespit ile katalog krateri **küre üzerinde** eşleştirilir. Piksel uzayında eşleştirme yapılmaz, çünkü piksel mesafesi enleme göre değişir. Bir tespit ile bir katalog krateri şu iki koşulu sağlıyorsa eşleşir:

```
merkezler arası büyük daire mesafesi   ≤ 0.25 · D_katalog     (--center-tol)
|D_tespit − D_katalog|                 ≤ 0.25 · D_katalog     (--diam-tol)
```

- Eşleştirme açgözlüdür: tespitler skora göre azalan sırada işlenir, her katalog krateri en fazla bir kez eşleşir.
- Aday arama için `scipy.spatial.cKDTree` birim küre vektörleri üzerinde kullanılır.
- 0.25 toleransları literatürden alınmış standart değerler değil; makul başlangıç değerleri. Raporda hangi toleransın kullanıldığını mutlaka belirt. Farklı çalışmaların sonuçlarını karşılaştırırken bu toleranslar aynı olmalı.

### 8.2 Metrikler

| Metrik | Ne gösterir |
|---|---|
| Precision, Recall, F1 | Seçilen skor eşiğinde. Eşik varsayılan olarak F1'i en yüksek yapan değer, ama bu seçim test kümesinde yapılıyor ve hafif iyimser. Rapor için eşiği validation kümesinde seç ve `--score-thr` ile ver. |
| AP | Eşikten bağımsız; PR eğrisinin altındaki alan (all-point interpolasyonu) |
| Çap aralığına göre recall/precision | Modelin hangi boyutlarda başarısız olduğunu gösterir. Tek bir mAP değerinden çok daha bilgilendirici. |
| Medyan göreli çap hatası | Çap tahminindeki sistematik sapma (+ büyük, − küçük tahmin) |
| Medyan merkez kayması / D | Konum doğruluğu |

### 8.3 Boyut–frekans dağılımı (SFD)

Kümülatif SFD, birim alandaki D'den büyük krater sayısıdır: `N(≥D)/A`. Log–log eksende çizilir. Krater sayımıyla yüzey yaşı tahmini bu eğri ile bir üretim fonksiyonu ve kronoloji modeli (Hartmann 2005; Neukum/Ivanov) karşılaştırılarak yapılır.

Alan `A`, değerlendirme bölgesindeki her hücrenin küre üzerindeki alanının toplamıdır: `R²·Δλ·(sin φ₂ − sin φ₁)`. Piksel sayısı × piksel alanı kullanılmaz, çünkü equirectangular'da piksel alanı enlemle değişir.

Model SFD'si katalog SFD'sini ne kadar iyi izlerse, model krater sayımı için o kadar kullanılabilir demektir. Küçük çaplarda modelin eğrisinin aşağı kıvrılması, recall'ın düştüğü boyutu doğrudan gösterir.

**Dikkat:** Bu proje yaş tahmini **yapmıyor**. Sadece modelin krater sayımına girdi olabilecek kalitede olup olmadığını ölçüyor. Gerçek bir yaş tahmini; homojen bir jeolojik birim seçmeyi, ikincil kraterleri ayıklamayı ve CraterStats gibi bir araçla kronoloji fonksiyonu oturtmayı gerektirir.

---

## 9. Doğrulama: sentetik veri ile test

Gerçek veri indirmeden boru hattının doğru çalıştığını sınamak için:

```bash
bash tests/smoke_test.sh
```

Script şunları yapar:

1. [`make_synthetic.py`](tests/make_synthetic.py) Mars equirectangular CRS'inde (`+proj=eqc +R=3396190`) 3072×3072 px'lik, 100 m/px çözünürlüklü bir GeoTIFF üretir. Sahne 30–35° K enlem aralığında olduğu için yatay uzama 1.15–1.22 arasında. Raster üzerine 450 yapay krater çizilir: gölgeli çanak ve parlak kenar halkası, gerçek 1/cos φ uzamasıyla. Çaplar 1–12 km aralığında kuvvet yasası dağılımına göre seçilir. Katalog Robbins kolon adlarıyla, boylam 0–360 konvansiyonunda yazılır; böylece boylam normalizasyonu da test edilir.
2. Etiketler üretilir.
3. [`check_labels.py`](tests/check_labels.py) üretilen kutuları kraterlerin bilinen piksel konum ve boyutlarıyla karşılaştırır. Kabul ölçütleri: merkez hatası < 0.5 px, genişlik/yükseklik göreli hatası < %1.
4. Uzamsal bölme, etiket görselleştirme, Hough baseline ve değerlendirme çalıştırılır.

Bu oturumda alınan çıktılar:

```
Merkez hatası maks 0.0000 px | genişlik göreli hata maks 0.00000 | yükseklik göreli hata maks 0.00000
ETİKET GEOMETRİSİ: OK
```

İzdüşüm hesabı sentetik verinin üretim formülüyle birebir uyuşuyor. Bu, kodun **kendi içinde tutarlı** olduğunu gösterir. Gerçek THEMIS rasterinin CRS tanımının doğru okunduğunu ise ancak gerçek veri üzerinde Adım 2'deki görsel kontrol gösterebilir.

YOLO kısmı da aynı sentetik veriyle CPU'da 3 epoch eğitilip `infer_large.py` → `evaluate.py` zinciriyle çalıştırıldı. Bütün adımlar hatasız tamamlandı. Elde edilen sayılar (test mAP50 ≈ 0.58, sahne F1 ≈ 0.51) **performans göstergesi değil**: veri yapay, eğitim 3 epoch ve test kümesi sadece 4 karo. Bu test sadece kodun çalıştığını gösteriyor.

---

## 10. Sonuçlar

Tüm sayılar `reports/` altındaki `report.json` dosyalarından alındı. Ortak kurallar:
- Değerlendirme sahne bazında yapıldı: büyük sahne tarandı, tespitler enlem/boylam/çapa çevrilip katalogla küre üzerinde eşleştirildi.
- Sadece ≥1.5 km çaplı kraterler değerlendirildi.
- Eşleştirme toleransları: merkez 0.25·D, çap 0.25·D.
- **Skor eşiği validation kümesinde seçildi, test kümesinde değiştirilmedi.**

### 10.1 Deney düzeni

| | |
|---|---|
| Eğitim bölgesi | MC-22 Mare Tyrrhenum, 100–115° D, 13–28° G; 8 891 × 8 891 px, 100 m/px |
| Etiketler | Robbins kataloğu, ≥1 km (`--min-px 10`); 324 karo, 4 526 etiket (örtüşme nedeniyle bazı kraterler birden fazla karoda) |
| Bölme | 2560 px bloklar; train 152 / val 37 / test 36 karo, 99 tampon karo atıldı. İki farklı seed (42 ve 7). |
| Model | YOLO11n (COCO ön-eğitimli), 640 px, batch 8, en fazla 80 epoch, erken durdurma sabrı 20; sadece CPU |
| Baseline | OpenCV Hough. Validation'da 24 ayar denendi; seçilen: param1=650, param2=15, r=5–80 px |
| Bölgeler arası test | MC-12 Arabia (15–30° D, 5–20° K; 1 914 krater) ve MC-20 Sinus Sabaeus (15–30° D, 5–20° G; 1 542 krater), ≥1.5 km. Seed 42 modeli ve eşikleri hiç değiştirilmedi. |

### 10.2 Ana sonuçlar

| Test kümesi | Krater (≥1.5 km) | Yöntem | Eşik | Precision | Recall | F1 | AP |
|---|---|---|---|---|---|---|---|
| MC-22 test, seed 42 (73 bin km²) | 119 | **YOLO11n** | 0.59 | 0.85 | 0.57 | **0.68** | **0.65** |
| | | Hough | 0.38 | 0.50 | 0.43 | 0.46 | 0.36 |
| MC-22 test, seed 7 (72 bin km²) | 109 | **YOLO11n** | 0.57 | 0.87 | 0.74 | **0.80** | **0.76** |
| | | Hough | 0.46 | 0.87 | 0.59 | 0.70 | 0.59 |
| MC-12, tüm bölge (770 bin km²) | 1 914 | **YOLO11n** | 0.59 | 0.96 | 0.42 | **0.59** | **0.64** |
| | | Hough | 0.38 | 0.92 | 0.26 | 0.40 | 0.27 |
| MC-20, tüm bölge (770 bin km²) | 1 542 | **YOLO11n** | 0.59 | 0.95 | 0.50 | **0.65** | **0.66** |
| | | Hough | 0.38 | 0.95 | 0.35 | 0.51 | 0.36 |

Çap aralığına göre recall (YOLO11n):

| Çap (km) | MC-22 s42 | MC-22 s7 | MC-12 |
|---|---|---|---|
| 1.5–3 | 0.55 (n=82) | 0.66 (n=73) | 0.30 (n=1158) |
| 3–5 | 0.82 (n=17) | 1.00 (n=22) | 0.78 (n=275) |
| 5–10 | 0.60 (n=10) | 1.00 (n=10) | 0.65 (n=236) |
| 10–20 | 0.75 (n=4) | 1.00 (n=1) | 0.55 (n=131) |
| ≥20 | 0.00 (n=6) | 0.00 (n=3) | 0.18 (n=114) |

Çap ve konum doğruluğu (eşleşen kraterlerde, YOLO11n):

| | MC-22 s42 | MC-22 s7 | MC-12 |
|---|---|---|---|
| Medyan göreli çap hatası (işaretli) | +1.1 % | +0.7 % | 0.0 % |
| Medyan mutlak göreli çap hatası | 2.9 % | 3.5 % | 3.3 % |
| Medyan merkez kayması / D | 0.06 | 0.06 | 0.08 |

Grafikler (PR eğrisi, SFD, çap saçılımı):
- MC-22 s42: [YOLO](reports/s42_yolo_test_eval/evaluation.png), [Hough](reports/s42_hough_test_eval/evaluation.png)
- MC-22 s7: [YOLO](reports/s7_yolo_test_eval/evaluation.png), [Hough](reports/s7_hough_test_eval/evaluation.png)
- MC-12: [YOLO](reports/mc12_yolo_eval/evaluation.png), [Hough](reports/mc12_hough_eval/evaluation.png)
- MC-20: [YOLO](reports/mc20_yolo_eval/evaluation.png), [Hough](reports/mc20_hough_eval/evaluation.png), [etiket kontrolü](reports/mc20_label_check.png)
- Eğitim eğrileri: [seed 42](reports/training/yolo11n_mc22/results.png), [seed 7](reports/training/yolo11n_mc22_s7/results.png)

![MC-22 seed 7, YOLO11n](reports/s7_yolo_test_eval/evaluation.png)
![MC-12, YOLO11n](reports/mc12_yolo_eval/evaluation.png)

### 10.3 Yorum

**1. YOLO, Hough'tan her testte iyi; fark aşınmış kraterlerde büyüyor.**
- MC-22'de F1 farkı 0.10–0.22.
- MC-12'de fark F1'de 0.19, AP'de 0.37.
- Hough'un MC-12'de 10–20 km kraterlerdeki recall'ı 0.07, YOLO'nunki 0.55. Hough keskin kenar gerektiriyor; Arabia'nın aşınmış, tabanı dolmuş kraterlerinde bu kenar yok.
- MC-20 aynı örüntüyü tekrarlıyor: precision yüksek (0.95), recall düşük (0.50), Hough'a fark F1'de 0.14, AP'de 0.30. MC-12'deki sonuç o bölgeye özgü bir tesadüf değil.

**2. Split seed'ine bağlı fark büyük.** YOLO'nun F1'i seed 42'de 0.68, seed 7'de 0.80. Test kümeleri yalnızca ~110 krater içeriyor ve iki seed'in test karolarının sadece 12/36'sı ortak. Bu ölçekte tek bir koşudan "F1 = 0.80" diye rapor vermek yanıltıcı olur. Doğru ifade: "MC-22'de F1 0.68–0.80 aralığında; iki koşu, belirsizlik büyük."

Test alanının seçiminden gelen belirsizliği [`bootstrap_ci.py`](src/bootstrap_ci.py) ölçüyor. Komşu kraterler bağımsız olmadığı için kraterler değil, ~111 km'lik bloklar yeniden örneklendi (10 000 çekiliş, [tablo](reports/bootstrap_ci.csv)):

| Test | YOLO F1 (%95 GA) | Hough F1 (%95 GA) | Fark (%95 GA) | Blok |
|---|---|---|---|---:|
| MC-22 s42 | 0.68 (0.50–0.89) | 0.46 (0.25–0.71) | +0.22 (0.08–0.32) | 12 |
| MC-22 s7 | 0.80 (0.70–0.90) | 0.70 (0.61–0.78) | +0.10 (0.02–0.17) | 12 |
| MC-12 | 0.59 (0.55–0.63) | 0.40 (0.36–0.45) | +0.19 (0.16–0.21) | 64 |
| MC-20 | 0.65 (0.61–0.69) | 0.51 (0.47–0.55) | +0.14 (0.12–0.16) | 64 |

YOLO'nun üstünlüğü dört testte de sıfırdan ayrılıyor. MC-22'deki skorların kendisi ise çok belirsiz; 12 blokla bu aralıklar da kaba bir tahmin. Aralıklar yeniden eğitimden gelen belirsizliği içermiyor.

**3. Hough'un validation → test düşüşü, küçük doğrulama kümesinde aşırı ayarlamayı gösteriyor.** Seed 42'de validation F1 = 0.76 idi, testte 0.46'ya düştü. 24 ayar arasından seçim yalnızca 89 kraterlik bir doğrulama kümesine göre yapıldı. YOLO'da da validation–test farkı var (karo bazında mAP50 0.86'dan 0.68'e), ama daha küçük.

**4. Gerçek yanlış pozitif çok az; raporlanan precision olduğundan düşük.** [`error_breakdown.py`](src/error_breakdown.py) sonuçları ([`reports/errors/`](reports/errors/)):

| FP nedeni | MC-22 s42 | MC-22 s7 | MC-12 |
|---|---|---|---|
| Yakında çapı < 1.5 km olan bir katalog krateri var (eşik sınırı) | 7 | 9 | 7 |
| Yakında ≥ 1.5 km bir katalog krateri var, ama çap/konum toleransı aşılmış | 2 | 3 | 25 |
| Raster kenarında kesik krater | 2 | 0 | 3 |
| **Yakında hiç katalog krateri yok** | **1** | **0** | **3** |
| Toplam FP | 12 | 12 | 38 |

Üç testteki 62 FP'nin 53'ü (%85) katalogdaki bir kraterin üstünde, 5'i raster kenarında kesik krater; yalnızca 4'ünün yakınında katalog krateri yok. Örnek kırpıntılarda ([MC-22 FP](reports/errors/mc22_s42_fp_samples.png)) bunların çoğu açıkça görünen, taze kraterler. Sorun, eşiğin iki tarafa ayrı ayrı uygulanması: katalogda 1.4 km olan bir kraterin çapı 1.6 km tahmin edilirse, tespit filtreden geçer ama katalog krateri geçmez ve sonuç FP sayılır.

**5. Recall'ı sınırlayan başlıca etken farklı bölgede kayan skor kalibrasyonu.**

| FN nedeni | MC-22 s42 | MC-22 s7 | MC-12 |
|---|---|---|---|
| Tespit var ama skoru eşiğin altında | 24 | 10 | **668** |
| Tespit var ama çap/konum toleransı aşılmış | 8 | 7 | 34 |
| Hiç tespit yok | 12 | 8 | 289 |
| ≥16 km (tarama ayarlarının kapsamı dışında) | 7 | 3 | 110 |
| Toplam FN | 51 | 28 | 1 101 |

MC-12'de kaçırılan kraterlerin %61'ini model aslında bulmuş, ama skorları MC-22'de seçilen 0.59 eşiğinin altında kalmış. Eşiği 0.30'a indirmek MC-12'de F1'i 0.59'dan 0.71'e çıkarıyor (recall 0.42'den 0.61'e). Aynı eşik MC-22'de sonucu belirgin şekilde değiştirmiyor: seed 42'de 0.68'den 0.71'e çıkıyor, seed 7'de 0.80'den 0.77'ye düşüyor. Yani eşik eğitim bölgesinde makul, ama model yeni bir yüzey tipinde daha az emin. Pratikte iki seçenek var: farklı bölgeler için daha düşük bir eşik kullanmak ya da az sayıda etiketle eşiği bölgeye göre yeniden ayarlamak. Not: 0.277'lik "oracle" eşik MC-12 test verisinin kendisinde seçildi, bu yüzden iyimser bir üst sınır ([rapor](reports/mc12_yolo_eval_oracle/report.json)).

Kaçırılan örnekler ([MC-22](reports/errors/mc22_s42_fn_samples.png), [MC-12](reports/errors/mc12_fn_samples.png)) üç gruba ayrılıyor:
- açıkça görünen ama düşük skor almış küçük kraterler,
- çok aşınmış, kenarı neredeyse görünmeyen "hayalet" kraterler,
- 16 km'den büyük kraterler.

**6. Boyut–frekans dağılımı.**
- MC-22'de (seed 7) YOLO'nun SFD'si 1.5–6 km aralığında katalog eğrisini yakından izliyor. Daha büyük çaplarda örnek sayısı çok az.
- MC-12'de model SFD'si her çapta katalogun yaklaşık yarısında kalıyor (recall ≈ 0.4) ve 20 km üstünde kesiliyor. Bu haliyle model, farklı bir bölgede **mutlak** krater yoğunluğu ve dolayısıyla yaş tahmini için kullanılamaz. Eğitim bölgesine benzer yüzeylerde kullanım daha makul.

**7. Çap tahmini iyi.** Eşleşen kraterlerde medyan mutlak çap hatası %3 civarında ve sistematik sapma yok (işaretli medyan hata −%0.3 ile +%1.1 arası). Bu, 100 m/px çözünürlükte 1.5 km'lik bir kraterde yaklaşık 0.5 piksellik hata demek.

### 10.4 ONNX ve INT8: hız ve doğruluk

Eğitilmiş model gömülü ya da GPU'suz bir ortama taşınacaksa iki soru önemli: ne kadar hızlanıyor ve ne kaybediyor? Model ONNX'e (FP32) ve statik INT8'e çevrildi ([`export_onnx.py`](src/export_onnx.py)); doğruluk, 10.2'deki sahne bazında değerlendirmenin aynısıyla ölçüldü. INT8 kalibrasyonunda yalnızca 100 eğitim karosu kullanıldı.

| Test | Biçim | Eşik | Precision | Recall | F1 | AP |
|---|---|---|---:|---:|---:|---:|
| MC-22 s42 | PyTorch = ONNX FP32 | 0.59 | 0.85 | 0.57 | 0.68 | 0.646 |
| | INT8, aynı eşik | 0.59 | 0.89 | 0.53 | 0.66 | 0.646 |
| | INT8, eşik doğrulamada yeniden seçildi | 0.58 | 0.86 | 0.53 | 0.66 | 0.646 |
| MC-22 s7 | PyTorch = ONNX FP32 | 0.57 | 0.87 | 0.74 | 0.80 | 0.758 |
| | INT8, aynı eşik | 0.57 | 0.88 | 0.76 | 0.82 | 0.773 |
| | INT8, eşik doğrulamada yeniden seçildi | 0.44 | 0.88 | 0.77 | 0.82 | 0.773 |
| MC-12 | PyTorch = ONNX FP32 | 0.59 | 0.96 | 0.42 | 0.59 | 0.639 |
| | INT8, aynı eşik | 0.59 | 0.97 | 0.36 | **0.52** | 0.631 |
| | INT8, eşik doğrulamada yeniden seçildi | 0.58 | 0.96 | 0.39 | 0.55 | 0.631 |

| Biçim | Dosya | 1 iş parçacığı | 4 iş parçacığı |
|---|---:|---:|---:|
| PyTorch FP32 | 5.5 MB (FP16 saklanıyor) | 103 ms | 53 ms |
| ONNX Runtime FP32 | 10.7 MB | 72 ms | 38 ms |
| ONNX Runtime INT8 | 3.3 MB | **47 ms** | **30 ms** |

Süreler 640 px'lik tek karonun ileri geçiş medyanı (karo okuma ve NMS hariç); Intel Xeon 2.30 GHz, paylaşımlı sanal makine.

- **ONNX FP32 kayıpsız.** Test sonuçları PyTorch ile aynı.
- **INT8 sıralamayı koruyor, skorları kaydırıyor.** Testlerde AP en fazla 0.008 düşüyor. Ama aynı kraterlerin skoru medyan 0.04–0.05 azalıyor. Skorların zaten düşük olduğu MC-12'de bu, sabit eşikte F1'i 0.59'dan 0.52'ye indiriyor. Eşiği yeniden seçmek kaybın yaklaşık yarısını geri veriyor. Yalnızca AP'ye bakan biri bu kaybı görmez.
- **s7'deki +0.02 iyileşme değil, gürültü.** Fark 109 kraterde 2–3 tespit.
- **Bütün modeli nicemlemek modeli bozuyor.** Çıktı tensöründe kutu koordinatları (0–640) ile skorlar (0–1) yan yana. Tek bir INT8 ölçeği ikisine birden uygulanınca bütün skorlar 0'a yuvarlanıyor (AP = 0). Bu yüzden başlığın son 24 düğümü FP32 bırakıldı; [`tests/test_onnx.py`](tests/test_onnx.py) bunu iki yönde de sınıyor.
- **Sınır:** Ölçüm masaüstü/sunucu CPU'sunda. Jetson gibi bir kartta TensorRT ile hız ve kayıp farklı olur; elimde donanım olmadığı için ölçmedim. Ham sonuçlar: [`reports/onnx/`](reports/onnx/).

### 10.5 İki ölçekli çıkarım: büyük kraterler

10.2'de ≥20 km kraterlerin neredeyse hiçbiri bulunamıyordu; başlıca nedeni karo örtüşmesiydi ([7.6](#76-büyük-sahnede-çıkarım)). [`infer_multiscale.py`](src/infer_multiscale.py) sahneyi 4 kat küçültüp aynı modelle bir kez daha tarıyor ve oradan yalnızca ≥10 km tespitleri alıyor. Yeniden eğitim yok; 4 kat ve 10 km, örtüşme geometrisinden önceden seçildi, skora bakılarak ayarlanmadı. Eşik de değişmedi.

| Test | Çıkarım | Precision | Recall | F1 | AP | FP | ≥20 km recall |
|---|---|---:|---:|---:|---:|---:|---:|
| MC-22 s42 | tek ölçek | 0.85 | 0.57 | 0.68 | 0.65 | 12 | 0/6 |
| | iki ölçek | 0.86 | 0.61 | **0.71** | **0.67** | 12 | 3/6 |
| MC-22 s7 | tek ölçek | 0.87 | 0.74 | 0.80 | 0.76 | 12 | 0/3 |
| | iki ölçek | 0.87 | 0.75 | **0.81** | **0.77** | 12 | 1/3 |
| MC-12 | tek ölçek | 0.96 | 0.42 | 0.59 | 0.64 | 38 | 0.18 (n=114) |
| | iki ölçek | 0.96 | 0.45 | **0.61** | **0.66** | 40 | **0.42** |
| MC-20 | tek ölçek | 0.95 | 0.50 | 0.65 | 0.66 | 44 | 0.16 (n=134) |
| | iki ölçek | 0.94 | 0.53 | **0.68** | **0.69** | 50 | **0.47** |

Asıl kanıt MC-12 ve MC-20; MC-22'de büyük krater sayısı çok az. MC-20 sonradan eklendi ve ayarlara dokunulmadan aynı kazancı verdi. 50 km üstü hâlâ büyük ölçüde kaçıyor (bulunan: MC-12'de 1/19, MC-20'de 9/30).

### 10.6 Çap eşiğinin sınır etkisi

10.2'de 1.5 km eşiği katalog ve tespitlere ayrı ayrı uygulanıyor. Katalogda 1.4 km olan bir krater 1.6 km tahmin edilirse FP, tersi olursa FN sayılıyor. `evaluate.py --boundary ignore` önce bütün tespitleri bütün katalogla eşleştiriyor, sonra eşiği yalnızca katalog çapına uyguluyor. Skor eşiği her ölçüt için yine doğrulamada seçildi (YOLO ve Hough için değişmedi).

| Test | Yöntem | F1, eski ölçüt | F1, sınır düzeltmeli | AP, eski | AP, düzeltmeli |
|---|---|---:|---:|---:|---:|
| MC-22 s42 | YOLO11n | 0.68 | **0.73** | 0.65 | **0.73** |
| | Hough | 0.46 | 0.48 | 0.36 | 0.39 |
| MC-22 s7 | YOLO11n | 0.80 | **0.85** | 0.76 | **0.85** |
| | Hough | 0.70 | 0.73 | 0.59 | 0.62 |
| MC-12 | YOLO11n | 0.59 | 0.59 | 0.64 | **0.69** |
| | Hough | 0.40 | 0.42 | 0.27 | 0.29 |
| MC-20 | YOLO11n | 0.65 | 0.66 | 0.66 | **0.71** |
| | Hough | 0.51 | 0.55 | 0.36 | 0.39 |

- MC-22'de YOLO'nun 12 yanlış alarmının 6'sı bu sınır etkisinden geliyordu.
- MC-12 ve MC-20'de F1 neredeyse değişmiyor, çünkü oradaki kaybın nedeni sınır değil, düşük skorlar.
- Özet tablosu ve 10.2, sonuçlar geriye dönük değişmesin diye eski (daha katı) ölçütle bırakıldı. Kod varsayılanı da o (`--boundary strict`).

### 10.7 Yeni bölgede eşik için kaç etiket yeter?

10.3'teki 5. madde, yeni bölgedeki kaybın büyük kısmının skor eşiğinden geldiğini gösterdi. [`few_label_threshold.py`](src/few_label_threshold.py) pratik soruyu ölçüyor: yeni bölgede küçük bir alan elle etiketlenip eşik orada seçilse ne kadar geri kazanılır? Sahne 8×8 bloğa (~111 km) bölünüyor, rastgele k blok etiketli sayılıyor, eşik orada seçilip **kalan** bloklarda ölçülüyor; 2000 çekiliş. Model yeniden eğitilmiyor.

| Etiketli blok | MC-12: krater (medyan) | MC-12 F1 (%10–%90 çekiliş) | MC-20: krater (medyan) | MC-20 F1 (%10–%90 çekiliş) |
|---:|---:|---|---:|---|
| 0 (MC-22 eşiği) | 0 | 0.59 | 0 | 0.65 |
| 1 | 27 | 0.69 (0.67–0.71) | 23 | 0.72 (0.70–0.74) |
| 4 | 116 | 0.70 (0.69–0.71) | 95 | 0.74 (0.72–0.75) |
| 16 | 473 | 0.70 (0.69–0.72) | 383 | 0.74 (0.73–0.75) |
| olabilecek en iyi eşik | – | 0.71 | – | 0.74 |

![Az etiketle eşik düzeltme](reports/few_label/few_label_threshold.png)

- Yaklaşık 25 etiketli krater, eşik seçiminden doğan kaybın çoğunu geri veriyor (MC-12'de %86'sı, MC-20'de %77'si). Daha fazla etiket çok az şey katıyor.
- Kalan kayıp eşikle düzelmez; onun için modelin kendisi değişmeli.
- **Sınır:** "Etiketli" bloklar burada katalogdan geliyor. Elle etiketlemede eksik ya da farklı çizilmiş kraterler sonucu bozabilir. Ham tablo: [`few_label_threshold.csv`](reports/few_label/few_label_threshold.csv).

### 10.8 İki bölgeyle eğitim

Soru: aynı miktarda veri tek bölge yerine iki bölgeden gelirse model yeni bir bölgeye daha iyi genelleniyor mu? Aynı YOLO11n yine 152 karoyla eğitildi, ama 76'sı MC-22'den, 76'sı MC-20'den ([`mix_regions.py`](src/mix_regions.py)). Diğer bütün eğitim ayarları birebir aynı; etiket sayısı da yakın (2 264'e karşı 2 224 kutu). Eşik, iki bölgenin doğrulama karoları birleştirilerek seçildi ([`pooled_threshold.py`](src/pooled_threshold.py): 0.47). MC-12'yi iki model de görmedi.

İki düzen de sabit karolarla üç eğitim tohumuyla (42, 0, 1) eğitildi ([`run_seeds.sh`](run_seeds.sh)). Eşik her koşuda yalnızca o koşunun doğrulama karolarında seçildi. Tabloda ortalama F1, parantezde tohum sırasıyla tek tek koşular:

| Test | Yalnızca MC-22 | MC-22 + MC-20 | Ortalama fark | En kötü iki bölgeli − en iyi tek bölgeli koşu |
|---|---|---|---|---|
| **MC-12, iki model için de görülmemiş** | 0.57 (0.59, 0.57, 0.55) | **0.71** (0.73, 0.67, 0.74) | +0.15 | **+0.09** |
| MC-20 test karoları, artık eğitim bölgesi | 0.64 (0.61, 0.66, 0.66) | **0.76** (0.79, 0.74, 0.76) | +0.12 | +0.08 |
| MC-22 s42 test karoları | 0.68 (0.68, 0.68, 0.68) | 0.71 (0.71, 0.68, 0.76) | +0.03 | 0.00 (aralıklar örtüşüyor) |

MC-12'de en kötü iki bölgeli koşu, en iyi tek bölgeli koşuyu hem F1'de hem AP'de geçiyor (ortalama AP 0.65 → 0.70). Yani oradaki kazanç tohum şansı değil. MC-22'de ise kazanç iddia edilemez.

Tohum 42'nin ayrıntısı ve test alanı üzerinden bootstrap aralıkları:

| Test | Yalnızca MC-22: P / R / F1 / AP | MC-22 + MC-20: P / R / F1 / AP | F1 farkı (%95 GA) |
|---|---|---|---|
| **MC-12, iki model için de görülmemiş** (1 914 krater) | 0.96 / 0.42 / 0.59 / 0.64 | 0.89 / 0.61 / **0.73** / **0.70** | +0.14 (0.12–0.16) |
| MC-20 test karoları (155), artık eğitim bölgesi | 0.92 / 0.46 / 0.61 / 0.69 | 0.88 / 0.72 / **0.79** / **0.76** | +0.18 (0.09–0.28) |
| MC-22 s42 test karoları (119) | 0.85 / 0.57 / 0.68 / 0.65 | 0.88 / 0.60 / 0.71 / 0.66 | +0.03 (−0.02–0.08) |

- **Kazancın çoğu, yeni bölgeye daha iyi taşınan eşikten geliyor.** Her modele MC-12'deki en iyi eşiği verilirse ortalama fark 0.15'ten 0.04'e iniyor (0.71 → 0.75). AP'nin 0.06 artması, sıralamanın da iyileştiğini gösteriyor. Bu iki küçük fark da en kötü koşu çiftinde korunuyor.
- Tohumlar arasında MC-12'de recall 0.39–0.43'ten 0.53–0.65'e çıkıyor, precision 0.96–0.97'den 0.86–0.94'e iniyor.
- Eşiğin MC-20 doğrulama karolarını da görmesi bir avantaj sağlamadı: yalnızca MC-22 doğrulama karolarıyla seçilen eşik iki tohumda aynı, tohum 1'de 0.45 yerine 0.49 çıktı.
- MC-22'de performans düşüşü görülmedi; oradaki +0.03 ise gürültüden ayrılamıyor.
- Tek bölgeli model de MC-12'de ~25 etiketle, yeniden eğitilmeden 0.69'a çıkıyor ([10.7](#107-yeni-bölgede-eşik-için-kaç-etiket-yeter)). Yeni bölgede hiç etiket yoksa çeşitli veri, biraz etiket varsa eşik ayarı ucuz bir ilk adım.
- **Sınır:** Düzen başına üç tohum, eğitimden eğitime değişimi ancak kabaca gösterir. Tek bölge çifti ve tek karo seçimi denendi.

Aksi belirtilmedikçe bu sayfadaki diğer sonuçlar yalnızca MC-22 ile eğitilen modellere ait. Dosyalar: [bütün tohumlar](reports/mixed/seeds.csv), [tohum özeti](reports/mixed/seeds_summary.csv), [tohum 42](reports/mixed/summary.csv), [bootstrap](reports/mixed/bootstrap_ci.csv), [MC-12 grafiği](reports/mixed/mc12_evaluation.png).

```bash
python src/mix_regions.py --regions data/processed data/mc20/processed --n-train 152 --out data/mixed
python src/train.py --data data/mixed/data.yaml --model yolo11n.pt --epochs 80 --patience 20 --batch 8 --device cpu --name yolo11n_mixed
bash run_seeds.sh 42 0 1     # tohum 42 ağırlıkları hazır olmalı; 0 ve 1'i eğitir, üçünü de değerlendirir
python src/seed_summary.py --runs results/seeds --out reports/mixed
```

### 10.9 Hangi boydaki kraterler kaçıyor?

MC-12'de katalog çapına göre bulunan krater oranı. YOLO değerleri üç eğitim tohumunun ortalaması, parantez içindekiler 111 km'lik blokların yeniden örneklenmesiyle bulunan %95 güven aralığı ([tablo](reports/size/recall_by_size.csv)).

| Çap (km) | Krater | Hough | YOLO, yalnızca MC-22 | YOLO, MC-22 + MC-20 |
|---|---:|---:|---|---|
| 1.5–2 | 657 | 0.10 | 0.11 (0.08–0.14) | **0.39** (0.35–0.45) |
| 2–3 | 501 | 0.35 | 0.48 (0.42–0.55) | **0.68** (0.62–0.74) |
| 3–5 | 275 | 0.59 | 0.76 (0.70–0.82) | **0.82** (0.77–0.87) |
| 5–10 | 236 | 0.35 | 0.67 (0.61–0.73) | **0.82** (0.77–0.87) |
| 10–20 | 131 | 0.07 | 0.57 (0.47–0.65) | **0.76** (0.67–0.83) |
| ≥ 20 | 114 | 0.00 | 0.17 (0.11–0.23) | **0.24** (0.17–0.30) |

- **Kaçan kraterlerin yarısı 1.5–2 km çapında**, yani yalnızca 15–20 piksel genişliğinde. Bu aralıkta yalnızca MC-22 ile eğitilen YOLO, taşınan eşiğiyle Hough'tan iyi değil.
- Bu kayıpların yarıya yakını bulunuyor ama düşük skor alıyor: mümkün olan en iyi eşikle bu aralıkta recall 0.11'den 0.51'e çıkıyor. 1.5 km sınırı da burada kayıp ekleyebilir, çünkü 1.4 km ölçülen 1.6 km'lik krater eleniyor; bunun payını ölçmedim.
- İki bölgeyle eğitimin fazladan bulduğu kraterlerin yarısı da bu aralıkta. Tohuma en duyarlı aralık da bu (0.27–0.48).
- 20 km ve üstünde daha iyi bir eşik pek işe yaramıyor (0.17 → 0.22), çünkü karolar bu kraterler için küçük. Çözümü iki ölçekli tarama ([`infer_multiscale.py`](src/infer_multiscale.py)).

![Çapa göre recall](reports/size/recall_by_size.png)

```bash
S=results/seeds     # run_seeds.sh çıktıları
python src/size_recall.py --out reports/size --setups "Hough=results/mc12/hough_eval" \
    "YOLO, one training region=$S/mc22_42/mc12,$S/mc22_0/mc12,$S/mc22_1/mc12" \
    "YOLO, two training regions=$S/mixed_42/mc12,$S/mixed_0/mc12,$S/mixed_1/mc12"
```

## 11. Bilinen sınırlamalar

- **Test kümeleri küçük.** MC-22'deki her test kümesinde ~110 krater var ve sonuçlar seed'e göre belirgin şekilde oynuyor (F1 0.68–0.80). Blok bootstrap aralığı MC-22'de çok geniş (seed 42: 0.50–0.89, [10.3](#103-yorum)). Bu iki koşuda test kümesi de değişiyor. Karolar sabitken üç eğitim tohumunun MC-22 F1'i 0.68'de kalıyor ([10.8](#108-iki-bölgeyle-eğitim)); yani oynamanın kaynağı büyük olasılıkla test karolarının seçimi.
- **Hough ayarı küçük bir doğrulama kümesinde yapıldı.** 24 ayar, 89 krater üzerinde karşılaştırıldı. Validation'dan teste düşüş (F1 0.76 → 0.46) bu seçimin gürültüye uyduğunu gösteriyor.
- **Katalog bir "gerçek" değil, bir referans.** Robbins kataloğu elle oluşturuldu; aşınmış kraterlerde çap ve konum belirsizliği yüksek. Hata analizi, FP'lerin çoğunun katalogdaki bir kraterin üzerinde olduğunu gösterdi. Bunlar eşik ve tolerans sınırı nedeniyle FP sayılıyor, gerçek hata değil.
- **Çap eşiği iki tarafa ayrı uygulanıyor.** Ana tablolar bu katı ölçütle; etkisi [10.6](#106-çap-eşiğinin-sınır-etkisi)'da ölçüldü (MC-22'de F1 yaklaşık 0.05 düşük çıkıyor).
- **1 km altındaki kraterler etiketsiz.** THEMIS'te 0.5–1 km arası kraterler görülebiliyor ama katalogda yok. Eğitimde bunlar "arka plan" olarak öğretiliyor.
- **Skor kalibrasyonu bölgeye bağlı.** MC-22'de seçilen eşik MC-12'de recall'ı belirgin şekilde düşürüyor (bkz. 10.3, madde 5).
- **Büyük kraterler.** Tek ölçekli taramada ~16 km'den büyük kraterler kaybolabiliyor (bkz. [7.6](#76-büyük-sahnede-çıkarım)). İki ölçekli tarama bunu kısmen çözüyor ([10.5](#105-iki-ölçekli-çıkarım-büyük-kraterler)); 50 km üstü hâlâ zayıf.
- **Kutu dairesel nesneler için ideal temsil değil.** Eliptik ve üst üste binmiş kraterlerde çap tahmini bozulur.
- **Hough'un en-boy düzeltmesi tek bir enlem kullanıyor.** Sahne merkezinin enlemi kullanılıyor; 15°'lik bölgelerde hata küçük, geniş enlem aralıklarında artar.
- **Sadece CPU, sadece YOLO11n.** Daha büyük modeller ve daha uzun eğitim denenmedi. Bu sonuçlar bir üst sınır değil, bir başlangıç noktası.
- **Uzamsal bölme veri kaybettiriyor.** 324 karonun 99'u tampon olarak atıldı.
- **Mozaik artefaktları.** THEMIS mozaiğinde dikiş izleri ve farklı yerel saatlerden gelen aydınlatma farkları var.

---

## 12. Sonraki adımlar

Öncelik sırasıyla:

1. **Daha fazla eğitim verisi ve bölme seed'i.** Bölgeyi büyütmek (ör. MC-22'nin tamamı) ve en az 3–5 farklı uzamsal bölmeyle koşmak.
2. **Bölgeler arası eğitim: daha çok bölge.** İki bölgeyle kazanç üç tohumda da korundu ([10.8](#108-iki-bölgeyle-eğitim)). Sırada üçüncü bir eğitim bölgesi ve farklı karo seçimleri var.
3. **GPU ile daha büyük model.** `yolo11s` / `yolo11m` ve daha yüksek giriş çözünürlüğü (küçük kraterler için).
4. **Ek kanal olarak DEM.** MOLA ya da HRSC topografyası; kraterler topografik çukurlar, yükseklik bilgisi aydınlatmadan bağımsız ek sinyal sağlar.
5. **Yüksek enlemler.** Karoları yerel izdüşüme (ortografik/stereografik) yeniden örneklemek. `Projector` izdüşümden bağımsız yazıldığı için etiket tarafı değişmeden çalışır.
6. **Alternatif yöntem.** DeepMoon (Silburt et al., 2019) tarzı U-Net + halka şablon eşleştirmesi ile karşılaştırma.
7. **Yaş tahmini.** Homojen bir jeolojik birimde model SFD'si ile CraterStats üzerinden model yaşı hesaplayıp katalogdan elde edilen yaşla karşılaştırmak.

---

## 13. Kaynaklar

- Robbins, S. J., & Hynek, B. M. (2012). A new global database of Mars impact craters ≥1 km: 1. Database creation, properties, and parameters. *Journal of Geophysical Research: Planets*, 117, E05004.
- Edwards, C. S., Nowicki, K. J., Christensen, P. R., Hill, J., Gorelick, N., & Murray, K. (2011). Mosaicking of global planetary image datasets: 1. Techniques and data processing for Thermal Emission Imaging System (THEMIS) multi-spectral data. *Journal of Geophysical Research*, 116, E10008.
- Silburt, A., Ali-Dib, M., Zhu, C., Jackson, A., Valencia, D., Kissin, Y., Tamayo, D., & Menou, K. (2019). Lunar crater identification via deep learning. *Icarus*, 317, 27–38.
- Hartmann, W. K. (2005). Martian cratering 8: Isochron refinement and the chronology of Mars. *Icarus*, 174, 294–320.
- Ultralytics YOLO dokümantasyonu: https://docs.ultralytics.com
- PROJ / pyproj: https://proj.org, https://pyproj4.github.io/pyproj
