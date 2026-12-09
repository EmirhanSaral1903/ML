# Mars Krater Tespiti: THEMIS + Robbins Kataloğu + YOLO

Mars yüzeyindeki çarpma kraterlerini termal kızılötesi görüntülerden otomatik olarak tespit eden ve sonucu bilimsel bir krater kataloğuyla, krater bazında doğrulayan uçtan uca bir boru hattı.

Projenin iki bileşeni, onu sıradan bir "YOLO ile nesne tespiti" alıştırmasından ayırır:

1. **Etiketler hazır alınmıyor, üretiliyor.** Bilimsel bir krater kataloğu (enlem, boylam, çap) rasterin kendi koordinat sistemine izdüşürülerek etiket elde ediliyor. Harita izdüşümünün getirdiği bozulma (equirectangular'da 1/cos φ yatay uzama) açıkça hesaba katılıyor.
2. **Değerlendirme bilimsel bir çıktıya bağlanıyor.** mAP'nin yanında krater boyut–frekans dağılımı (SFD) katalogla karşılaştırılıyor. SFD, krater sayımıyla yüzey yaşı tahmininin temel girdisi.

> **Durum:** Kod tamamlandı ve sentetik veriyle uçtan uca test edildi (bkz. [Doğrulama](#9-doğrulama-sentetik-veri-ile-test)). Gerçek THEMIS verisiyle eğitim **henüz yapılmadı**. [Sonuçlar](#10-sonuçlar) bölümü gerçek deney yapıldığında doldurulacak.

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

Bu yüzden ilk sürümde **THEMIS + Robbins** kullanılıyor. Minimum etiket boyutu **15 px (≈ 1.5 km)** seçildi:

- YOLO için 10 px'in altındaki nesneler zaten zor.
- Böylece kataloğun ~1 km tamlık sınırının üstünde güvenli bir pay bırakılıyor.

CTX'e geçmek istersen ya kendi etiketlemen gereken küçük bir bölge seçmelisin ya da daha küçük çaplara inen bölgesel bir katalog bulmalısın.

---

## 3. Klasör yapısı

```
mars-crater-detection/
├── README.md                 # bu dosya
├── requirements.txt
├── run_pipeline.sh           # gerçek veri için tüm adımlar
├── src/
│   ├── common.py             # katalog okuma, izdüşüm (Projector), karo okuma, NMS
│   ├── make_labels.py        # katalog -> YOLO karoları + etiketler
│   ├── visualize_labels.py   # etiket kontrolü (eğitimden önce ZORUNLU)
│   ├── split.py              # uzamsal train/val/test bölmesi + data.yaml
│   ├── scene.py              # büyük sahnede kayan pencere tespiti (ortak)
│   ├── hough_baseline.py     # klasik baseline
│   ├── train.py              # YOLO eğitimi
│   ├── infer_large.py        # YOLO ile sahne çıkarımı
│   └── evaluate.py           # eşleştirme, metrikler, SFD
├── tests/
│   ├── make_synthetic.py     # yapay kraterli Mars GeoTIFF + katalog üretir
│   ├── check_labels.py       # izdüşüm geometrisini sayısal olarak doğrular
│   └── smoke_test.sh         # boru hattını sentetik veriyle uçtan uca çalıştırır
├── data/                     # (git'e girmez)
│   ├── raw/                  # indirilen raster ve katalog
│   └── processed/            # make_labels / split çıktıları
├── results/                  # (git'e girmez) tahminler, raporlar, grafikler
└── runs/                     # (git'e girmez) YOLO eğitim çıktıları ve ağırlıklar
```

`data/`, `results/`, `runs/`, `*.tif` ve `*.pt` dosyaları `.gitignore` ile depo dışında tutulur. Veri ve ağırlıklar depoya konmaz; bu README nasıl yeniden üretileceklerini anlatır.

---

## 4. Kurulum

```bash
cd projects/mars-crater-detection
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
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
- **Boyut:** 8 891 × 8 891 px, yaklaşık 790 bin km². Merkezi rasterin içinde kalan 2 657 krater var; bunların 1 103'ünün çapı ≥ 1.5 km.

Etiket kontrol görüntüsü (Adım 2) kutuların kraterlerle hizalı olduğunu gösterdi. Bu, Robbins kataloğu ile USGS kontrollü mozaiğinin bu bölgede aynı koordinat çerçevesinde olduğunu doğruluyor. Gözle fark edilebilir sistematik bir kayma yok; kontrol 100 m/px çözünürlüğünde, yani birkaç piksel hassasiyetinde yapıldı.

---

## 6. Boru hattı: adım adım

Tüm adımları tek seferde çalıştırmak için `bash run_pipeline.sh` kullanabilirsin. Script, etiket kontrol görüntüsünü ürettikten sonra senin onayını bekler. Aşağıda her adım ayrı ayrı anlatılıyor.

### Adım 1: Etiket üretimi ([`make_labels.py`](src/make_labels.py))

```bash
python src/make_labels.py \
    --raster data/raw/themis_region.tif \
    --catalog data/raw/RobbinsCraters_20121016.tsv \
    --out data/processed --tile 640 --stride 512 --min-px 15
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
python src/split.py --data data/processed --block-px 5120 --ratios 0.7 0.15 0.15
# ya da belirli bir bölgeyi test için ayır:
python src/split.py --data data/processed --test-region <lon_min> <lon_max> <lat_min> <lat_max>
```

Raster 5120×5120 px'lik bloklara bölünür. Her blok tek bir kümeye atanır; iki bloğa taşan karolar "buffer" olarak atılır. Neden böyle yapıldığı [7.4](#74-uzamsal-bölme-ve-veri-sızıntısı)'te anlatılıyor.

Çıktılar:
- `yolo/{train,val,test}/{images,labels}/`: orijinal dosyalara sembolik bağlantı. Windows'ta `--copy` kullan.
- `yolo/data.yaml`: Ultralytics veri tanımı.
- `split.csv`: karo → küme eşlemesi.

Konsoldaki özet tabloda her kümenin karo ve krater sayısı görünür. Bir küme boş kalırsa `--block-px` değerini küçült.

### Adım 4: Hough baseline ([`hough_baseline.py`](src/hough_baseline.py))

```bash
python src/hough_baseline.py --raster data/raw/themis_region.tif --meta data/processed/meta.json \
    --out results/hough_preds.csv --split-csv data/processed/split.csv --split test
```

`--min-r`, `--max-r`, `--param2` parametrelerini **validation** kümesinde ayarla, teste dokunma. Daha sonra aynı ayarla test kümesinde bir kez çalıştır.

### Adım 5: YOLO eğitimi ([`train.py`](src/train.py))

```bash
python src/train.py --data data/processed/yolo/data.yaml --model yolo11s.pt --epochs 100 --device 0
```

- Ağırlıklar ve eğitim grafikleri `runs/crater/baseline/` altına yazılır. En iyi model: `weights/best.pt`.
- Eğitim bitince model test kümesinde otomatik olarak değerlendirilir ve karo bazında mAP50 / mAP50-95 yazdırılır.
- Augmentasyon ayarlarının gerekçesi [7.5](#75-yolo-eğitim-ayarları)'te.

### Adım 6: Sahne çıkarımı ([`infer_large.py`](src/infer_large.py))

```bash
python src/infer_large.py --raster data/raw/themis_region.tif \
    --weights runs/crater/baseline/weights/best.pt --meta data/processed/meta.json \
    --out results/yolo_preds.csv --split-csv data/processed/split.csv --split test --device 0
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

| Çıktı | İçerik |
|---|---|
| `report.json` | P, R, F1, AP, eşik, TP/FP/FN, çap aralığına göre recall/precision, çap ve merkez hataları |
| `matches.csv` | Her tespitin eşleştiği katalog krateri (−1 = yanlış pozitif) |
| `evaluation.png` | PR eğrisi, kümülatif SFD (katalog ve model), tahmin–katalog çap saçılım grafiği |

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

`split.py` raster'i bloklara böler, her bloğu tek bir kümeye atar ve **iki bloğa taşan karoları atar**. Böylece farklı kümelerdeki karolar tek bir piksel bile paylaşmaz. Bunun bedeli bir miktar veri kaybı: sentetik testte 36 karodan 11'i atıldı. `--block-px` büyüdükçe bu oran azalır, ama küme sayısı az olur ve oranlar hedeften sapar. Gerçek bir bölge için 5120 px (THEMIS'te ≈ 512 km) makul bir başlangıç noktası.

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
| `patience` | 30 | Erken durdurma |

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

Hough'un THEMIS'te iyi çalışması beklenmiyor. Kraterler net kenar halkası olan daireler değil; gölgeli çanaklar, aşınmış kenarlar ve üst üste binmiş yapılar. Baseline'ın amacı karşılaştırma noktası sağlamak.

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

*Gerçek THEMIS verisiyle deney yapıldığında doldurulacak.* Önerilen tablo:

**Bölge:** … (lon … – …, lat … – …) · **Test alanı:** … km² · **Katalog (D ≥ 1.5 km, test):** … krater
**Eşleştirme toleransları:** merkez 0.25·D, çap 0.25·D · **Eşik:** validation'da seçildi

| Yöntem | P | R | F1 | AP | Recall 1.5–3 km | Recall 3–10 km | Recall > 10 km | Medyan çap hatası |
|---|---|---|---|---|---|---|---|---|
| Hough | | | | | | | | |
| YOLO11s | | | | | | | | |

Tabloya eklenecekler:
- `results/*_eval/evaluation.png` grafikleri,
- başarılı ve başarısız tespitlerden örnek karolar,
- **başarısız denemeler ve nedenleri.**

---

## 11. Bilinen sınırlamalar

- **Katalog bir "gerçek" değil, bir referans.** Robbins kataloğu elle oluşturuldu; aşınmış ve belirsiz kraterlerde tutarsızlıklar olabilir. Modelin bulduğu bazı "yanlış pozitifler" aslında katalogda eksik kalmış gerçek kraterler olabilir. Bunu ölçmek için rastgele FP örneklerini gözle incelemek gerekir.
- **Kutu dairesel olmayan şekilleri temsil etmiyor.** Eksen hizalı kutu, dairesel bir nesne için ideal temsil değil. Eliptik ve üst üste binmiş kraterlerde çap tahmini bozulur.
- **Hough'un aspect düzeltmesi tek bir enlem kullanıyor.** Geniş enlem aralığı kaplayan sahnelerde düzeltme kenarlarda yanlış olur. YOLO tarafı bundan etkilenmez, çünkü etiketler krater bazında doğru uzamayla üretiliyor.
- **Büyük kraterler.** 160 px örtüşme ile ~16 km'den büyük kraterler sahne çıkarımında kaybolabilir (bkz. [7.6](#76-büyük-sahnede-çıkarım)). Ayrıca 640 px karoya sığmayan (> 64 km) kraterler bu kurulumla tespit edilemez.
- **Çap sınırında kenar etkisi.** `--min-diam-km` hem katalog hem tespitlere ayrı ayrı uygulanıyor. Gerçek çapı 1.55 km olup 1.45 km tahmin edilen bir krater FN sayılır. Sınırdaki birkaç kraterin etkisi küçük, ama sıfır değil.
- **Uzamsal bölme veri kaybettiriyor.** Tampon karolar atılıyor.
- **Mozaik artefaktları.** THEMIS mozaiğinde dikiş izleri ve farklı yerel saatlerde çekilmiş görüntülerden gelen aydınlatma farkları var. Model bu artefaktları krater sanabilir.

---

## 12. Sonraki adımlar

Öncelik sırasıyla:

1. Gerçek veriyle ilk deneyi tamamla ve [Bölüm 10](#10-sonuçlar)'u doldur.
2. Eşik ve Hough parametrelerini validation kümesinde seç; teste sadece bir kez dokun.
3. Yanlış pozitif ve yanlış negatiflerden örnekleri gözle incele ve hata türlerini sınıflandır: aşınmış krater, ikincil krater, mozaik dikişi, yanlış çap, vb.
4. Yüksek enlemler: her karoyu merkezine göre yerel bir izdüşüme (örneğin ortografik ya da stereografik) yeniden örnekleyerek kraterleri tekrar daireselleştir. `Projector` sınıfı izdüşümden bağımsız yazıldığı için etiket tarafı değişmeden çalışır.
5. Karşılaştırma için ikinci bir yöntem: DeepMoon (Silburt et al., 2019) yaklaşımındaki gibi U-Net ile krater kenarı halkalarını segmente edip şablon eşleştirmesi yapmak.
6. Görüntüye ek kanal olarak DEM (MOLA ya da HRSC) eklemek. Kraterler topografik çukurlar; yükseklik bilgisi aydınlatmadan bağımsız ek sinyal sağlar.
7. Homojen bir jeolojik birimde model SFD'si ile CraterStats üzerinden model yaşı hesaplayıp katalogdan elde edilen yaşla karşılaştırmak.

---

## 13. Kaynaklar

- Robbins, S. J., & Hynek, B. M. (2012). A new global database of Mars impact craters ≥1 km: 1. Database creation, properties, and parameters. *Journal of Geophysical Research: Planets*, 117, E05004.
- Edwards, C. S., Nowicki, K. J., Christensen, P. R., Hill, J., Gorelick, N., & Murray, K. (2011). Mosaicking of global planetary image datasets: 1. Techniques and data processing for Thermal Emission Imaging System (THEMIS) multi-spectral data. *Journal of Geophysical Research*, 116, E10008.
- Silburt, A., Ali-Dib, M., Zhu, C., Jackson, A., Valencia, D., Kissin, Y., Tamayo, D., & Menou, K. (2019). Lunar crater identification via deep learning. *Icarus*, 317, 27–38.
- Hartmann, W. K. (2005). Martian cratering 8: Isochron refinement and the chronology of Mars. *Icarus*, 174, 294–320.
- Ultralytics YOLO dokümantasyonu: https://docs.ultralytics.com
- PROJ / pyproj: https://proj.org, https://pyproj4.github.io/pyproj
