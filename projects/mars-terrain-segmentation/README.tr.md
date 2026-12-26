# Mars Rover Zemin Segmentasyonu: AI4Mars + U-Net

[English](README.md) | **Türkçe**

Curiosity (MSL) rover'ının Navcam görüntülerinde her pikseli dört zemin sınıfından birine atayan bir semantik segmentasyon boru hattı: **toprak, ana kaya (bedrock), kum, büyük kaya**. Bu tür bir harita, rover'ın rota planlamasında hangi bölgenin geçilebilir olduğunu belirlemenin girdisidir. Örneğin kum tekerleklerin saplanma riskini, büyük kaya ise çarpma riskini gösterir.

> **Durum:** U-Net (ResNet34) 16 bin kitle etiketli görüntüyle Colab'da eğitildi ve JPL uzmanlarının etiketlediği 322 test görüntüsünde değerlendirildi. Ayrıntılar: [Sonuçlar](#9-sonuçlar).
>
> **Özet** (test min1, 1024 px; mIoU = sınıf başına IoU ortalaması):
>
> | Model | mIoU | Toprak | Ana kaya | Kum | Büyük kaya |
> |---|---:|---:|---:|---:|---:|
> | Random Forest (el yapımı öznitelikler) | 0.372 | 0.499 | 0.497 | 0.460 | 0.031 |
> | U-Net R34 | 0.669 | 0.916 | 0.802 | 0.855 | 0.102 |
> | U-Net R34 + büyük kaya logit kaydırması (doğrulamada seçildi) | **0.674** | 0.916 | 0.808 | 0.856 | 0.114 |
>
> U-Net, Random Forest'tan mIoU'da +0.30 iyi. Toprak, ana kaya ve kumda IoU 0.80–0.92. Büyük kayada model başarısız (IoU ~0.11). Gerçek büyük kayaların yarısından fazlası bulunuyor, ama bu sınıf için verilen tahminlerin %89'u yanlış. Bu yanlış tahminlerin çoğu, uzmanların ana kaya dediği piksellere düşüyor. Hata, uzmanların da daha az uzlaştığı bölgelerde yoğunlaşıyor ([9.4](#94-büyük-kaya-hatası-nereden-geliyor)). Doğrulamada işe yarayan kalibrasyon testte bunu çözmüyor.

---

## İçindekiler

1. [Problem](#1-problem)
2. [Veri seti](#2-veri-seti)
3. [Klasör yapısı](#3-klasör-yapısı)
4. [Kurulum ve çalıştırma](#4-kurulum-ve-çalıştırma)
5. [Veri bölme: neden sol'e göre gruplama](#5-veri-bölme-neden-sole-göre-gruplama)
6. [Yöntem](#6-yöntem)
7. [Değerlendirme](#7-değerlendirme)
8. [Doğrulama: smoke test](#8-doğrulama-smoke-test)
9. [Sonuçlar](#9-sonuçlar)
10. [Bilinen sınırlamalar](#10-bilinen-sınırlamalar)
11. [Kaynaklar ve lisans](#11-kaynaklar-ve-lisans)

---

## 1. Problem

- **Girdi:** 1024×1024 gri tonlamalı Navcam görüntüsü.
- **Çıktı:** Aynı boyutta bir sınıf haritası. Her piksel 0 (toprak), 1 (ana kaya), 2 (kum) ya da 3 (büyük kaya) değerini alır.
- **Etiketsiz pikseller (255):** gökyüzü, rover gövdesi, 30 m'den uzak bölgeler ve etiketçilerin uzlaşamadığı yerler. Bu pikseller kayba ve metriklere girmez.

Metrik olarak **mIoU** (sınıf başına kesişim/birleşim oranlarının ortalaması) kullanılır. Piksel doğruluğu da raporlanır, ancak tek başına yanıltıcıdır: eğitim verisinde büyük kaya piksellerin %1'inden azını oluşturur. Bu sınıfı hiç tahmin etmeyen bir model bile yüksek piksel doğruluğu alabilir.

## 2. Veri seti

**AI4Mars** (NASA JPL; Swan ve ark., CVPR Workshops 2021). Zenodo kaydı 15995036, `ai4mars-dataset-merged-0.6.zip` (16.2 GB, CC-BY-4.0). Bu projede yalnızca MSL Navcam alt kümesi kullanılıyor (~6.1 GB).

| Küme | Görüntü | Etiket kaynağı | Not |
|---|---:|---|---|
| Eğitim (`labels/train`) | 16 064 | Kitle kaynaklı. Her görüntü en az 3 kişi tarafından etiketlendi; bir piksel, etiketçilerin en az 2/3'ü aynı sınıfı verdiyse etiketli kabul ediliyor. | 30 m ötesi ve rover gövdesi maskeli |
| Test (`labels/test/masked-gold-min{1,2,3}-100agree`) | 322 | JPL uzmanları; %100 uzlaşma | min1/2/3: bir pikselin sayılması için en az 1/2/3 uzmanın etiketlemiş olması gerekiyor |

Kendi incelemem (400 eğitim + 99 test görüntüsü üzerinde):

- **Örtüşme:** Eğitim ve test kümesinde ortak görüntü yok. Görüntü adındaki uzay aracı saatinden türetilen gün grupları da ortak değil: eğitimde 1 447 gün, testte 48 gün var.
- **Sınıf dağılımı:** Aşağıdaki tablo etiketli piksellerin sınıflara göre oranını verir. Doğrulama ve test satırları tam kümelerin değerlendirme sonuçlarından hesaplandı. Eğitim satırı 500 görüntülük örneklemden alındı.

  | Küme | Toprak | Ana kaya | Kum | Büyük kaya |
  |---|---:|---:|---:|---:|
  | Eğitim (kitle) | 0.37 | 0.51 | 0.11 | 0.0077 |
  | Doğrulama (kitle, 1 731 görüntü) | 0.305 | 0.570 | 0.119 | 0.0059 |
  | Test min1 (uzman, 322 görüntü) | 0.459 | 0.309 | 0.231 | 0.0020 |

- **Dağılım farkı:** Testte kum oranı doğrulamanın yaklaşık iki katı, ana kaya oranı yaklaşık yarısı. Büyük kaya ise testte üç kat daha nadir. Doğrulama skoru (kitle etiketli) ile test skoru (uzman etiketli) bu yüzden farklı çıkıyor; bkz. [9.4](#94-büyük-kaya-hatası-nereden-geliyor).

**Seçici indirme.** `download_ai4mars.py` 16 GB'lık zip'in tamamını indirmez:

1. Zip'in merkezi dizinini HTTP Range isteğiyle okur.
2. Yalnızca gereken dosyaları indirir: Navcam görüntüsü, eğitim/test etiketi, rover ve menzil maskeleri, belgeler.
3. Her dosyayı tek bir Range isteğiyle çeker, açar ve CRC32 ile doğrular.

Yarıda kalırsa tekrar çalıştırılabilir; tamamlanmış dosyaları atlar. `--limit N` seçeneği küçük bir alt küme indirir.

## 3. Klasör yapısı

```
mars-terrain-segmentation/
├── src/
│   ├── common.py            # sınıflar, dosya eşleştirme, gün (sol) gruplama, metrikler, renklendirme
│   ├── download_ai4mars.py  # Zenodo zip'inden seçici indirme (HTTP Range)
│   ├── make_splits.py       # train/val (sol'e göre gruplu) + test listeleri, normalizasyon, sınıf ağırlıkları
│   ├── dataset.py           # PyTorch Dataset + augmentasyon
│   ├── baseline_rf.py       # el yapımı öznitelikler + Random Forest
│   ├── train.py             # U-Net / DeepLabV3+ / FPN eğitimi (segmentation_models_pytorch)
│   ├── evaluate.py          # 1024 px'de değerlendirme: mIoU, karışıklık matrisi, örnek görseller
│   ├── tune_bias.py         # büyük kaya logit kaydırmasının doğrulamada seçimi
│   └── report.py            # eğitim eğrisi + karşılaştırma tablosu (Markdown)
├── notebooks/train_colab.ipynb   # Colab/Kaggle'da uçtan uca eğitim
├── tests/                        # smoke_test.sh (küçük alt küme ya da SYNTH=1 ile sentetik veri), make_synthetic.py
├── reports/                      # sonuç tabloları (CSV) ve görseller
└── requirements.txt
```

`data/` ve `runs/` klasörleri depoya girmez.

## 4. Kurulum ve çalıştırma

**GPU'da (önerilen):** [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) dosyasını Colab'da açın ve T4 GPU seçip hücreleri sırayla çalıştırın. Ağırlıklar ve raporlar Google Drive'a yazılır. Oturum koparsa hücreleri tekrar çalıştırmak yeterlidir; eğitim kaldığı epoch'tan devam eder.

**Elle:**

```bash
pip install -r requirements.txt pytest
cd src
python download_ai4mars.py --out ../data/ai4mars --workers 32              # ~6.1 GB
python make_splits.py --data ../data/ai4mars --out ../data/splits
python baseline_rf.py --splits ../data/splits --out ../runs/rf --n-train 2000
python evaluate.py --pred-dir ../runs/rf/pred --splits ../data/splits --out ../reports/rf
python train.py --splits ../data/splits --out ../runs/unet_r34 --epochs 25 --size 512 --batch 16
python evaluate.py --ckpt ../runs/unet_r34/best.pt --splits ../data/splits --out ../reports/unet_r34 --tta
python tune_bias.py --ckpt ../runs/unet_r34/best.pt --splits ../data/splits --out ../reports/unet_r34_bias --tta
python evaluate.py --ckpt ../runs/unet_r34/best.pt --splits ../data/splits --out ../reports/unet_r34_bias --tta \
    --bias-json ../reports/unet_r34_bias/bias.json
python report.py --log ../runs/unet_r34/log.csv \
    --metrics "U-Net R34=../reports/unet_r34/metrics.json" "RF baseline=../reports/rf/metrics.json" --out ../reports
```

**Süre:**

- **Kod ve CPU testi:** Tamamlandı.
- **Veri indirme:** Not defteri Colab'da tam zip'i tek bağlantıyla indirir ve yalnızca Navcam klasörünü açar. `download_ai4mars.py` ile seçici indirme Colab'da 32 paralel bağlantıyla denendi; Zenodo istekleri `HTTP 429 Too Many Requests` ile reddetti. Betik artık varsayılan olarak 4 bağlantı kullanıyor ve 429 gelince `Retry-After` kadar bekliyor. Bu ayarla Colab'da yeniden denenmedi.
- **GPU eğitimi (ölçüldü):** Colab GPU'sunda epoch başına ~473 s, 25 epoch toplam ~3.3 saat. GPU türünü kaydetmedim. Oturum koparsa `--resume` ile devam edilir; çıktılar Drive'a yazılır.
- **Değerlendirme:** 322 × 3 test + 1 731 doğrulama görüntüsü, TTA ile yaklaşık 2 dakika.

## 5. Veri bölme: neden sol'e göre gruplama

Navcam aynı gün içinde aynı sahneden çok sayıda, birbirine çok benzeyen görüntü çeker. Örnek alt kümede gün başına medyan 8, en fazla 72 görüntü var. Doğrulama kümesi rastgele seçilirse, modelin eğitimde neredeyse aynısını gördüğü sahneler doğrulamaya düşer ve skor şişer. Bu bir veri sızıntısıdır.

Bunu önlemek için `make_splits.py` görüntüleri güne göre gruplar. Gün, görüntü adındaki uzay aracı saati (SCLK, saniye) 88 775.244 s'ye (bir sol) bölünerek bulunur. Ardından günlerin %10'u bütünüyle doğrulamaya ayrılır. Bu gün indeksi görev sol numarasıyla birebir aynı değildir; arada sabit bir kayma vardır. Ancak aynı gün çekilmiş görüntüleri aynı gruba koymak için yeterlidir.

Model seçimi (en iyi epoch) doğrulama kümesinde yapılır. Test kümesi yalnızca son raporlamada kullanılır.

## 6. Yöntem

### Baseline: Random Forest

Derin modelin katkısını ölçebilmek için basit bir karşılaştırma noktası kullanılıyor:

- **Çözünürlük:** Görüntü 256 px'e küçültülür.
- **Öznitelikler (piksel başına 9 adet):**
  - parlaklık,
  - 5 ve 15 piksellik pencerelerde yerel ortalama ve standart sapma (doku),
  - Sobel gradyanı,
  - iki ölçekte Laplacian-of-Gaussian,
  - normalize satır konumu. Navcam'de satır konumu yaklaşık olarak mesafeyle ilişkilidir: alttaki pikseller rover'a yakın, üsttekiler uzaktır.
- **Eğitim örneği:** Her eğitim görüntüsünden en fazla 2 000 etiketli piksel örneklenir.
- **Nadir sınıflar:** `class_weight="balanced_subsample"` kullanılır, yoksa büyük kaya hiç tahmin edilmez.

### Ana model: U-Net

| Ayar | Değer | Gerekçe |
|---|---|---|
| Mimari | U-Net, ResNet34 encoder (ImageNet ön-eğitimli), 1 kanal giriş | Segmentasyonda yaygın, T4'e sığan bir başlangıç noktası. `--arch deeplabv3plus` ve `--arch fpn` de destekleniyor. |
| Giriş boyutu | 512 px (1024'ten küçültülmüş) | Bellek ve hız. Bedeli: küçük kayalarda ayrıntı kaybı. |
| Kayıp | Çapraz entropi, `ignore_index=255`; sınıf ağırlığı ∝ 1/√frekans | Tam ters frekans büyük kayaya ~70 kat ağırlık verir ve eğitimi kararsızlaştırır. Karekök daha yumuşaktır; büyük kaya ~2.6, ana kaya ~0.33 ağırlık alır. |
| Optimizasyon | AdamW, lr 3e-4, ısınma + kosinüs azalma, karışık hassasiyet (AMP) | |
| Augmentasyon | Rastgele kırpma (alanın %40–100'ü), yatay çevirme, parlaklık/kontrast/gama | Dikey çevirme ve döndürme yok: Navcam yere bakar ve ufuk/mesafe yönü anlam taşır. |
| Model seçimi | Doğrulama mIoU'su en yüksek epoch | |
| Son işlem | Büyük kaya logit'ine sabit b ≤ 0 eklenmesi; b doğrulamada seçilir | Ağırlıklı kayıp çıktıları kabaca log(ağırlık) kadar kaydırır. Bu adım precision–recall dengesini geri almayı dener. Bkz. [9.5](#95-büyük-kaya-logit-kaydırması). |

## 7. Değerlendirme

- **Çözünürlük:** Değerlendirme **1024 px orijinal çözünürlükte** yapılır. Model çıktısı (logit) bilineer olarak büyütülür, sonra argmax alınır. Bu yüzden düşük çözünürlüğün bedeli metriklere yansır.
- **TTA (isteğe bağlı):** Yatay çevrilmiş görüntünün tahminiyle ortalama alınır.
- **Metrikler:** Sınıf başına IoU, recall ve precision; mIoU; piksel doğruluğu. Tüm piksellerden birikmiş bir karışıklık matrisi raporlanır. Ayrıca görüntü başına mIoU'nun medyanı verilir.
- **Raporlanan kümeler:** test min1, min2, min3 ve doğrulama. Ana sonuç **min1**'dir, çünkü en çok pikseli içerir. min3 yalnızca üç uzmanın da etiketlediği, en güvenilir ama en seyrek pikselleri içerir.

## 8. Doğrulama: smoke test

`tests/smoke_test.sh` dosyası şu adımları küçük alt kümede çalıştırır:

1. 400 eğitim + 99 test görüntüsünü indirir.
2. Bölmeleri oluşturur.
3. 48 görüntüyle 2 epoch eğitir, ardından `--resume` ile 3. epoch'a devam eder.
4. Değerlendirmeyi yapar.
5. RF baseline'ı çalıştırır.
6. Raporu üretir.

CPU'da toplam ~2–5 dakika sürer. Bu testin üç sınırı var:

- Bu ortamda ön-eğitimli ağırlıklar indirilemediği için smoke test U-Net'i **ağırlıksız** başlatır.
- Smoke test U-Net'i yalnızca 48 görüntüyle eğitir.
- Bu yüzden testin ürettiği sayılar modelin başarısı hakkında bilgi vermez. Test yalnızca kodun uçtan uca çalıştığını gösterir.

Yapılan ek kontroller:

- **Bölme:** Doğrulama ve eğitim günleri ayrık. Test günleriyle ortak gün sayısı 0.
- **Gün sınırı:** Saati sol uzunluğuna bölmek, sınır gündüze denk gelseydi aynı günü ikiye ayırırdı. Yerel alt kümedeki 499 görüntünün tamamı sol'ün 0.29–0.77 aralığında çekilmiş; sınır (0.0) çekim yapılmayan geceye düşüyor. [`tests/test_common.py`](tests/test_common.py) bunu ve metrikleri sınıyor.
- **İndirme:** İndirilen her dosyanın CRC32 değeri zip'teki değerle aynı. Tek istekli indirme ile iki istekli ilk sürüm bayt bayt aynı dosyaları üretti.
- **Devam etme:** `--resume` doğru epoch'tan devam ediyor; log dosyası kopmadan sürüyor.

## 9. Sonuçlar

Tüm sayılar 1024 px'de ve yatay çevirme TTA'sıyla hesaplandı (RF için TTA yok).

**Kaynak dosyalar** (`reports/` altında):
- `*/metrics.json`: sınıf başına IoU, precision ve recall, karışıklık matrisleri.
- `unet_r34/log.csv`: eğitim kaydı.
- `unet_r34_bias/bias_sweep.csv`: logit kaydırması taraması.
- `comparison.md`: özet tablo.

Bu dosyalar Colab'daki çıktılardan aktarıldı. Aktarımı doğrulamak için her mIoU, karışıklık matrislerinden yeniden hesaplandı; hepsi Colab değerleriyle birebir aynı çıktı. Grafikler bu dosyalardan yeniden çizildi. Tek istisna örnek tahmin görseli; o, Colab çıktısının ekran görüntüsü.

### 9.1 Ana tablo (IoU)

| Model | Küme | n | mIoU | Piksel doğr. | Toprak | Ana kaya | Kum | Büyük kaya |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RF baseline | test min1 | 322 | 0.372 | 0.651 | 0.499 | 0.497 | 0.460 | 0.031 |
| RF baseline | test min2 | 322 | 0.385 | 0.672 | 0.528 | 0.496 | 0.499 | 0.016 |
| RF baseline | test min3 | 322 | 0.397 | 0.690 | 0.557 | 0.478 | 0.527 | 0.026 |
| RF baseline | val | 1731 | 0.401 | 0.693 | 0.448 | 0.630 | 0.451 | 0.073 |
| U-Net R34 | test min1 | 322 | 0.669 | 0.923 | 0.916 | 0.802 | 0.855 | 0.102 |
| U-Net R34 | test min2 | 322 | 0.716 | 0.961 | 0.962 | 0.878 | 0.927 | 0.097 |
| U-Net R34 | test min3 | 322 | 0.803 | 0.983 | 0.983 | 0.932 | 0.966 | 0.330 |
| U-Net R34 | val | 1731 | 0.829 | 0.974 | 0.954 | 0.963 | 0.919 | 0.481 |
| U-Net R34, b = −1.75 | test min1 | 322 | **0.674** | 0.925 | 0.916 | 0.808 | 0.856 | 0.114 |
| U-Net R34, b = −1.75 | test min2 | 322 | 0.724 | 0.963 | 0.962 | 0.885 | 0.928 | 0.123 |
| U-Net R34, b = −1.75 | test min3 | 322 | 0.834 | 0.983 | 0.983 | 0.934 | 0.966 | 0.451 |
| U-Net R34, b = −1.75 | val | 1731 | 0.848 | 0.976 | 0.954 | 0.966 | 0.919 | 0.555 |

**Hangi satır esas alınmalı:**
- Ana sonuç **test min1** satırıdır, çünkü en çok pikseli kapsar.
- min2 ve min3 yalnızca en az 2 ya da 3 uzmanın etiketlediği pikselleri içerir. Bunlar daha az belirsiz, sınırlardan uzak pikseller. Bu yüzden min1 → min3 artışı bir model başarısı değil, kolay piksellerin seçilmesinin sonucu.

### 9.2 Precision ve recall (test min1)

| Model | | Toprak | Ana kaya | Kum | Büyük kaya |
|---|---|---:|---:|---:|---:|
| RF baseline | precision / recall | 0.70 / 0.63 | 0.63 / 0.71 | 0.65 / 0.61 | 0.03 / 0.31 |
| U-Net R34 | precision / recall | 0.97 / 0.94 | 0.86 / 0.93 | 0.97 / 0.88 | 0.11 / 0.57 |
| U-Net R34, b = −1.75 | precision / recall | 0.97 / 0.94 | 0.86 / 0.93 | 0.97 / 0.88 | 0.13 / 0.47 |

<img src="reports/unet_r34/confusion_test_min1.png" width="420" alt="Karışıklık matrisi, U-Net, test min1">

Diğer kümelerin ve modellerin karışıklık matrisleri `reports/<model>/confusion_<küme>.png` dosyalarında.

### 9.3 Gözlemler

**U-Net ile RF arasındaki fark.** mIoU'da fark +0.30. En büyük kazanç kumda: 0.46'dan 0.86'ya. Kum rover için en riskli zemin olduğu için pratikte en önemli iyileşme bu. RF yalnızca yerel doku ve parlaklık özniteliklerini görüyor. Kumu ana kayadan ve topraktan ayırmak ise daha geniş bağlam gerektiriyor; U-Net'in encoder–decoder yapısı bu bağlamı sağlıyor.

**Kumun %12'si kaçıyor.** Kum precision'ı 0.97 ile yüksek, recall'u ise 0.88. Kaçırılan kum piksellerinin neredeyse tamamı ana kaya olarak etiketleniyor (kumun %11'i). Rota planlaması açısından bu iki hatanın ağırlığı farklı:
- Kum yerine ana kaya demek, tehlikeli bir zemini güvenli göstermek demektir.
- Tersi, güvenli bir zemini gereksiz yere riskli göstermektir.

Bu yüzden ilk hata türü daha önemli. Bunun bir nedeni, kaya yüzeylerini örten ince kum örtüsü olabilir; görsel olarak doğrulamadım.

**Piksel doğruluğu yanıltıcı.** U-Net'in test min1 piksel doğruluğu 0.923, mIoU'su 0.669. Aradaki farkın neredeyse tamamı büyük kayadan geliyor. Büyük kaya dışındaki üç sınıfın IoU ortalaması 0.858.

**Görüntü başına bakınca durum daha kötü.** Test min1'de görüntü başına mIoU'nun medyanı 0.573 (RF: 0.417). Tüm pikseller birlikte hesaplanan 0.669'dan düşük olmasının sebebi şu: görüntü başına hesapta, içinde birkaç büyük kaya pikseli olan bir görüntü, o sınıfta ~0 IoU alıyor ve görüntünün ortalamasını aşağı çekiyor.

**Eğitim eğrisi.** Eğitim kaybı 25 epoch boyunca düşüyor. Doğrulama mIoU'su ~18. epoch'tan sonra 0.82 civarında sabitleniyor; en iyi epoch 22. Doğrulamada düşüş olmadığı için belirgin bir aşırı uyum görünmüyor. Daha uzun eğitimin anlamlı kazanç getireceğini düşünmüyorum. Büyük kaya IoU'su epoch'tan epoch'a en çok oynayan sınıf (0.10–0.47); seçilen epoch'a bağımlılığı da en yüksek olan o.

![Eğitim eğrisi](reports/training_curves.png)

**Örnek tahminler** (test min1, b = 0). Sağdaki sütunda renkler tüm piksellere boyanmış, ama metriklere yalnızca uzman etiketi olan pikseller giriyor:

![Örnekler](reports/samples_test_min1.jpg)

Görsellerde dikkat çeken üç şey:
1. **Rover gövdesi ve ufuk.** Rover gövdesi ve ufuk/gökyüzü genellikle büyük kaya ya da toprak olarak boyanıyor. Bu pikseller etiketsiz olduğu için metriklere girmiyor; gerçek kullanımda da rover maskesi (MXY) ve 30 m menzil maskesi bunları dışarıda bırakır. Yine de modelin "zemin değil" diye bir çıktısı yok.
2. **Kum alanları.** Ana kaya üzerindeki geniş kum alanları (2. sıra) doğru ayrılıyor. Ana kaya plakaları arasındaki dar kum şeritleri (6. sıra) ise kaçırılıyor. 512 px'e küçültme bu şeritleri birkaç piksele indiriyor.
3. **Karanlık sahne.** 4. sıradaki karanlık sahnede ana kaya ile kum karışıyor.

### 9.4 Büyük kaya hatası nereden geliyor

Testte (min1) model büyük kaya diye 1.98 milyon piksel etiketliyor. Bunların yalnızca 218 bini gerçekten büyük kaya (precision 0.11). Yanlış pozitiflerin %86'sı uzmanın **ana kaya** dediği piksellerden geliyor (1.52 milyon). Kalanın çoğu kumdan (0.20 milyon) geliyor.

**Doğrulama ile karşılaştırma.** Yanlış pozitif / doğru pozitif oranı doğrulamada 0.84, testte 8.1. Bu ~10 katlık fark dört etkenin çarpımı. Aşağıda yalnızca ana kayadan gelen yanlış pozitifler sayıldı:

| Etken | Doğrulama | Test min1 | Etkisi |
|---|---:|---:|---:|
| Büyük kayanın etiketli piksellerdeki payı | %0.59 | %0.20 | ×3.0 (daha nadir) |
| Ana kayanın büyük kaya diye etiketlenme oranı | %0.65 | %2.53 | ×3.9 |
| Ana kayanın payı | %57 | %31 | ×0.54 |
| Büyük kaya recall'u | 0.81 | 0.57 | ×1.4 |

İki etken baskın:
- Büyük kaya testte üç kat daha nadir.
- Model testteki ana kayayı dört kat daha sık büyük kaya sanıyor.

**İkinci etkeni uzman uzlaşması ayırıyor.** min1, min2 ve min3 kümelerini karşılaştırınca, ana kayanın büyük kaya diye etiketlenme oranı şöyle:

| Ana kaya pikselleri | Büyük kaya diye etiketlenme oranı |
|---|---:|
| Üç uzmanın da etiketlediği (min3) | %0.54 |
| Yalnızca 1–2 uzmanın etiketlediği (min1 − min3) | %4.1 |
| Doğrulama (kitle) | %0.65 |

Üç uzmanın hemfikir olduğu ana kayada modelin hata oranı doğrulamadakiyle aynı düzeyde. Hatanın fazlası, uzmanların daha az etiketlediği, yani muhtemelen sınırlara yakın ve belirsiz bölgelerde. Bu ayrımı veri setinin kendisi sağlıyor. Ancak "belirsiz bölge" yorumu bir çıkarım; pikselleri tek tek görsel olarak incelemedim.

**min3 sonucu.** min3'te recall 1.0, yani üç uzmanın da büyük kaya dediği her piksel bulunuyor. Precision ise 0.33. Buradaki düşük precision'ın ana sebebi sınıfın aşırı nadir olması: büyük kaya, min3'teki etiketli piksellerin %0.07'si.

### 9.5 Büyük kaya logit kaydırması

Eğitimde büyük kaya kayıpta ~2.6, ana kaya ~0.33 ağırlık aldı. Ağırlıklı çapraz entropi, modelin tahminlerini yaklaşık log(ağırlık) kadar yüksek ağırlıklı sınıf lehine kaydırır; bu da recall'u artırıp precision'ı düşürür. Tam düzeltme yaklaşık log(0.33 / 2.6) ≈ −2.1 olurdu.

**Yöntem.** Bunu geri almak için büyük kaya logit'ine bir sabit b eklendi. b, **yalnızca doğrulama kümesinde**, −4 ile 0 arasında 0.25 adımla tarandı. Test kümesi bu seçime hiç girmedi.

<img src="reports/unet_r34_bias/bias_sweep.png" width="520" alt="Logit kaydırması taraması">

**Doğrulama sonucu.** En iyi değer **b = −1.75**; bu, ağırlıklardan beklenen −2.1'e yakın. Büyük kaya için:
- precision 0.54 → 0.73,
- recall 0.81 → 0.70,
- IoU 0.48 → 0.56.

mIoU 0.829'dan 0.848'e çıkıyor; diğer sınıflar neredeyse hiç etkilenmiyor.

**Testteki etkisi küçük.**

| Test min1, büyük kaya | b = 0 | b = −1.75 |
|---|---:|---:|
| Yanlış pozitif piksel | 1 761 114 | 1 172 486 (−%33) |
| Doğru pozitif piksel | 218 285 | 177 810 (−%19) |
| Precision / recall | 0.110 / 0.571 | 0.132 / 0.465 |
| IoU | 0.102 | 0.114 |
| IoU, min3 | 0.330 | 0.451 |

**Yorum.**
- Kaydırma yanlış pozitifleri azaltıyor, ama doğru pozitifler de azalıyor (%33'e karşı %19). Yanlış pozitifler hâlâ doğru pozitiflerin 6,6 katı olduğu için net kazanç küçük.
- Sebebi 9.4'teki bulgu: testteki hatanın çoğu, kayıp ağırlıklarından doğan genel bir kaymadan değil, belirsiz ana kaya bölgelerinden geliyor. Tek bir sabit bu iki durumu birbirinden ayıramıyor.
- min3'te (belirsizliği az pikseller) kaydırma daha etkili: IoU 0.33'ten 0.45'e çıkıyor. Bu da aynı yorumla uyumlu.

## 10. Bilinen sınırlamalar

- **Eğitim etiketleri gürültülü:** Kitle kaynaklı etiketler, 2/3 uzlaşmayla bile, özellikle toprak/kum ve toprak/ana kaya sınırlarında tutarsız. Doğrulama skoru da bu gürültüyü taşır.
- **Test kümesi küçük:** 322 görüntü 48 günden geliyor. Sınıf başına IoU'nun, özellikle büyük kaya için, varyansı yüksek olacak.
- **Büyük kaya pratikte kullanılamaz durumda:** Testte IoU 0.11, precision 0.11–0.13. Bu model rota planlamasında büyük kaya tespiti için güvenilir değil. Toprak, ana kaya ve kum için sonuçlar daha güçlü.
- **Tek eğitim:** Tek seed, tek mimari, tek giriş boyutu. Sonuçların seed'e bağlı değişkenliği ölçülmedi.
- **Çözünürlük kaybı:** 512 px'e küçültme ince kum dalgalarını ve küçük kayaları bulanıklaştırır. Kayan pencereyle (tile) tam çözünürlükte çıkarım denenmedi.
- **Bağlam eksik:** Görüntüler gri tonlamalı ve tek kare. Stereo derinlik ve renk kullanılmıyor; veri setinde stereo eşleri var, ama bu projede kullanılmadı.
- **Platform testleri eksik:** Not defteri Colab'da çalıştırıldı. Kaggle'da denenmedi; Kaggle'da `/kaggle/temp` klasörünün yeterli disk alanına sahip olduğu varsayılıyor, bunu doğrulamadım.
- **Literatürle karşılaştırma yok:** Sonuçları AI4Mars makalesindeki sayılarla doğrudan karşılaştırmadım. Veri sürümü (merged-0.6) ve bölme farklı olabilir.

### Sonraki adımlar

1. **Büyük kaya hatasının kaynağı:** Testteki büyük kaya yanlış pozitiflerini görüntü üzerinde işaretleyip incelemek. 9.4'teki "belirsiz bölge" yorumunu doğrudan test etmek için.
2. **Tam çözünürlükte çıkarım:** 1024 px görüntüde kayan pencereyle çıkarım. Dar kum şeritleri ve küçük kayalar için.
3. **Farklı kayıp fonksiyonları:** Ağırlıksız kayıp ile Dice + CE karşılaştırması. Ağırlıklandırmanın testte gerçekten yarar sağlayıp sağlamadığını görmek için.
4. **Değişkenlik ölçümü:** İkinci bir seed ile eğitim.

## 11. Kaynaklar ve lisans

- R. M. Swan, D. Atha, H. A. Leopold, M. Gildner, S. Oij, C. Chiu, M. Ono, "AI4Mars: A Dataset for Terrain-Aware Autonomous Driving on Mars," *CVPR Workshops*, 2021.
- Veri: AI4Mars, Zenodo kayıt 15995036, CC-BY-4.0. Veri ve etiketler bu depoya konmaz; `download_ai4mars.py` ile indirilir.
- Model kütüphanesi: [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).
