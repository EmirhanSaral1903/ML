# Mars Rover Zemin Segmentasyonu: AI4Mars + U-Net

Curiosity (MSL) rover'ının Navcam görüntülerinde her pikseli dört zemin sınıfından birine atayan bir semantik segmentasyon boru hattı: **toprak, ana kaya (bedrock), kum, büyük kaya**. Bu tür bir harita, rover'ın rota planlamasında hangi bölgenin geçilebilir olduğunu belirlemenin girdisidir. Örneğin kum tekerleklerin saplanma riskini, büyük kaya ise çarpma riskini gösterir.

> **Durum:** Kod tamamlandı. Küçük bir alt kümede (400 eğitim görüntüsü) uçtan uca CPU testi geçiyor. **GPU eğitimi henüz yapılmadı**, bu yüzden aşağıda gerçek sonuç yok. Eğitim [Colab not defteri](notebooks/train_colab.ipynb) ile yapılacak; sonuçlar gelince [Sonuçlar](#9-sonuçlar) bölümü doldurulacak.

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
- **Sınıf dağılımı:** Aşağıdaki tablo etiketli piksellerin sınıflara göre oranını verir.

  | Küme | Toprak | Ana kaya | Kum | Büyük kaya | Etiketsiz piksel |
  |---|---:|---:|---:|---:|---:|
  | Eğitim | 0.37 | 0.51 | 0.11 | 0.007 | 0.45 |
  | Test min1 | 0.57 | 0.23 | 0.20 | 0.003 | 0.39 |

- **Dağılım farkı:** Test kümesinde kum oranı eğitim kümesinin yaklaşık iki katı, ana kaya oranı ise yarısı. Doğrulama skoru (kitle etiketli) ile test skoru (uzman etiketli) bu yüzden farklı çıkabilir.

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
│   └── report.py            # eğitim eğrisi + karşılaştırma tablosu (Markdown)
├── notebooks/train_colab.ipynb   # Colab/Kaggle'da uçtan uca eğitim
├── tests/smoke_test.sh           # küçük alt kümede CPU testi
├── reports/                      # (eğitimden sonra) metrikler ve görseller
└── requirements.txt
```

`data/` ve `runs/` klasörleri depoya girmez.

## 4. Kurulum ve çalıştırma

**GPU'da (önerilen):** [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) dosyasını Colab'da açın ve T4 GPU seçip hücreleri sırayla çalıştırın. Ağırlıklar ve raporlar Google Drive'a yazılır. Oturum koparsa hücreleri tekrar çalıştırmak yeterlidir; eğitim kaldığı epoch'tan devam eder.

**Elle:**

```bash
pip install -r requirements.txt
cd src
python download_ai4mars.py --out ../data/ai4mars --workers 32              # ~6.1 GB
python make_splits.py --data ../data/ai4mars --out ../data/splits
python baseline_rf.py --splits ../data/splits --out ../runs/rf --n-train 2000
python evaluate.py --pred-dir ../runs/rf/pred --splits ../data/splits --out ../reports/rf
python train.py --splits ../data/splits --out ../runs/unet_r34 --epochs 25 --size 512 --batch 16
python evaluate.py --ckpt ../runs/unet_r34/best.pt --splits ../data/splits --out ../reports/unet_r34 --tta
python report.py --log ../runs/unet_r34/log.csv \
    --metrics "U-Net R34=../reports/unet_r34/metrics.json" "RF baseline=../reports/rf/metrics.json" --out ../reports
```

**Süre:**

- **Kod ve CPU testi:** Tamamlandı.
- **Veri indirme:** Bu ortamda ~1–1.6 MB/s ölçüldü; bu hızla 6.1 GB yaklaşık 1–1.5 saat sürer. Colab'daki hızı ölçmedim.
- **GPU eğitimi:** T4'te epoch başına süreyi ölçmedim. Eğitim betiği her epoch'un süresini yazdırır; ilk epoch'tan sonra toplam süre hesaplanabilir. Kabaca tahminim 25 epoch için birkaç saat; bu bir ölçüm değil. Colab'ın ücretsiz sürümünde oturum süresi sınırlı olduğundan `--resume` ve Drive'a yazma bunun için var.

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
- **İndirme:** İndirilen her dosyanın CRC32 değeri zip'teki değerle aynı. Tek istekli indirme ile iki istekli ilk sürüm bayt bayt aynı dosyaları üretti.
- **Devam etme:** `--resume` doğru epoch'tan devam ediyor; log dosyası kopmadan sürüyor.

## 9. Sonuçlar

*Henüz yok. GPU eğitimi yapıldıktan sonra burası şunlarla doldurulacak:*

- RF ve U-Net karşılaştırma tablosu (`reports/comparison.md`),
- eğitim eğrisi,
- karışıklık matrisleri,
- örnek tahminler,
- hata analizi.

## 10. Bilinen sınırlamalar

- **Eğitim etiketleri gürültülü:** Kitle kaynaklı etiketler, 2/3 uzlaşmayla bile, özellikle toprak/kum ve toprak/ana kaya sınırlarında tutarsız. Doğrulama skoru da bu gürültüyü taşır.
- **Test kümesi küçük:** 322 görüntü 48 günden geliyor. Sınıf başına IoU'nun, özellikle büyük kaya için, varyansı yüksek olacak.
- **Büyük kaya çok nadir:** Etiketli piksellerin %0.3–0.7'si. Bu sınıfın IoU'sunun düşük çıkması beklenir. Kayıp ağırlıklandırma bunu kısmen hafifletir, ama çözmez.
- **Çözünürlük kaybı:** 512 px'e küçültme ince kum dalgalarını ve küçük kayaları bulanıklaştırır. Kayan pencereyle (tile) tam çözünürlükte çıkarım denenmedi.
- **Bağlam eksik:** Görüntüler gri tonlamalı ve tek kare. Stereo derinlik ve renk kullanılmıyor; veri setinde stereo eşleri var, ama bu projede kullanılmadı.
- **Platform testleri eksik:** Not defteri bu ortamda Colab/Kaggle üzerinde çalıştırılarak denenmedi; yalnızca içindeki komutlar yerelde test edildi. Kaggle'da `/kaggle/temp` klasörünün yeterli disk alanına sahip olduğu varsayılıyor; bunu doğrulamadım.
- **Literatürle karşılaştırma yok:** Sonuçları AI4Mars makalesindeki sayılarla doğrudan karşılaştırmadım. Veri sürümü (merged-0.6) ve bölme farklı olabilir.

## 11. Kaynaklar ve lisans

- R. M. Swan, D. Atha, H. A. Leopold, M. Gildner, S. Oij, C. Chiu, M. Ono, "AI4Mars: A Dataset for Terrain-Aware Autonomous Driving on Mars," *CVPR Workshops*, 2021.
- Veri: AI4Mars, Zenodo kayıt 15995036, CC-BY-4.0. Veri ve etiketler bu depoya konmaz; `download_ai4mars.py` ile indirilir.
- Model kütüphanesi: [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).
