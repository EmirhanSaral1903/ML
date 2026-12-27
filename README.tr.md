# ML

[![tests](https://github.com/EmirhanSaral1903/ML/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/EmirhanSaral1903/ML/actions/workflows/tests.yml)

[English](README.md) | **Türkçe**

Uzaktan algılama ve gezegen haritacılığı odaklı makine öğrenmesi projelerim. Gebze Teknik Üniversitesi Harita Mühendisliği öğrencisiyim (Emirhan Saral).

Her projede aynı kurallar geçerli: geçilmesi gereken klasik bir yöntem, bölgeye, güne ya da olaya göre ayrılmış test verisi, yalnızca doğrulama verisinde seçilen eşikler ve modelin nerede başarısız olduğunu gösteren bir hata analizi.

## Öne çıkan projeler

![Dört projeden birer girdi ve modelin çıktısı](docs/overview.png)

*Üst satır girdi, alt satır model çıktısı. Mavi: doğru, turuncu: yanlış alarm, siyah: kaçırılan. Zemin panelinde renkler tahmin edilen sınıfı gösterir.*

| Proje | Konu | Sonuç |
|---|---|---|
| [Mars Krater Tespiti](projects/mars-crater-detection/README.tr.md) | THEMIS IR mozaiği + Robbins krater kataloğu ile YOLO; izdüşüm farkındalıklı etiket üretimi, uzamsal doğrulama, boyut–frekans dağılımı, ONNX/INT8 | Eğitim bölgesinde F1 0.68–0.80 (Hough 0.46–0.70), hiç görülmemiş iki bölgede 0.59 ve 0.65 (Hough 0.40 ve 0.51). Yeni bölgede ~25 etiketli krater, eşikten gelen kaybın çoğunu geri veriyor. Aynı sayıda karo iki bölgeden gelince görülmemiş bölgede F1 0.57'den 0.71'e çıkıyor (üç eğitim tohumunun ortalaması) |
| [Mars Rover Zemin Segmentasyonu](projects/mars-terrain-segmentation/README.tr.md) | AI4Mars (Curiosity Navcam) ile toprak / ana kaya / kum / büyük kaya segmentasyonu; sol'e göre gruplu doğrulama, Random Forest'a karşı U-Net | Uzman etiketli testte mIoU 0.674 (Random Forest 0.372); toprak / ana kaya / kum IoU 0.81–0.92, büyük kaya 0.11 |
| [SAR ile Sel Haritalama](projects/sar-flood-mapping/README.tr.md) | Sentinel-1 radar ile su segmentasyonu, Sen1Floods11; 11 sel olayıyla olaylar arası çapraz test, kalıcı su / sel suyu ayrımı | U-Net IoU 0.60, komşuluk öznitelikli ağaç modeli 0.56, en iyi eşikleme 0.50 |
| [Mars Eğim Tehlikesi](projects/mars-slope-hazard/README.tr.md) | HiRISE'ın gördüğü dik eğimleri 20 m'lik CTX arazi modelinden tahmin etme; 48 saha, iki kameranın eş-kaydı, rota deneyi | Ağaç modeli 48 sahanın 47'sinde eğim eşiğinden iyi (ortalama AP 0.78'e karşı 0.72); küçük U-Net ağacı geçemiyor. İki kameranın modellerini hizalamak için medyan 250 m kaydırma gerekti |
| [Hiperspektral Hedef ve Anomali Tespiti](projects/hyperspectral-detection/README.md) | AVIRIS / EnMAP / CRISM okuyucuları; uç bileşen çıkarma (VCA, N-FINDR), spektral ayrıştırma, SMF / ACE / CEM hedef tespiti ve RX anomali tespiti. Eğitilmiş model değil, klasik istatistiksel yöntemler | Sonuçlar sentetik Cuprite sahnesinde; tablolar proje README'sinde |

## Depo yapısı

```
ML/
├── projects/       # Portföy projeleri; her birinin kendi README'si, kodu ve requirements.txt dosyası var
├── docs/           # Genel görsel, test edilen sürümler, sıradaki proje planı
├── fundamentals/   # Algoritmaların NumPy ile sıfırdan uygulamaları (planlandı, henüz boş)
├── courses/        # Kurs ve kitap alıştırmaları (planlandı, henüz boş)
└── notes/          # Kavram notları ve türetimler (planlandı, henüz boş)
```

## Kurallar

- **Veri, model ağırlıkları ve çıktılar depoya girmez** (`.gitignore`). Her proje README'si verinin nereden ve nasıl indirileceğini anlatır. Sonuç tabloları ve şekiller `reports/` altındadır.
- **Her push'ta bütün projeler sentetik veriyle çalıştırılır** ([iş akışı](.github/workflows/tests.yml)). Bu, kodun çalıştığını denetler; raporlanan skorları yeniden üretmez.
- Her proje kendi `requirements.txt` dosyasını içerir ve random seed'leri sabitler. Testlerin geçtiği kesin sürümler: [`docs/tested-versions.txt`](docs/tested-versions.txt).
- Notebook'lar keşif için kullanılır. Kalıcı kod `src/` altında `.py` dosyalarına taşınır. Notebook çıktıları commit'ten önce temizlenir (`pip install nbstripout && nbstripout --install`).
- API anahtarları `.env` dosyasında tutulur; bu dosya asla commit edilmez.
- Takım projelerinden (KIRAY, Rover) kod ve veri, açık izin olmadan bu depoya konmaz.

Kod yapay zekâ yardımıyla (Claude Code) geliştirildi.

## Lisans

Kod [MIT](LICENSE) lisansıyla dağıtılır. Üçüncü taraf veri, görsel ve kütüphaneler kendi lisanslarına tabidir.
