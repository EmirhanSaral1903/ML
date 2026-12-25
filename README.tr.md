# ML

[English](README.md) | **Türkçe**

Makine öğrenmesi çalışmalarım: temel algoritmaların sıfırdan uygulamaları, kurs alıştırmaları ve uzaktan algılama / gezegen haritacılığı odaklı projeler.

## Öne çıkan projeler

| Proje | Konu | Durum |
|---|---|---|
| [Mars Krater Tespiti](projects/mars-crater-detection/) | THEMIS IR mozaiği + Robbins krater kataloğu ile YOLO tabanlı krater tespiti; izdüşüm farkındalıklı etiket üretimi, uzamsal doğrulama, boyut–frekans dağılımı analizi | MC-22 Mare Tyrrhenum'da eğitildi; YOLO11n F1 0.68–0.80 (Hough 0.46–0.70); MC-12 Arabia'da bölgeler arası test F1 0.59 |
| [Mars Rover Zemin Segmentasyonu](projects/mars-terrain-segmentation/) | AI4Mars (Curiosity Navcam) ile toprak / ana kaya / kum / büyük kaya semantik segmentasyonu; sol'e göre gruplu doğrulama, Random Forest baseline'a karşı U-Net, uzman etiketli testte mIoU | Uzman etiketli testte U-Net mIoU 0.674 (Random Forest 0.372); toprak / ana kaya / kum IoU 0.81–0.92, büyük kaya 0.11 |
| [SAR ile Sel Haritalama](projects/sar-flood-mapping/) | Sentinel-1 radar (VV/VH) ile su segmentasyonu, Sen1Floods11; klasik eşikleme ve Otsu'ya karşı U-Net, 11 sel olayıyla olaylar arası çapraz test, kalıcı su / sel suyu ayrımı | Tamamlandı: olaylar arası testte U-Net IoU 0.60, en iyi klasik yöntem 0.50; 11 olayın 9'unda U-Net önde |

## Depo yapısı

```
ML/
├── projects/       # Portföy projeleri; her birinin kendi README'si, kodu ve requirements.txt dosyası var
├── fundamentals/   # Algoritmaların NumPy ile sıfırdan uygulamaları
├── courses/        # Kurs ve kitap alıştırmaları (kaynağı belirtilerek)
└── notes/          # Kavram notları ve türetimler (Markdown)
```

## Kurallar

- **Veri, model ağırlıkları ve çıktılar depoya girmez** (`.gitignore`). Her proje README'si verinin nereden ve nasıl indirileceğini anlatır.
- Her proje kendi `requirements.txt` dosyasını içerir ve random seed'leri sabitler.
- Notebook'lar keşif için kullanılır. Kalıcı kod `src/` altında `.py` dosyalarına taşınır. Notebook çıktıları commit'ten önce temizlenir (`pip install nbstripout && nbstripout --install`).
- API anahtarları `.env` dosyasında tutulur; bu dosya asla commit edilmez.
- Takım projelerinden (KIRAY, Rover) kod ve veri, açık izin olmadan bu depoya konmaz.

## Lisans

Kod [MIT](LICENSE) lisansıyla dağıtılır. Üçüncü taraf veri, görsel ve kütüphaneler kendi lisanslarına tabidir.
