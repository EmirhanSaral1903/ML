# ML

Makine öğrenmesi çalışmalarım: temel algoritmaların sıfırdan uygulamaları, kurs alıştırmaları ve uzaktan algılama / gezegen haritacılığı odaklı projeler.

## Öne çıkan projeler

| Proje | Konu | Durum |
|---|---|---|
| [Mars Krater Tespiti](projects/mars-crater-detection/) | THEMIS IR mozaiği + Robbins krater kataloğu ile YOLO tabanlı krater tespiti; izdüşüm farkındalıklı etiket üretimi, uzamsal doğrulama, boyut–frekans dağılımı analizi | Kod tamamlandı ve sentetik veriyle test edildi; gerçek veriyle deney bekliyor |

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
