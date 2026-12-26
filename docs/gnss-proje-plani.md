# GNSS zaman serilerinde sıçrama tespiti: veri kaynakları ve proje planı

**Durum:** plan aşamasında, kod henüz yok. Hazırlandığı tarih: 26 Aralık 2026. "Ölçüldü" denen sayılar o gün indirilen veriden hesaplandı.

## Soru

> Aynı yanlış alarm oranında, makine öğrenmesi klasik istatistiksel testten daha küçük sıçramaları bulabiliyor mu? Bulduğu fark istasyon hızını (mm/yıl) iyileştiriyor mu?

İkinci cümle projeyi jeodezi projesi yapıyor. Kaçırılan bir sıçrama hız tahminini bozar; asıl önemli olan F1 değil budur.

**Konu yeni değil.** Benzer çalışmalar var:
- Crocetti vd. 2021: Japonya'da on algoritma denendi, en iyisi Random Forest, F1 0.77 ([makale](https://mdpi.com/2072-4292/13/19/3906)).
- Ata 2026: klasik test ile Random Forest'ın tespit sınırları doğu ve kuzeyde yaklaşık 7 mm ve birbirine yakın. Düşeyde 10 mm'ye kadar ikisi de sınıra ulaşamıyor ([veri ve kod](https://zenodo.org/records/22807064)).
- Gazeaux vd. 2013 (DOGEx): elle tespit, otomatik yöntemlerin çoğundan daha iyi hız veriyor ([kayıt](https://nora.nerc.ac.uk/id/eprint/505004/)).

Bu yüzden ML'in belirgin kazanması beklenmiyor. Projeyi ayırt eden kısımlar: Türkiye istasyonları, 6 Şubat 2023'ün ayrı test olması, etiket kalitesinin ölçülmesi ve hıza etkisi.

## Veri kaynakları

| Kaynak | İçerik | Karar |
|---|---|---|
| [NGL](https://geodesy.unr.edu/) (Nevada) | 23.896 istasyonun günlük serisi, olası sıçrama listesi | **Ana gerçek veri** |
| [Rahmani 2026](https://zenodo.org/records/20768392), Zenodo, CC BY 4.0 | Sıçramaları bilinen sentetik seriler ve elle işaretlenmiş gerçek JPL serileri | **Etiketli veri**, eğitim klasörü hariç |
| [JPL](https://sideshow.jpl.nasa.gov/post/series.html) | 2.431 istasyonda 10.084 kırılma, büyüklük ve hatasıyla | Karşılaştırma yöntemi; etiket olarak kullanılmayacak |
| [USGS](https://earthquake.usgs.gov/fdsnws/event/1/) | Deprem kataloğu | Sıçramanın nedenini bulmak için |
| [STEPS-V](https://zenodo.org/records/22217719) | 700 bin sentetik düşey seri | 33 GB, gereksiz büyük |
| TUSAGA-Aktif | Ham RINEX | Koordinat için ham veriyi işlemek gerekir; güncel erişim koşulları doğrulanmadı |
| EUREF, EarthScope | Avrupa ve ABD ağları | İncelenmedi; NGL yeterli |

Türkiye'yi içine alan dikdörtgende (36–42° K, 26–45° D; komşu ülkeler de dahil) 324 NGL istasyonu var. 147'sinde 5 yıldan uzun veri var, 93'ü Şubat 2023'ü öncesi ve sonrasıyla kapsıyor.

**Erişim denemesi:** EKZ1'de 6 Şubat 2023 öncesi ve sonrası 10 günün medyan farkı doğuda −4,65 m, kuzeyde +0,49 m; yatayda 4,67 m. [Yayımlanmış değer](https://epjplus.epj.org/articles/epjplus/abs/2023/12/13360_2023_Article_4759/13360_2023_Article_4759.html) de 4,67 m.

## Etiket tuzakları

Projenin en zor kısmı model değil, etiket.

**1. NGL listesi "olası" sıçrama listesi.** 237 istasyonda, listedeki tarihlerin kaçında yatay sıçrama göründüğü ölçüldü (öncesi/sonrası 15 gün; boş tarihlerin %99'undan büyük olanlar):

| Olay türü | Dikdörtgendeki istasyonlar | Dünyadan rastgele 120 istasyon |
|---|---:|---:|
| Deprem (yalnızca büyüklük ve uzaklığa göre) | %33 (302 tarih) | %21 (308) |
| Anten veya koruyucu kubbe değişimi | 3 tarih, yetersiz | %51 (126) |
| Diğer ekipman ve yazılım | %0 (13) | %5 (102) |

Liste doğrudan etiket yapılırsa model çoğunlukla olmayan sıçramaları öğrenir.

**2. JPL kırılmaları da otomatik.** Kendi belgelerine göre F > 150 testiyle bulunuyorlar. Bunlarla eğitilen model sıçramayı değil, JPL'in testini öğrenir.

**3. Rahmani arşivinde eğitim etiketleri serilerle eşleşmiyor.** 300 serilik örneklemde `dogex_ts_train` etiketlerinin yarısı serinin zaman aralığının dışında, kalanların büyüklüğü veriyle ilişkisiz (korelasyon yaklaşık 0). `dogex_ts_test` ve `dogex_ts_test_org` için aynı denetimde sorun çıkmadı: her birinde 1.000 seri var, korelasyon 0.97–1.00. Neden bir sürüm karışıklığı olabilir; bilinmiyor. Arşiv, verinin DOGEx deneyiyle ilişkisini de açıklamıyor; ikisi de yazara sorulmalı.

**4. Elle etiket de öznel.** Aynı arşivdeki 100 JPL serisinin elle işaretli sıçramalarının %83'ü veride görünüyor (boş tarihlerde bu oran %5). Ama JPL'in otomatik kırılmalarıyla ancak yarı yarıya örtüşüyor.

## Tasarım

**Yöntemler**
1. Klasik: her gün için hareketli pencerede öncesi/sonrası farkı, robust gürültüyle ölçeklenmiş.
2. Klasik, tam: hız + yıllık + yarıyıllık terim + basamak modeli, en küçük kareler ve F testi. Gürültü günler arası ilişkili olduğu için beyaz gürültü varsayımı çok yanlış alarm üretir; bunu göstermek projenin bir sonucu olsun.
3. ML: aynı pencere öznitelikleriyle gradyan artırmalı ağaç.
4. Referans: [HectorP](https://pypi.org/project/hectorp/) (`findoffset`), birkaç istasyonda.

Sinir ağı ilk sürümde yok. Ağaç modeli klasik testi geçemezse ağ eklemek için gerekçe de zayıflar.

**Veri bölmesi**

| Küme | Ne için |
|---|---|
| `dogex_ts_test` (1.000 seri) | Eğitim ve eşik seçimi, istasyona göre ayrılmış |
| `dogex_ts_test_org` (1.000 seri) | Sentetik test; daha küçük sıçramalar ve daha çok boşluk içeriyor |
| Elle etiketli 100 JPL serisi | Gerçek veri testi |
| Türkiye istasyonları, Şubat 2023 hariç | Elle etiketlenecek 30–40 seri, son test |
| 6 Şubat 2023 | Ayrı raporlanır |

6 Şubat 2023'te 55 istasyonda sıçrama görünüyor, ama bu **tek bir gün**, 55 bağımsız örnek değil. Skoru şişirmemesi için ana sonuca katılmayacak.

**Ölçütler**
- İstasyon-yıl başına sabit yanlış alarmda (ör. 0,1) recall, sıçrama büyüklüğüne göre.
- Tarih toleransı: ±5 gün. Sonuçlar görülmeden önce sabitlenir.
- Sentetikte hız hatası (mm/yıl): düzeltmesiz, her yöntemle ve gerçek sıçramalarla.
- Güven aralığı: istasyonları yeniden örnekleyerek.

## Aşamalar

| # | İş | Bitti sayılma ölçütü | İlgili konu |
|---|---|---|---|
| 1 | `tenv3` okuyucu ve seri grafiği | EKZ1'de yatay 4,67 m | Koordinat sistemi, epok |
| 2 | Hız + mevsim + basamak için en küçük kareler | Sentetikte bilinen hız geri bulunuyor | Dengeleme hesabı |
| 3 | Hareketli pencere testi ve değerlendirme kodu | Sıçramasız seride yanlış alarm oranı ayarlanan değerde | Hipotez testi |
| 4 | Öznitelikler ve ağaç modeli | İstasyon sızıntısı olmadığını gösteren test | ML |
| 5 | 30–40 Türkiye serisini elle etiketleme | İki hafta arayla ikinci kez etiketlenir, tutarlılık raporlanır | Veri kalitesi |
| 6 | Hız hatası karşılaştırması ve README | Sonuç tablosu ve sınırlamalar | Jeodezi |

**En küçük anlamlı sürüm:** aşama 1–3. ML olmadan da bütün bir jeodezi projesi olur. Zaman daralırsa kapsam burada kesilir.

## Riskler

- **Deprem sonrası hareket:** Büyük depremden sonra istasyon aylarca kaymaya devam eder; basamak modeli bunu birden çok sıçrama sanabilir. İlk sürümde 2023 sonrası ayrı tutulur.
- **Sentetikten gerçeğe geçiş:** Sentetikte eğitilen model gerçekte kötüleşebilir. Bu da raporlanacak bir sonuç.
- **Veri koşulları:** NGL [atıf istiyor](https://doi.org/10.1029/2018EO104623) (Blewitt vd. 2018) ve veriyi garantisiz sunuyor; yeniden dağıtım için açık bir izin bulunamadı. Seriler depoya konmaz, indirme betiği konur.

## İlk adım

EKZ1 dosyasını indirmek, doğu bileşenini çizmek ve 6 Şubat 2023'teki sıçramayı ölçmek (beklenen: yatay 4,67 m). Sütunların anlamı [NGL belgesinde](https://geodesy.unr.edu/gps_timeseries/readmes/README_tenv3.txt).
