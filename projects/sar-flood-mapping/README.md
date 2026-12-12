# Sentinel-1 SAR ile Sel Haritalama: Sen1Floods11 + U-Net

Sentinel-1 radar görüntülerinde (VV ve VH polarizasyonları) her pikseli **su** ya da **su değil** olarak sınıflandıran bir segmentasyon boru hattı. Radar bulut ve geceden etkilenmez. Bu yüzden sel sırasında, yani gökyüzünün genellikle bulutlu olduğu anda, optik uydulardan daha güvenilir bir kaynaktır.

Projede klasik yöntemler (Otsu, global eşik) ile bir U-Net, iki farklı test düzeninde karşılaştırılıyor. Bu düzenlerden biri, modelin hiç görmediği bir sel olayında test etmek.

> **Durum:** Tamamlandı. Klasik yöntemler ve U-Net, resmi bölmede ve 11 katlı olaylar arası testte değerlendirildi. U-Net Colab'da eğitildi; toplam 11 eğitim yapıldı.
>
> **Özet** (her sel olayı, eğitimde hiç görülmeden test edildi; 11 olay, havuzlanmış su IoU'su):
>
> | Yöntem | IoU | Precision | Recall | En kötü olay |
> |---|---:|---:|---:|---|
> | JRC kalıcı su (alt sınır) | 0.285 | 0.96 | 0.29 | Somalia 0.00 |
> | Global VH eşiği | 0.480 | 0.69 | 0.61 | Somalia 0.14 |
> | Otsu (veri setiyle gelen) | 0.495 | 0.62 | 0.71 | Somalia 0.15 |
> | **U-Net (ResNet34)** | **0.598** | 0.72 | 0.78 | Somalia 0.23 |
>
> - **Genel sonuç:** U-Net en iyi klasik yöntemden +0.10 IoU önde ve 11 olayın 9'unda kazanıyor.
> - **Kaybettiği olaylar:** Bolivya (−0.04) ve Hindistan (−0.06).
> - **Resmi test iyimser:** Resmi bölmede U-Net'in test skoru (0.682), olaylar arası testten (0.595) yüksek. Ancak klasik yöntemlerde de benzer bir fark var. Bu yüzden U-Net'e özgü iyimserlik ortalamada yalnızca 0.01–0.03 IoU ([6.5](#65-resmi-test-ne-kadar-iyimser)).

---

## İçindekiler

1. [Problem](#1-problem)
2. [Veri](#2-veri)
3. [Test düzenleri: neden iki tane](#3-test-düzenleri-neden-iki-tane)
4. [Yöntemler](#4-yöntemler)
5. [Metrikler](#5-metrikler)
6. [Sonuçlar](#6-sonuçlar)
7. [Klasör yapısı ve çalıştırma](#7-klasör-yapısı-ve-çalıştırma)
8. [Doğrulama](#8-doğrulama)
9. [Bilinen sınırlamalar](#9-bilinen-sınırlamalar)
10. [Kaynaklar](#10-kaynaklar)

---

## 1. Problem

- **Girdi:** 512×512 piksellik bir Sentinel-1 karesi (10 m çözünürlük), 2 bant: VV ve VH, desibel (dB) cinsinden.
- **Çıktı:** Aynı boyutta su / su değil haritası.

**SAR'da su neden ayırt edilebilir?** Durgun su yüzeyi radar sinyalini ayna gibi uzağa yansıtır. Uyduya geri dönen enerji çok düşük olur, bu yüzden su görüntüde koyu görünür. Klasik yöntemlerin dayandığı ilke bu: belli bir dB değerinin altındaki pikseller sudur.

**Eşiklemenin zorlukları:**
- **Suya benzeyen yüzeyler:** Rüzgârın dalgalandırdığı su parlak görünür ve kaçırılır. Kum, asfalt ve radar gölgesi koyu görünür ve yanlış alarm verir.
- **Su altındaki bitki örtüsü:** Ağaç gövdeleri ile su yüzeyi arasında sinyal tekrar tekrar yansır (çift yansıma) ve su parlak görünür.

## 2. Veri

**Sen1Floods11** (Bonafilia ve ark., CVPR Workshops 2020), v1.1, elle etiketlenmiş kısım:

| | Değer |
|---|---|
| Kare sayısı | 446 (6 kıtada 11 sel olayı) |
| Boyut | ~0.7 GB |
| Kaynak | Google Cloud Storage'da herkese açık `sen1floods11` kovası |
| Etiket değerleri | 1 su, 0 su değil, −1 veri yok |
| Ek katmanlar | JRC kalıcı su maskesi (Pekel ve ark. 2016); veri setiyle gelen Otsu etiketleri |

`src/download_data.py` veriyi düz HTTPS ile indirir; hesap ya da `gsutil` gerekmez.

**Ön işleme:**
- Radar değeri NaN olan pikseller etiketsiz sayılır, ölçümün dışında kalır; girdi yoksa tahmin de değerlendirilemez. Bu durum etiketli 161 bin pikseli etkiliyor.
- dB değerleri [−50, 5] aralığına kırpılır, sonra eğitim kümesinin bant ortalaması ve standart sapmasıyla normalize edilir. VV için ortalama −10.4 dB, std 4.0; VH için ortalama −17.2 dB, std 4.8. Kırpma aralığı geniş tutuldu, çünkü VH bandında durgun su −45 dB'ye kadar iniyor.

Olay bazında su oranları ve kalıcı su payı aşağıda (`make_splits.py` çıktısı):

| Olay | Kare | Su oranı (etiketli piksel) | Suyun kalıcı su (JRC) payı |
|---|---:|---:|---:|
| Bolivia | 15 | 0.160 | 0.07 |
| Ghana | 53 | 0.063 | 0.13 |
| India | 68 | 0.124 | 0.20 |
| Mekong | 30 | 0.241 | 0.29 |
| Nigeria | 18 | 0.236 | 0.08 |
| Pakistan | 28 | 0.075 | 0.19 |
| Paraguay | 67 | 0.081 | 0.35 |
| Somalia | 26 | 0.065 | 0.00 |
| Spain | 30 | 0.132 | 0.40 |
| Sri-Lanka | 42 | 0.118 | 0.69 |
| USA | 69 | 0.046 | 0.33 |

**Kalıcı su payı neden önemli?** Örneğin Sri Lanka'da suyun %69'u zaten JRC haritasında kayıtlı olan nehir ve göller. Bu yüzden "su IoU'su" tek başına modelin sel suyunu ne kadar yakaladığını göstermez. Metrikler bölümünde bunun için ayrı bir ölçü tanımlanıyor.

## 3. Test düzenleri: neden iki tane

**Resmi bölme (`--protocol official`).** Kareler şöyle dağıtılmış: train 252, valid 89, test 90, Bolivia 15.
- Train, valid ve test kümelerindeki kareler **aynı 10 sel olayından rastgele seçilmiş**. Aynı olaydan gelen kareler aynı gün, aynı uydu geçişi ve aynı yerin komşu parçaları. Bu yüzden test sonucu, görülmemiş bir sele genellemeyi değil, aynı sel içinde enterpolasyonu ölçer. AI4Mars projesindeki aynı gün sızıntısıyla aynı sorun.
- Bolivia hiçbir eğitim kümesinde yok; resmi bölmedeki tek gerçek "yeni olay" testi o.

**Bir olayı dışarıda bırak (`--protocol loeo:<Olay>`, `run_loeo.py`).** 11 olayın her biri sırayla test olayı yapılır:
- Model kalan 10 olayın resmi train kareleriyle eğitilir.
- Karar eşiği o 10 olayın valid karelerinde seçilir.
- Test, dışarıda bırakılan olayın **tüm** karelerinde yapılır.

Bu düzen, modeli yeni bir selde kullanma durumuna en yakın olanı. Klasik yöntemlerin eşikleri de her katta yeniden seçilir.

Sonuçlar iki şekilde özetlenir:
- **Havuzlanmış IoU:** 11 olayın test pikselleri tek bir toplamda birleştirilip hesaplanır.
- **Olay ortalaması IoU:** Her olayın IoU'su ayrı hesaplanıp ortalaması alınır.

## 4. Yöntemler

| Yöntem | Açıklama | Eğitim gerektiriyor mu |
|---|---|---|
| `jrc` | Yalnızca JRC kalıcı su maskesi. Sel hakkında hiçbir bilgi kullanmayan alt sınır. | Hayır |
| `otsu_vh` | Her karede VH bandına ayrı Otsu eşiği. | Hayır |
| `otsu_given` | Veri setiyle gelen Otsu etiketleri. Hangi parametrelerle üretildiklerini (bant, hesap alanı) doğrulamadım. | Hayır |
| `thr_vh`, `thr_vv` | Tek bir global dB eşiği. Protokolün train karelerinde, havuzlanmış IoU'yu en yükseltecek şekilde seçilir (0.25 dB adımla). | Yalnızca eşik |
| `unet` | U-Net, ResNet34 encoder (ImageNet ön-eğitimli), 2 kanal girdi. Ayrıntılar aşağıda. | Evet |

**U-Net eğitim ayarları:**
- **Girdi:** 256 px rastgele kırpmalar; her epoch'ta her kareden 4 kırpma alınır.
- **Augmentasyon:**
  - yatay ve dikey çevirme,
  - 90° döndürme (uydu görüntüsü tepeden çekildiği için yön anlam taşımaz),
  - her bant için ±1 dB kalibrasyon kayması.
- **Kayıp:** Sınıf ağırlığı olmayan çapraz entropi.
- **Optimizasyon:** AdamW (öğrenme oranı 3e-4), kosinüs azalma, 60 epoch.
- **Model seçimi:** Doğrulamada su IoU'su en yüksek olan epoch.
- **Karar eşiği:** Su/su değil dengesizliği (etiketli piksellerin ~%11'i su) sınıf ağırlığıyla değil, karar eşiğinin doğrulama kümesinde seçilmesiyle ele alınıyor (0.05 adımla). AI4Mars'ta sınıf ağırlıkları precision'ı bozmuştu; bu projede o yüzden ağırlık kullanılmıyor. 0.5 eşiğindeki sonuç da ayrıca raporlanıyor.
- **Test zamanı augmentasyonu:** 4 yönlü çevirme ortalaması.

## 5. Metrikler

Su pozitif sınıftır. Etiketsiz pikseller dışarıda bırakılır. Tüm kareler tek bir karışıklık sayımında birleştirilir.

| Metrik | Anlamı |
|---|---|
| **IoU** | Su sınıfı için kesişim / birleşim. Ana metrik. |
| precision / recall | Yanlış alarm (commission) ve kaçırma (omission) hatalarının tümleyenleri. |
| **sel recall** (`flood_recall`) | JRC'de kalıcı su **olmayan** su piksellerinde recall, yani yeni oluşan sel suyunun yakalanma oranı. |
| kalıcı su recall (`perm_recall`) | JRC kalıcı su piksellerinde recall. |
| kare medyanı IoU | Kare başına IoU'nun medyanı. Tüm pikseller birlikte sayıldığında büyük su alanlarının baskın çıkmasını dengeler. |

## 6. Sonuçlar

### 6.1 Klasik yöntemler: resmi bölme

| Yöntem | val IoU | test IoU | Bolivia IoU | test sel recall | Bolivia sel recall |
|---|---:|---:|---:|---:|---:|
| JRC kalıcı su | 0.270 | 0.351 | 0.065 | 0.000 | 0.000 |
| Otsu, kare başına (VH) | 0.220 | 0.231 | 0.404 | 0.709 | 0.856 |
| Otsu, veri setiyle gelen | **0.507** | **0.554** | **0.718** | 0.614 | 0.865 |
| Global eşik VH (−23.75 dB) | 0.491 | 0.530 | 0.522 | 0.506 | 0.560 |
| Global eşik VV (−16.75 dB) | 0.465 | 0.464 | 0.441 | 0.471 | 0.450 |

Ham tablo: [`reports/baselines/official_summary.csv`](reports/baselines/official_summary.csv).

### 6.2 Klasik yöntemler: bir olayı dışarıda bırak (11 kat)

| Yöntem | Havuzlanmış IoU | Olay ort. IoU | En kötü olay |
|---|---:|---:|---|
| JRC kalıcı su | 0.285 | 0.243 | Somalia (0.000) |
| Otsu, kare başına (VH) | 0.208 | 0.231 | Ghana (0.090) |
| Otsu, veri setiyle gelen | **0.495** | **0.515** | Somalia (0.151) |
| Global eşik VH | 0.480 | 0.455 | Somalia (0.139) |
| Global eşik VV | 0.434 | 0.406 | Somalia (0.151) |

Olay bazında IoU:

| Olay | JRC | Otsu (kare) | Otsu (verilen) | Eşik VH | Eşik VV |
|---|---:|---:|---:|---:|---:|
| Bolivia | 0.065 | 0.404 | 0.718 | 0.522 | 0.441 |
| Ghana | 0.123 | 0.090 | 0.408 | 0.369 | 0.347 |
| India | 0.194 | 0.243 | 0.531 | 0.432 | 0.469 |
| Mekong | 0.286 | 0.495 | 0.780 | 0.756 | 0.746 |
| Nigeria | 0.084 | 0.305 | 0.645 | 0.545 | 0.542 |
| Pakistan | 0.177 | 0.134 | 0.152 | 0.201 | 0.239 |
| Paraguay | 0.343 | 0.197 | 0.448 | 0.490 | 0.437 |
| Somalia | 0.000 | 0.103 | 0.151 | 0.139 | 0.151 |
| Spain | 0.393 | 0.277 | 0.670 | 0.611 | 0.634 |
| Sri-Lanka | 0.677 | 0.188 | 0.649 | 0.539 | 0.152 |
| USA | 0.329 | 0.107 | 0.509 | 0.404 | 0.311 |

Ham tablolar: [`reports/baselines/loeo_summary.csv`](reports/baselines/loeo_summary.csv), [`reports/baselines/loeo_per_event.csv`](reports/baselines/loeo_per_event.csv).

### 6.3 Gözlemler (klasik yöntemler)

**Global eşik olaylar arasında kararlı, ama başarı olaydan olaya çok değişiyor.** 11 katta seçilen VH eşiği −23.25 ile −24.0 dB arasında kalıyor. Buna karşın IoU, Mekong'da 0.76, Somali'de 0.14. Demek ki olaylar arasındaki fark eşik seçiminden değil, olayların kendisinden geliyor. Somali ve Pakistan'da su oranı düşük (%7), kalıcı su payı da az; bu olaylarda tüm yöntemler zorlanıyor. Bunun fiziksel sebebini (örneğin kurak arazinin radarda koyu görünmesi) görsel olarak incelemedim.

**Kare başına Otsu, suyu az olan karelerde çöküyor.** Resmi test kümesinde karelerin su oranına göre medyan IoU şöyle:

| Karedeki su oranı | Kare sayısı | Otsu (kare başına) | Global eşik VH | Otsu (verilen) |
|---|---:|---:|---:|---:|
| ≤ %2 | 36 | 0.017 | 0.066 | 0.051 |
| %2–10 | 23 | 0.129 | 0.252 | 0.214 |
| %10–30 | 10 | 0.645 | 0.459 | 0.552 |
| > %30 | 13 | 0.730 | 0.712 | 0.789 |

Otsu, histogramda iki tepe (su ve kara) olduğunu varsayar. Suyu az bir karede bu tepe yoktur; eşik iki farklı kara yüzeyini ayıracak yere kayar ve büyük yanlış alarm üretir. Suyu bol karelerde ise kare başına Otsu global eşikten bile iyi. Veri setiyle gelen Otsu etiketlerinin çok daha iyi olması, eşiğin daha geniş bir alanda hesaplanmış olabileceğini düşündürüyor. Ancak bunu doğrulamadım.

**VH, VV'den daha iyi.** Havuzlanmış IoU'da VH 0.480, VV 0.434. Tek istisna Sri Lanka: VV orada 0.15'te kalıyor. Bunun sebebini bilmiyorum.

**JRC alt sınırı, sel suyunun payını gösteriyor.** Yalnızca kalıcı su maskesiyle Sri Lanka'da IoU 0.68 elde ediliyor; bu, oradaki "su"nun çoğunun zaten bilinen su olduğunu gösteriyor. Bolivya'da ise aynı maske 0.07 veriyor. Bu yüzden sonuçları yorumlarken sel recall metriği şart.

**Resmi test ile olaylar arası test arasında klasik yöntemlerde de fark var.** Global eşik VH: resmi test 0.530, çapraz test 0.480. Klasik yöntemler tek bir eşik dışında bir şey öğrenmediği için bu fark ezberden gelemez. Sebebi şu: resmi test her olaydan yalnızca birkaç kare içeriyor, çapraz test ise olayın tüm karelerini. Bu, U-Net'in farkını yorumlarken önemli ([6.5](#65-resmi-test-ne-kadar-iyimser)).

### 6.4 U-Net

Colab GPU'sunda bir epoch ~8–10 s sürdü, bir eğitim (60 epoch + değerlendirme) ~10–12 dakika. Klasik yöntem sayıları Colab'da yeniden hesaplandı. 55 olay–yöntem değerinin hepsi, burada CPU'da bağımsız hesaplanan değerlerle aynı çıktı.

**Resmi bölme:**

| Yöntem | val IoU | test IoU | Bolivia IoU | test sel recall | Bolivia sel recall |
|---|---:|---:|---:|---:|---:|
| Otsu, veri setiyle gelen | 0.507 | 0.554 | **0.718** | 0.614 | **0.865** |
| Global eşik VH | 0.491 | 0.530 | 0.522 | 0.506 | 0.560 |
| U-Net, eşik 0.5 | 0.681 | 0.680 | 0.680 | 0.662 | 0.774 |
| U-Net, eşik val'de (0.45) | **0.682** | **0.682** | 0.681 | **0.687** | 0.796 |

**Bir olayı dışarıda bırak:**

![Olay bazında IoU](reports/loeo_per_event.png)

| Olay | U-Net | En iyi klasik | Fark | U-Net sel recall | Otsu (verilen) sel recall |
|---|---:|---:|---:|---:|---:|
| Mekong | 0.845 | 0.780 (Otsu verilen) | +0.065 | 0.943 | 0.713 |
| Nigeria | 0.815 | 0.645 (Otsu verilen) | +0.170 | 0.872 | 0.633 |
| Spain | 0.732 | 0.670 (Otsu verilen) | +0.062 | 0.794 | 0.531 |
| Bolivia | 0.681 | **0.718** (Otsu verilen) | −0.036 | 0.796 | 0.865 |
| Sri-Lanka | 0.678 | 0.649 (Otsu verilen) | +0.029 | 0.343 | 0.261 |
| Ghana | 0.573 | 0.408 (Otsu verilen) | +0.165 | 0.640 | 0.375 |
| Paraguay | 0.547 | 0.490 (eşik VH) | +0.057 | 0.508 | 0.814 |
| USA | 0.543 | 0.508 (Otsu verilen) | +0.034 | 0.481 | 0.567 |
| India | 0.467 | **0.531** (Otsu verilen) | −0.064 | 0.726 | 0.507 |
| Pakistan | 0.370 | 0.239 (eşik VV) | +0.131 | 0.488 | 0.630 |
| Somalia | 0.226 | 0.151 (eşik VV) | +0.075 | 0.535 | 0.558 |

Ham tablolar: [`reports/loeo/per_event.csv`](reports/loeo/per_event.csv), [`reports/loeo/summary.csv`](reports/loeo/summary.csv), [`reports/official/metrics.json`](reports/official/metrics.json).

**Gözlemler:**

- **U-Net en çok, klasik yöntemlerin bozulduğu yerde kazanıyor.** Ghana'da +0.17, Nigeria'da +0.17, Pakistan'da +0.13. Bu olaylarda tek bir dB eşiği ya suyu kaçırıyor ya da kara yüzeylerini su sanıyor. U-Net'in kullandığı uzamsal bağlam (doku, şekil, komşuluk) bu ayrımı kısmen yapabiliyor. Somali'de de U-Net en iyisi, ama IoU 0.23 ile hâlâ kullanılamayacak kadar düşük. Somali ve Pakistan'da tüm yöntemlerin başarısız olmasının fiziksel sebebini incelemedim.
- **Hindistan'daki kaybın kaynağı yanlış alarm.** U-Net'in precision'ı 0.54: 1.23 milyon yanlış pozitif piksele karşılık 1.44 milyon doğru pozitif. Recall ise yüksek (0.78). Model, bu olayda radarda koyu görünen ama su olmayan yüzeyleri su sanıyor. Hangi yüzey türleri olduğunu görsel olarak incelemedim.
- **Bolivya'da veri setiyle gelen Otsu daha iyi.** 0.718'e karşı 0.681. Bolivya'da suyun %93'ü kalıcı değil, yani sel suyu. Kare başına su oranı da olaylar arasında yüksek: medyan %6.3, Mekong'dan (%7.6) sonra ikinci. Bu koşullar eşikleme için en elverişli durum; 6.3'teki su oranı tablosuyla tutarlı.
- **Sel recall'u her yerde yüksek değil.** Paraguay'da U-Net sel suyunun yalnızca %51'ini yakalıyor, veri setiyle gelen Otsu %81'ini. Paraguay'da U-Net'in IoU'su yine de daha yüksek, çünkü Otsu'nun yanlış alarmı çok fazla (precision 0.48). Sri Lanka'da IoU 0.68 olmasına rağmen sel recall'u 0.34. Oradaki IoU'yu büyük ölçüde kalıcı su taşıyor; asıl sel suyunu tüm yöntemler kaçırıyor.
- **Eşiği val'de seçmek bir şey kazandırmadı.** 11 katta seçilen olasılık eşikleri 0.40–0.55 arasında. Havuzlanmış IoU eşik 0.5'te 0.603, seçilen eşikle 0.598. Model zaten iyi kalibre; AI4Mars'tan farklı olarak sınıf ağırlığı kullanılmadığı için ek bir kaydırma gerekmiyor.
- **Doğrulama eğrisi gürültülü.** Resmi eğitimde doğrulama IoU'su 20. epoch'tan sonra bile epoch'tan epoch'a 0.54–0.67 arasında oynuyor (89 kare). En iyi epoch, yani seçilen model, katlara göre 21 ile 41 arasında değişiyor. Bu kadar gürültülü bir eğride en yüksek noktayı seçmek doğrulama skorunu iyimser yapar. Ancak resmi bölmede val (0.682) ve test (0.682) birbirini tutuyor.

![Eğitim eğrisi](reports/training_curves.png)

### 6.5 Resmi test ne kadar iyimser

Resmi bölmede U-Net'in test skoru 0.682, aynı 10 olayın olaylar arası test skoru (Bolivia hariç, havuzlanmış) 0.595. Fark 0.087. Bu fark tek başına "U-Net ezberliyor" demek değil, çünkü klasik yöntemlerde de fark var:

| Yöntem | Resmi test | Olaylar arası (aynı 10 olay) | Fark |
|---|---:|---:|---:|
| U-Net | 0.682 | 0.595 | 0.087 |
| Otsu, veri setiyle gelen | 0.554 | 0.487 | 0.068 |
| Global eşik VH | 0.530 | 0.478 | 0.052 |

**Farkın kaynağı.** Klasik yöntemler olaylardan bir şey öğrenmiyor. Onlardaki fark, iki testin farklı karelerden oluşmasından geliyor: resmi test her olaydan birkaç rastgele kare içeriyor, olaylar arası test ise olayın tüm karelerini.

**U-Net'e özgü kısım.** Olay bazında farklar karşılaştırıldığında, U-Net'in farkı klasik yöntemlerinkinden ortalama yalnızca 0.01–0.03 büyük. Sızıntının etkisi ortalamada küçük. İki olayda belirgin:

| Olay | U-Net'in farkı, klasik yöntemlerinkinden ne kadar büyük |
|---|---:|
| Somalia | +0.17 ile +0.27 arası |
| Paraguay | +0.14 ile +0.18 arası |

Somali'de U-Net, resmi testte 0.61 alırken o olayı hiç görmediğinde 0.23 alıyor. Bu, aynı olaydan kareler eğitimdeyken modelin o selin yerel görünümünü öğrendiğini gösteriyor. Ancak bunu kare kare ayıramadım: olaylar arası testin kare bazında sonuçları depoda değil, yalnızca olay toplamları var.

**Sonuç.** Rastgele bölmenin iyimser olduğu beklentisi ortalamada küçük ama ölçülebilir çıktı. Gerçek risk, tek tek olaylarda ortaya çıkıyor. Bu yüzden yeni bir sel için beklenen başarının ölçüsü, olaylar arası testin 0.60'ı ve olaydan olaya 0.23–0.85 aralığı. Resmi testin 0.68'i bu ölçü değil.

## 7. Klasör yapısı ve çalıştırma

```
sar-flood-mapping/
├── src/
│   ├── common.py          # okuma, normalizasyon, ikili metrikler, bölme protokolleri
│   ├── download_data.py   # GCS'den HTTPS ile indirme (~0.7 GB)
│   ├── make_splits.py     # kare listesi + normalizasyon istatistikleri + olay bazında su oranları
│   ├── dataset.py         # PyTorch Dataset + augmentasyon
│   ├── train.py           # U-Net eğitimi (--protocol official | loeo:<Olay>)
│   ├── evaluate.py        # tüm yöntemler, aynı metrikler; eşik seçimi; hata haritaları
│   ├── run_loeo.py        # 11 katlı çapraz test (kesintiye dayanıklı)
│   ├── report.py          # eğitim eğrisi, olay bazında grafik, karşılaştırma tablosu
│   └── pack_results.py    # Colab sonuçlarını kısa metin olarak dışa aktarma
├── notebooks/train_colab.ipynb
├── tests/smoke_test.sh
├── reports/               # sonuç tabloları ve görseller
└── requirements.txt
```

**Colab'da (önerilen):** [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) dosyasını açın, T4 GPU seçin ve hücreleri sırayla çalıştırın.

**Elle:**

```bash
pip install -r requirements.txt
cd src
python download_data.py --out ../data/sen1floods11
python make_splits.py --data ../data/sen1floods11 --out ../data/splits
python train.py --data ../data/sen1floods11 --splits ../data/splits --protocol official --out ../runs/official
python evaluate.py --data ../data/sen1floods11 --splits ../data/splits --protocol official \
    --ckpt ../runs/official/best.pt --out ../reports/official
python run_loeo.py --data ../data/sen1floods11 --splits ../data/splits --runs ../runs/loeo \
    --reports ../reports/loeo --official-run ../runs/official
python report.py --log ../runs/official/log.csv --official ../reports/official/metrics.json \
    --loeo ../reports/loeo --out ../reports
```

Klasik yöntemler GPU olmadan çalışır. Ölçülen süreler:
- 11 katlı çapraz test bu ortamda CPU'da ~15 dakika sürdü.
- Resmi bölmede değerlendirme ~1 dakika sürdü.

Colab GPU'sunda bir U-Net eğitimi ~10–12 dakika sürdü. Toplam 11 eğitim yapıldı: 1 resmi, 10 çapraz test katı; Bolivya katı resmi modeli kullanıyor. Eğitimlerin toplamı ~2 saat.

## 8. Doğrulama

**`tests/smoke_test.sh`.** Küçük bir CPU testi; kodun uçtan uca çalıştığını gösterir. U-Net ağırlıksız ve birkaç kareyle eğitildiği için ürettiği sayılar anlamsızdır. Şunları kapsar:
- eğitim ve `--resume` ile kaldığı yerden devam etme,
- U-Net dahil değerlendirme,
- 2 olayla çapraz test,
- rapor üretimi.

**Diğer kontroller:**
- **İndirme:** HTTPS ile indirilen dosyalar, `gsutil` ile indirilenlerle bayt bayt aynı.
- **Global eşik seçimi:** Histogram tabanlı hızlı hesap, piksel piksel doğrudan hesapla karşılaştırıldı. Resmi train kümesinde seçilen −23.75 dB eşiği, doğrudan hesapta da komşu eşiklerden (−24.0 ve −23.5 dB) daha yüksek IoU veriyor: 0.4652, komşular 0.4641 ve 0.4651.
- **Resmi bölme:** Test kümesinin eğitimdeki olaylardan oluştuğu, kare listelerinden doğrulandı. Bolivia tamamen ayrık.

## 9. Bilinen sınırlamalar

- **Küçük veri:** Elle etiketlenmiş 446 kare ve 11 olay var. Olay bazında sonuçlar tek bir selin özelliklerine bağlı; olay ortalamasının belirsizliği yüksek.
- **Tek eğitim, tek seed:** Her kat bir kez eğitildi. Doğrulama eğrisi gürültülü olduğu için (6.4), farklı bir seed olay bazında birkaç puanlık fark yaratabilir. Bu varyans ölçülmedi.
- **U-Net hata görselleri yok:** U-Net'in hata haritaları Colab'da üretildi ama depoya alınmadı. Hindistan'daki yanlış alarmlar ve Somali'deki başarısızlık görsel olarak incelenmedi.
- **Zayıf etiketler kullanılmadı:** Veri setinde Otsu ve Sentinel-2'den türetilmiş ~4 000 zayıf etiketli kare daha var. Bunlar kullanılmadı.
- **Yalnızca radar:** Sentinel-2 optik bantları ve DEM (eğim, HAND) kullanılmadı. Bu katmanlar radar gölgesi ve kum gibi yanlış alarmları azaltabilir.
- **Otsu etiketlerinin yöntemi bilinmiyor:** Veri setiyle gelen Otsu etiketlerinin üretim ayrıntılarını doğrulamadım. Bu yöntem en güçlü klasik sonuç olduğu için, eşiğin hesaplandığı alan önemli.
- **Etiketler tek anlık görüntü:** Sel suyu ile kalıcı su ayrımı JRC'ye dayanıyor. JRC'nin kendi hataları sel recall metriğine taşınır.

## 10. Kaynaklar

- D. Bonafilia, B. Tellman, T. Anderson, E. Issenberg, "Sen1Floods11: A georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1," *CVPR Workshops*, 2020. Veri: `gs://sen1floods11` (v1.1). Lisans koşulları için veri setinin GitHub deposuna bakın.
- J.-F. Pekel, A. Cottam, N. Gorelick, A. S. Belward, "High-resolution mapping of global surface water and its long-term changes," *Nature* 540, 2016 (JRC Global Surface Water).
- N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. SMC*, 1979.
- Model kütüphanesi: [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).
