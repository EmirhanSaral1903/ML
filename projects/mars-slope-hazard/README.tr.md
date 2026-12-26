# CTX arazi modellerinden Mars eğim tehlikesi

[English](README.md) | **Türkçe**

Bir rover'ı durduran ya da iniş aracını deviren eğimler çoğu zaman geniş kapsamlı arazi modellerinin hücresinden kısadır. HiRISE bu eğimleri yaklaşık 1 m çözünürlükte görür, ama Mars'ın yalnızca yüzde birkaçını kapsar. CTX görüntüleri gezegenin neredeyse tamamını kapsar; onlardan üretilen arazi modellerinin hücresi ise 20 m'dir.

**Soru:** HiRISE'ın gördüğü eğim tehlikesi yalnızca CTX'ten ne kadar iyi tahmin edilebilir? Makine öğrenmesi, CTX eğimine konan basit bir eşiğe göre bir şey kazandırıyor mu?

20 m'lik bir hücre, alanının en az %10'u HiRISE arazi modelinde (yaklaşık 5 m ızgarada) 15°'den dikse tehlikeli sayılır. Etiket, girdiden farklı bir kameradan geliyor; bu yüzden girdiden doğrudan hesaplanamaz.

## Sonuçlar

Birbirinden en az 5° (yaklaşık 300 km) uzak 48 saha. Her saha, onu hiç görmemiş bir modelle bir kez test edilir. Toplam 9,86 milyon hücre var ve %22,5'i tehlikeli.

| Yöntem | Precision | Recall | F1 | Saha başına ortalama AP |
|---|---:|---:|---:|---:|
| CTX eğimi ≥ 15°, doğrudan | 0.94 | 0.56 | 0.70 | 0.718 |
| CTX eğimi, eşik doğrulamada seçildi (8–12°) | 0.79 | 0.71 | 0.75 | 0.718 |
| Ağaç modeli, yalnızca arazi modeli | 0.80 | 0.71 | 0.75 | 0.746 |
| **Ağaç modeli, arazi modeli + görüntü** | 0.83 | 0.74 | **0.78** | **0.780** |
| U-Net, arazi modeli + görüntü (3 tohumun ortalaması) | 0.79 | 0.75 | 0.77 | 0.769 |

Precision, recall ve F1 bütün sahaların hücreleri birlikte sayılarak hesaplandı. AP eşik gerektirmez ve sahalar üzerinden ortalanır; böylece büyük sahalar sonucu tek başına belirlemez.

![Saha bazında ortalama kesinlik](reports/per_site_ap.png)

| Karşılaştırma (saha başına AP) | Ortalama fark | %95 GA | Daha iyi olduğu saha |
|---|---:|---|---:|
| Görüntülü ağaç − eğim eşiği | +0.062 | +0.045 … +0.083 | 47 / 48 |
| Görüntülü ağaç − görüntüsüz ağaç | +0.034 | +0.022 … +0.048 | 45 / 48 |
| U-Net − eğim eşiği | +0.051 | +0.034 … +0.071 | 46 / 48 |
| U-Net − görüntülü ağaç | −0.011 | −0.018 … −0.004 | 12 / 48 |

- **Öğrenme neredeyse her sahada işe yarıyor, ama kazanç ölçülü.** Tahmin edilebilecek olanın çoğunu eğim zaten tek başına açıklıyor.
- **Görüntü, arazi modelinde olmayan bilgi taşıyor.** Görüntü çıkarılınca kazancın yaklaşık yarısı kayboluyor. Olası neden, stereo eşlemenin düzleştirdiği küçük dik şekillerin görüntüde hâlâ gölge oluşturması; bunu sınamadım.
- **U-Net üç tohumun hiçbirinde ağaç modelini geçemiyor.** Ortalama AP tohum 0, 1 ve 2'de 0.766, 0.771 ve 0.770; hep ağaçların altında ve her koşunun ağaçlara göre %95 güven aralığı sıfırı dışlıyor. Ağaç modeli tohuma neredeyse duyarsız: üç koşuda da 0.780. Fark küçük, yaklaşık 0.01 AP. Bu, yaklaşık 32 sahayla eğitilmiş küçük bir ağ; daha büyük bir ağın geçemeyeceğini göstermez.
- **Kazanç, tehlikenin seyrek olduğu yerde en büyük.** Tehlikesi en az 16 sahada AP 0.54'ten 0.63'e, en çok 16 sahada 0.89'dan 0.92'ye çıkıyor.
- **Küçük tehlikeler hâlâ kaçıyor.** En iyi model, alanının dörtte üçünden fazlası dik olan hücrelerin %92'sini, yalnızca %10–25'i dik olanların ise %32'sini buluyor ([tablo](reports/recall_by_steep_share.csv)). Böyle bir harita yamaçları ve sarplıkları bulur; HiRISE'ın yerini tutmaz.
- **Yanlış alarmların bir kısmı girdinin kendisinden geliyor.** CTX arazi modellerinde stereo eşlemenin bozulduğu yerlerde yapay basamaklar var. Bunlardan biri, ne görüntüde ne HiRISE'da karşılığı olan, onlarca metre yüksekliğinde dümdüz bir basamak; model onu yüksek güvenle tehlikeli işaretliyor. Yanlış alarmların %8,5'inde CTX 15°'den dik derken HiRISE en az 8° daha düz ([tablo](reports/false_alarms.csv)).

Haritalar, ağaç modelinin F1'i en çok artırdığı ve en çok düşürdüğü ikişer sahayı gösteriyor. Her kare sahadan en fazla 240 × 240 hücrelik bir kesit; altındaki F1 ise sahanın tamamına ait.

![Tehlike haritaları](reports/maps.png)

Haritalarda mavi: yakalanan tehlike, turuncu: yanlış alarm, siyah: kaçırılan tehlike.

### Daha iyi harita daha iyi rota veriyor mu?

Her sahada, aralarında en az 2 km olan 5 rastgele başlangıç–hedef çifti en ucuz yolla (Dijkstra, 8 komşu) bağlanır. Tehlikeli işaretlenen hücreden geçmek, uzunluğunun 20 katına mal olur. Rota tahmin haritasıyla planlanır, HiRISE haritasıyla denetlenir.

| Planlamada kullanılan harita | km başına tehlikeli hücre | Hiç tehlikeye girmeyen rota | Yol uzaması |
|---|---:|---:|---:|
| yok (olabildiğince düz) | 9.3 | %12 | %0 |
| CTX eğimi, en yüksek F1 eşiği | 6.8 | %14 | %9 |
| Ağaç modeli, en yüksek F1 eşiği | 6.0 | %15 | %8 |
| CTX eğimi, %95 recall eşiği | 6.2 | %14 | %23 |
| Ağaç modeli, %95 recall eşiği | 4.9 | %24 | %21 |
| CTX eğimi, olasılıkla orantılı maliyet | 5.3 | %19 | %10 |
| **Ağaç modeli, olasılıkla orantılı maliyet** | **4.4** | **%24** | %13 |
| HiRISE'ın kendisi (üst sınır) | 1.7 | %70 | %11 |

- **Haritayı planlamadan önce eşiklememek daha iyi.** Tahmin edilen olasılığı doğrudan maliyet olarak kullanmak, ağaç modelinde iki eşikten de iyi: temkinli eşikten daha az tehlikeli hücre ve %21 yerine %13 uzama. Eğim, eğitim sahalarında öğrenilen monoton bir eğriyle olasılığa çevriliyor.
- Olasılık maliyetiyle, öğrenilmiş harita eğim haritasına göre rota başına 5 tehlikeli hücre kazandırıyor (%95 GA 4–7). Temkinli eşikte, öğrenilmiş haritayla planlanan rotalar eğim haritasıyla planlananlara göre rota başına 10 tehlikeli hücre daha az geçiyor (%95 GA 7–14, sahalar yeniden örneklendi). Yol uzaması benzer.
- HiRISE satırına kalan mesafe, 20 m'lik veriyle planlamanın bedeli. Dört rotadan üçü hâlâ en az bir tehlikeli hücreden geçiyor.

### Olasılıklara güvenilebilir mi?

Yukarıdaki rota maliyeti tahmin edilen olasılığı doğrudan kullanıyor; yani "%80" denen hücrelerin yaklaşık %80'i gerçekten tehlikeli olmalı. Doğrulama sahalarında öğrenilen iki düzeltme de (Platt ve izotonik regresyon) denendi.

| Yöntem | Kalibrasyon hatası, havuzda | Saha medyanı | En kötü saha | Saha başına Brier skoru |
|---|---:|---:|---:|---:|
| Olasılığa çevrilmiş CTX eğimi | 0.005 | 0.045 | 0.30 | 0.079 |
| **Ağaç modeli, düzeltmesiz** | 0.007 | **0.035** | 0.29 | **0.068** |
| Ağaç modeli + Platt | 0.008 | 0.042 | 0.31 | 0.070 |
| Ağaç modeli + izotonik | 0.012 | 0.040 | 0.31 | 0.070 |
| U-Net (tohum 0) | 0.012 | 0.049 | 0.32 | 0.071 |

Kalibrasyon hatası, 10 olasılık aralığında tahmin ile gerçekleşen oran arasındaki ortalama farktır. Brier skoru, olasılığın ortalama kare hatasıdır. İkisinde de düşük olan iyidir.

- **Bütün sahaların ortalamasında evet.** Ağaç modelinin %80–90 verdiği hücrelerin %83'ü gerçekten tehlikeli.
- **Tek bir yeni sahada daha az.** Tahmin edilen tehlikeli alan payı 48 sahanın 13'ünde 5 yüzde puandan fazla şaşıyor. En kötü sahada hücrelerin %55'i tehlikeli, ağaç modeli %26 diyor; CTX eğimi ve U-Net de aynı sahada aynı ölçüde yanılıyor. Havuzlanmış eğri bunu gizliyor, çünkü ters yöndeki hatalar birbirini götürüyor.
- **Hatalar ortalamaya doğru çekiyor.** Tehlikesi en az 16 saha medyan 2,6 puan fazla, en çok 16 saha 2,7 puan eksik tahmin ediliyor.
- **6 doğrulama sahasıyla düzeltmek ortalamada durumu kötüleştiriyor.** Brier skoru Platt ile 0.0019 (%95 GA 0.0005–0.0034), izotonik regresyonla 0.0018 (0.0005–0.0032) artıyor. Sahaların yaklaşık yarısı iyileşiyor, ama tehlikeli alan payı 10 puandan fazla şaşan saha sayısı 1'den 7'ye çıkıyor. Altı saha yeni bir sahayı temsil etmeye yetmiyor; bu yüzden düzeltmesiz olasılıklar kullanılmaya devam ediyor.

![Kalibrasyon](reports/calibration.png)

### İki arazi modeli üst üste oturmuyor

Öğrenmeden önce HiRISE modelini CTX'e oturtmak için **medyan 250 m (en fazla 717 m)** kaydırmak gerekti. Kaymanın kuzey–güney bileşeni enlemle birlikte, derece başına 8,4 m artıyor (R² 0,55; Spearman 0,75).

Nedenini bilmiyorum. Kontrol ettiğim 16 sahada iki ürün de aynı küreyi (3 396 190 m) ve aynı izdüşümü bildiriyor; yani basit bir koordinat sistemi uyuşmazlığı değil. Regresyona yüksekliği eklemek de bir şey katmıyor (R² 0,56).

Bu adım atlanırsa CTX eğiminin saha bazında ortalama AP'si 0,72'den 0,53'e düşüyor. Bu, buradaki bütün model seçimlerinden daha büyük bir etki; etiketler yanlış hücrelerin üzerine düşüyor.

![Kayma ve eğim yanlılığı](reports/coregistration_and_bias.png)

CTX araziyi ayrıca düzleştiriyor. HiRISE'ın 5–10° ölçtüğü yerlerde CTX eğiminin medyanı %26 daha düşük. Bu yüzden 15° sınırını CTX'e doğrudan uygulamak tehlikeli hücrelerin yalnızca %56'sını buluyor. 8°'lik bir CTX eşiği %80'ini bulur, karşılığında güvenli hücrelerin %12'sini yanlış işaretler ([tablo](reports/ctx_threshold.csv)).

### Daha çok saha işe yarar mı?

Bu model için muhtemelen çok az. Aynı test sahalarında, eğime göre ortalama AP kazancı 2 eğitim sahasıyla +0.013, 8 sahayla +0.051, 16 sahayla +0.058, yaklaşık 32 sahayla +0.062. 16'dan 32'ye çıkmak yalnızca 0.004 ekliyor (%95 GA 0.001–0.007). Aynı veriden daha fazla toplamak yerine daha iyi girdi ya da öznitelik denemek daha umut verici. Eğri yalnızca ağaç modeli için ölçüldü; U-Net daha çok veriye ihtiyaç duyabilir.

![Öğrenme eğrisi](reports/learning_curve.png)

### Sınır 25° olsaydı

Tehlike 25°'den dik diye tanımlanınca tablo değişmiyor. Tehlikeli hücrelerin payı %9,6'ya iniyor; eğim eşiğinin ortalama AP'si 0.567, ağaç modelininki 0.635 (+0.068, %95 GA +0.050 … +0.088; 48 sahanın 42'sinde daha iyi).

## Yöntem

1. **Saha seçimi.** USGS arşivinden 50° G – 50° K arasında, birbirinden en az 5° uzak rastgele HiRISE arazi modelleri; her biri onu kapsayan bir CTX modeliyle eşlenir. Bulut-optimize dosyalardan yalnızca gereken pencere okunur.
2. **Eş-kayıt.** İki model yüksek geçiren filtreden geçirilir ve ±1,2 km içinde normalize çapraz korelasyonla (FFT) eşlenir. Korelasyonu 0,7'nin altında kalan ya da düzeltmeden sonra kayması süren sahalar atılır.
3. **Etiket.** Eğim, yaklaşık 5 m ızgarada Horn'un 3×3 yöntemiyle hesaplanır. Doğu–batı aralığı cos(enlem) ile düzeltilir; eş dikdörtgensel izdüşümde bu yapılmazsa eğim yanlış çıkar.
4. **Modeller.** Gradyan artırmalı ağaçlar 15 öznitelik kullanır: birkaç ölçekte eğim, pürüzlülük, göreli yükseklik, eğrilik ve görüntü dokusu. U-Net küçüktür ve 6 kanal alır.
5. **Doğrulama.** Saha bazında 5 kat. Her katta 6 saha, eşik seçimi ve erken durdurma için ayrılır. Güven aralıkları hücreleri değil sahaları yeniden örnekler, çünkü komşu hücreler bağımsız değildir.

## Çalıştırma

```bash
pip install -r requirements.txt pytest
bash tests/smoke_test.sh                                   # birim testleri + sentetik sahalar, indirme yok

python src/build_dataset.py --out data/sites --n-sites 48  # USGS arşivinden okur
python src/run_cv.py --methods slope hgb hgb_dem --save-preds
for s in 0 1 2; do python src/run_cv.py --methods unet --seed $s --save-preds; done   # 4 CPU çekirdeğinde tohum başına 15-60 dk
for s in 1 2; do python src/run_cv.py --methods hgb --seed $s --out runs/hgb_seeds; done   # ağaç modeli için tohum denetimi, tablolara girmez
python src/report.py && python src/analysis.py
for p in f1 r95 soft; do python src/traverse.py --point $p; done
python src/calibration.py
python src/learning_curve.py
python src/run_cv.py --methods slope hgb --thr 25 --out runs/thr25
```

| Dosya | Görevi |
|---|---|
| [`src/geo.py`](src/geo.py) | Eğim, yüksek geçiren filtre, FFT ile kayma bulma |
| [`src/build_dataset.py`](src/build_dataset.py) | Saha seçimi, eş-kayıt, etiket üretimi |
| [`src/data.py`](src/data.py) | Öznitelikler, katlar, metrikler |
| [`src/unet.py`](src/unet.py), [`src/run_cv.py`](src/run_cv.py) | Modeller ve çapraz test |
| [`src/report.py`](src/report.py) | Tablolar, bootstrap, haritalar |
| [`src/analysis.py`](src/analysis.py) | Eş-kayıtın etkisi, CTX eğim yanlılığı |
| [`src/traverse.py`](src/traverse.py) | Rota deneyi |
| [`src/calibration.py`](src/calibration.py) | Olasılıkların güvenilirliği ve düzeltme denemesi |
| [`src/learning_curve.py`](src/learning_curve.py) | Eğitim sahası sayısının etkisi |

## Sınırlamalar

- **Sahalar Mars'ın rastgele bir örneği değil.** HiRISE modelleri, araştırmacıların ya da iniş sahası ekiplerinin istediği yerlerde var.
- **Seçim dokulu araziyi kayırıyor.** 96 adaydan 21'i düşük korelasyon, 13'ü CTX modeli olmadığı, 12'si başka nedenlerle elendi. Düz ovalarda korelasyon düşük çıktığı için bu araziler az temsil ediliyor.
- **Tehlike tanımı bana ait.** 15° ve %10 makul yuvarlak sayılar, bir görev şartı değil. Kayalar, kum ve 5 m'den küçük pürüzler kapsam dışı.
- **HiRISE gerçek kabul ediliyor.** Onun stereo eşleme hataları da etikete geçiyor.
- Rota deneyi araç boyutunu, dönüşü ve gidiş yönüne bağlı eğimi hesaba katmıyor.
- Bu bir öğrenme projesidir. Gerçek iniş sahası kararlarında kullanılmamalı.

## Kaynaklar

- USGS Astrogeology, [Analysis Ready Data](https://stac.astrogeology.usgs.gov/): kontrollü HiRISE ve CTX arazi modelleri ve ortofotolar.
- A. S. McEwen vd., "Mars Reconnaissance Orbiter's High Resolution Imaging Science Experiment (HiRISE)," *JGR Planets*, 112, E05S02, 2007.
- M. C. Malin vd., "Context Camera Investigation on board the Mars Reconnaissance Orbiter," *JGR Planets*, 112, E05S04, 2007.
- B. K. P. Horn, "Hill shading and the reflectance map," *Proceedings of the IEEE*, 69(1), 14–47, 1981.
