---
title: "Meme Kanseri Teşhisinde Hücre Çekirdeği Özniteliklerine Dayalı Makine Öğrenmesi Modeli"
subtitle: "YAZ332 – Makine Öğrenmesi Prensipleri · Dönem Projesi Raporu"
author: "Alper Korkut — 2409111078"
date: "13 Aralık 2026"
lang: tr-TR
---

# 1. Giriş

**Problem.** Meme kanseri, dünyada kadınlarda en sık teşhis edilen kanser türüdür; GLOBOCAN 2022 verilerine göre yılda yaklaşık 2,3 milyon yeni vaka görülmektedir [8]. Memede ele gelen bir kitlenin değerlendirilmesinde ince iğne aspirasyonu (FNA) hızlı ve düşük maliyetli bir yöntemdir: kitleden alınan hücreler mikroskop altında incelenir ve hücre çekirdeklerinin biçimi (boyut, düzensizlik, içbükeylik vb.) kitlenin iyi huylu (benign) mu, kötü huylu (malign) mu olduğu konusunda ipucu verir. Ancak bu değerlendirme gözlemciye bağlıdır ve deneyime göre değişkenlik gösterir.

**Neden önemli?** Kötü huylu bir kitlenin gözden kaçması (yanlış negatif) tedavinin gecikmesine ve sağkalımın düşmesine yol açar. Gereksiz yere kötü huylu denmesi (yanlış pozitif) ise ek biyopsi, kaygı ve maliyet demektir. Nesnel ve tekrarlanabilir bir karar destek aracı her iki hatayı da azaltmaya yardım edebilir.

**Projenin amacı.** Bu projede, FNA görüntülerinden sayısal olarak çıkarılmış 30 çekirdek özniteliğini kullanarak bir kitlenin kötü huylu olma olasılığını tahmin eden bir sınıflandırıcı geliştirilmiştir. Hedefler şunlardır:

1. Veriyi keşifsel olarak analiz edip model seçimini bu analizden türetmek,
2. Kötü huylu sınıfı kaçırmamaya öncelik veren (yüksek duyarlılık), yorumlanabilir bir model eğitmek,
3. Modeli kullanıcıdan girdi alıp tahmin döndüren bir web uygulaması (Streamlit) hâline getirmek.

# 2. Literatür Araştırması

**Street, Wolberg ve Mangasarian (1993) [1].** Bu projede kullanılan veri setinin kaynağı olan çalışmadır. Yazarlar, FNA preparatlarının dijital görüntülerinde hücre çekirdeklerinin sınırlarını etkileşimli olarak belirleyen bir sistem geliştirmiş ve her çekirdek için yarıçap, doku, çevre, alan, pürüzsüzlük, kompaktlık, içbükeylik, içbükey nokta sayısı, simetri ve fraktal boyut olmak üzere 10 özellik hesaplamıştır. Bu özelliklerin ortalaması, standart hatası ve en kötü (en büyük) değeri alınarak 30 öznitelik elde edilmiştir. Sınıflandırma için doğrusal programlamaya dayalı Multisurface Method-Tree (MSM-T) kullanılmış, yalnızca üç öznitelikle çapraz doğrulamada yaklaşık %97 doğruluk bildirilmiştir. Bu sonuç, verinin az sayıda ayırıcı düzlemle ayrılabildiğini, yani büyük ölçüde doğrusal bir yapıya sahip olduğunu göstermesi açısından bizim model seçimimizle doğrudan ilişkilidir.

**Akay (2009) [2].** Destek vektör makinelerini (SVM) F-skoru tabanlı öznitelik seçimiyle birleştiren bir yöntem önermiştir. Wisconsin Breast Cancer veri setinin özgün (9 sitolojik öznitelikli, 683 örnekli) sürümünde farklı eğitim/test oranları denenmiş; beş öznitelikle %80–%20 bölmede %99,51 doğruluk elde edilmiştir. Çalışmanın temel bulgusu, gereksiz özniteliklerin elenmesinin hem başarımı hem de modelin sadeliğini artırdığıdır.

**Asri ve ark. (2016) [3].** SVM, C4.5 karar ağacı, Naive Bayes ve k-en yakın komşu (k-NN) algoritmalarını Wisconsin veri seti (699 örnek) üzerinde WEKA ortamında 10-katlı çapraz doğrulamayla karşılaştırmıştır. En yüksek doğruluk SVM ile (%97,13) elde edilmiş, karar ağacı (%95,13), Naive Bayes (%95,99) ve k-NN (%95,27) daha geride kalmıştır. Yazarlar SVM'in hem doğruluk hem de hata oranları bakımından öne çıktığını belirtmiştir.

**Ek olarak**, Yue ve ark. (2018) [4] derlemesi, Wisconsin veri setleri üzerinde yapay sinir ağları, SVM, karar ağaçları ve k-NN ile yapılan çok sayıda çalışmayı özetlemiş ve bu veri setlerinde başarımın genellikle %95–99 aralığında olduğunu, farkın çoğu zaman ön işleme ve öznitelik seçiminden kaynaklandığını vurgulamıştır.

**Karşılaştırma.** Tablo 1, bu çalışmaları projemizle karşılaştırmaktadır.

| Çalışma | Veri | Yöntem | Değerlendirme | Doğruluk |
|---|---|---|---|---|
| Street ve ark. 1993 [1] | WDBC (30 öz.) | MSM-Tree (doğrusal programlama), 3 öznitelik | Çapraz doğrulama | ≈ %97 |
| Akay 2009 [2] | WBC (9 öz., 683) | SVM + F-skoru öznitelik seçimi | %80–20 bölme | %99,51 |
| Asri ve ark. 2016 [3] | WBC (9 öz., 699) | SVM / C4.5 / NB / k-NN | 10-katlı ÇD | %97,13 (SVM) |
| **Bu proje** | **WDBC (30 öz., 569)** | **L1-Lojistik Regresyon** | **10-katlı ÇD + ayrı test seti** | **%97,6 (ÇD), %97,4 (test)** |

: Literatürdeki çalışmalarla karşılaştırma

Akay ve Asri ve arkadaşlarının çalışmaları özgün 9 öznitelikli veri setini kullandığından sayılar doğrudan karşılaştırılamaz; yine de genel tablo benzerdir. Projemizin farkları şunlardır: (i) Asri ve arkadaşlarından farklı olarak model, popülerlik ya da yalnızca doğruluk değil, **veri analizindeki bulgulara** (doğrusal ayrılabilirlik, güçlü çoklu doğrusallık) dayanarak seçilmiştir. (ii) Akay'ın ayrı bir öznitelik seçimi adımıyla yaptığını, L1 düzenlileştirmesi eğitimin içinde, kendiliğinden yapmaktadır (30 öznitelikten 15'i). (iii) Yalnızca doğruluk değil, klinik açıdan kritik olan **duyarlılık** da raporlanmış ve sınıf ağırlıklandırmasıyla gözetilmiştir. (iv) Hiperparametre ayarı yalnızca eğitim verisinde yapılmış, başarım hiç görülmemiş bir test setinde ölçülmüştür. Tek bir rastgele bölmede elde edilen %99'un üzerindeki sonuçlar, küçük veri setlerinde iyimser olabilir.

# 3. Veri Seti ve Veri Analizi

## 3.1 Kaynak ve yapı

Veri seti, UCI Machine Learning Repository'de yayımlanan **Breast Cancer Wisconsin (Diagnostic)** veri setidir [7]. `scikit-learn` kütüphanesinde `load_breast_cancer()` ile hazır gelir [5].

- **569 örnek** (her biri bir hasta/kitle), **30 sayısal öznitelik**, **ikili hedef**: kötü huylu (M) / iyi huylu (B).
- Öznitelikler, 10 temel çekirdek özelliğinin üç istatistiğidir: `mean` (ortalama), `error` (standart hata) ve `worst` (en büyük üç değerin ortalaması).
- Bu projede **pozitif sınıf = kötü huylu (1)** olarak kodlanmıştır. Böylece duyarlılık (recall), kötü huylu vakaları yakalama oranı anlamına gelir.

## 3.2 Eksik veri, tekrar, sınıf dengesi

- **Eksik değer: 0**, **tekrarlanan satır: 0**. Doldurma (imputation) gerekmemiştir.
- **Sınıf dağılımı:** 357 iyi huylu (%62,7), 212 kötü huylu (%37,3) (Şekil 1). Dengesizlik ağır değildir (yaklaşık 1,7:1), ama kötü huylu sınıf azınlıktadır ve kaçırılması daha maliyetlidir. Bu nedenle (a) eğitim/test bölmesi ve çapraz doğrulama **katmanlı (stratified)** yapılmış, (b) `class_weight="balanced"` seçeneği hiperparametre olarak denenmiş, (c) doğruluğun yanında **duyarlılık, F1 ve ROC-AUC** izlenmiştir.

![Sınıf dağılımı](../figures/01_sinif_dagilimi.png){width=45%}

## 3.3 Ölçek farkları ve dağılımlar

Özniteliklerin büyüklükleri arasında çok büyük farklar vardır: `worst area` 4000'in üzerine çıkarken `fractal dimension error` 0,03'ün altında kalır, yani aralarında yaklaşık 100.000 kat fark vardır (Şekil 2). Uzaklık veya katsayı büyüklüğüne dayalı modellerde (lojistik regresyon, SVM, k-NN) bu fark, büyük ölçekli özniteliklerin baskın çıkmasına yol açar. Ayrıca L1/L2 cezası, katsayıların karşılaştırılabilir ölçekte olmasını gerektirir. Bu nedenle tüm modellerde **standartlaştırma** (sıfır ortalama, birim varyans) uygulanmıştır. Standartlaştırıcı, veri sızıntısını önlemek için bir `Pipeline` içinde **yalnızca eğitim katlarında** öğrenilmiştir.

![Özniteliklerin maksimum değerleri (log ölçek)](../figures/02_olcek_farki.png){width=85%}

Şekil 3, en ayırt edici özniteliklerin sınıflara göre dağılımını göstermektedir. `worst concave points`, `mean concave points`, `worst area` ve `mean radius` özniteliklerinde iki sınıfın dağılımları belirgin biçimde ayrışmaktadır. `mean smoothness` ve `mean texture` gibi özniteliklerde ise örtüşme fazladır. Dağılımlar genel olarak sağa çarpıktır; en çarpık olanlar `area error` (çarpıklık 5,45) ve `concavity error` (5,11) gibi standart hata öznitelikleridir. IQR kuralına göre 171 satırda en az bir aykırı değer vardır. Ancak bu değerler ölçüm hatası değil, büyük ve düzensiz (çoğunlukla kötü huylu) tümörlerin doğal sonucudur. Bu yüzden silinmemiştir; silmek tam da en önemli vakaları atmak anlamına gelirdi.

![Seçili özniteliklerin sınıflara göre yoğunluk dağılımları](../figures/03_dagilimlar.png){width=95%}

## 3.4 Korelasyonlar

Korelasyon matrisi (Şekil 4), öznitelikler arasında **güçlü çoklu doğrusallık** olduğunu göstermektedir. 435 öznitelik çiftinden **21'inde |r| > 0,9**'dur. Örneğin `mean radius` ile `mean perimeter` arasında r = 0,998, `mean radius` ile `mean area` arasında r = 0,987'dir. Bu şaşırtıcı değildir, çünkü çevre ve alan geometrik olarak yarıçapın fonksiyonlarıdır. Sonuç olarak 30 öznitelik, bilgi bakımından çok daha az sayıda bağımsız boyut taşımaktadır: PCA'ya göre varyansın %95'ini açıklamak için **10 bileşen** yeterlidir.

![Öznitelik korelasyon matrisi](../figures/04_korelasyon.png){width=80%}

Hedefle en yüksek korelasyona sahip öznitelikler `worst concave points` (0,79), `worst perimeter` (0,78), `mean concave points` (0,78), `worst radius` (0,78) ve `mean perimeter`'dır (0,74) (Şekil 5). Yani boyut ve şekil düzensizliği arttıkça kötü huylu olma olasılığı artmaktadır. Bu da tıbbi bilgiyle uyumludur.

![Özniteliklerin hedefle korelasyonu](../figures/05_hedef_korelasyon.png){width=70%}

## 3.5 Doğrusal ayrılabilirlik

Standartlaştırılmış veri iki ana bileşene izdüşürüldüğünde (Şekil 6; PC1 %44,3, PC2 %19,0 varyans), iki sınıfın büyük ölçüde **tek bir doğru ile ayrılabildiği** görülmektedir. Bu sezgiyi sayısal olarak sınamak için iki deney yapılmıştır:

- Yalnızca **2 ana bileşen** üzerinde eğitilen doğrusal bir lojistik regresyon, eğitim verisinin **%95,6**'sını doğru sınıflandırmaktadır.
- 30 özniteliğin tamamında neredeyse hiç düzenlileştirilmemiş (C = 10.000) doğrusal SVM, eğitim verisinin **%99,8**'ini ayırabilmektedir (569 örnekten yalnızca 1 hata).

Dolayısıyla veri, 30 boyutlu uzayda **neredeyse doğrusal olarak ayrılabilir** durumdadır. Karar sınırını öğrenmek için doğrusal olmayan bir modele ihtiyaç yoktur.

![PCA ile 2 boyutlu izdüşüm](../figures/06_pca.png){width=60%}

## 3.6 Ön işleme özeti

1. Hedefin yeniden kodlanması (kötü huylu = 1).
2. Katmanlı **%80 eğitim (455) / %20 test (114)** bölmesi (`random_state = 42`). Test seti, son değerlendirmeye kadar hiç kullanılmamıştır.
3. `StandardScaler` ile standartlaştırma (Pipeline içinde, sızıntısız).
4. Aykırı değerler korunmuştur. Öznitelik seçimi ayrı bir adım olarak değil, L1 düzenlileştirmesi aracılığıyla model içinde yapılmıştır.

# 4. Model Seçiminin Gerekçesi

Model seçimi doğrudan Bölüm 3'teki bulgulardan türetilmiştir:

| Veri analizindeki bulgu | Modele yansıması |
|---|---|
| Veri neredeyse doğrusal ayrılabilir (§3.5) | Doğrusal bir karar sınırı yeterlidir. RBF-SVM, ağaç toplulukları gibi esnek modeller ek bir kazanç sağlamaz, yalnızca aşırı öğrenme riski getirir. → **Doğrusal model** |
| Az örnek (n = 569), görece çok öznitelik (p = 30) | Varyansı düşük, az parametreli bir model daha iyi genellenir. → **Düzenlileştirme** |
| Güçlü çoklu doğrusallık; 21 çift için \|r\| > 0,9 (§3.4) | Bilgi tekrarlıdır. **L1 (Lasso)** cezası birbirinin kopyası olan özniteliklerden birini seçip diğerlerinin katsayısını sıfırlar; böylece hem kararlı hem sade bir model elde edilir [6]. |
| Kötü huylu sınıf azınlıkta ve kaçırılması daha maliyetli (§3.2) | `class_weight="balanced"` ile azınlık sınıfın hatası daha ağır cezalandırılır. Model **olasılık** ürettiği için karar eşiği klinik ihtiyaca göre kaydırılabilir. |
| Tıbbi uygulama | Katsayılar doğrudan yorumlanabilir; uygulamada her tahminin hangi özniteliklerden kaynaklandığı gösterilebilir. |

Bu gerekçelerle **L1 düzenlileştirmeli lojistik regresyon** seçilmiştir. Seçimin yalnızca kurama dayanmadığını göstermek için sekiz aday model, eğitim seti üzerinde aynı 10-katlı katmanlı çapraz doğrulama ile karşılaştırılmıştır (Tablo 3, Şekil 7). Tüm modeller varsayılan hiperparametreleriyle, standartlaştırma sonrası çalıştırılmıştır.

| Model | Doğruluk | Duyarlılık | Kesinlik | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Lojistik Regresyon** | **0,976 ± 0,023** | **0,959** | 0,978 | **0,967** | **0,995** |
| RBF-SVM | 0,971 ± 0,024 | 0,947 | 0,978 | 0,960 | 0,994 |
| Gradient Boosting | 0,967 ± 0,026 | 0,947 | 0,965 | 0,955 | 0,992 |
| Doğrusal SVM | 0,967 ± 0,026 | 0,941 | 0,971 | 0,955 | 0,993 |
| Rastgele Orman | 0,960 ± 0,034 | 0,935 | 0,958 | 0,946 | 0,988 |
| k-En Yakın Komşu (k=5) | 0,963 ± 0,040 | 0,906 | 0,992 | 0,945 | 0,988 |
| Gaussian Naive Bayes | 0,936 ± 0,036 | 0,900 | 0,931 | 0,913 | 0,986 |
| Karar Ağacı | 0,917 ± 0,039 | 0,888 | 0,888 | 0,887 | 0,911 |

: Aday modellerin 10-katlı çapraz doğrulama sonuçları (eğitim seti, pozitif sınıf: kötü huylu)

![Aday modellerin CV F1 skorları](../figures/07_model_karsilastirma.png){width=70%}

Sonuçlar veri analizindeki beklentiyi doğrulamaktadır:

- **Doğrusal olmayan modeller kazanç sağlamamıştır.** RBF-SVM, Gradient Boosting ve Rastgele Orman, lojistik regresyonu geçememiştir. Bu, karar sınırının doğrusal olduğunu gösteren bir başka kanıttır.
- **Gaussian Naive Bayes** özniteliklerin koşullu bağımsız olduğunu varsayar. Güçlü korelasyonlar (§3.4) bu varsayımı açıkça bozduğu için başarımı düşüktür.
- **Tek karar ağacı** eksenlere paralel bölmeler yapar. Eğik (çok özniteliğin bileşimi olan) bir doğrusal sınırı ancak çok sayıda basamakla yaklaşık olarak öğrenebilir ve küçük veride yüksek varyanslıdır. Bu yüzden en düşük skoru almıştır.
- **k-NN**, kesinliği yüksek ama duyarlılığı düşük (0,906) bir model olmuştur. Azınlık sınıftaki dağınık (aykırı) kötü huylu örnekleri komşulukla yakalamakta zorlanmaktadır.

# 5. Model

## 5.1 Kuramsal açıklama

Lojistik regresyon, standartlaştırılmış girdi vektörü $\mathbf{x}$ için kötü huylu olma olasılığını doğrusal bir skorun sigmoid dönüşümü olarak modeller:

$$P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}$$

Karar sınırı $\mathbf{w}^\top\mathbf{x} + b = 0$ hiperdüzlemidir, yani model doğrusal bir sınıflandırıcıdır. $w_j$ katsayısı, $j$. özniteliğin bir standart sapma artmasının log-odds'u ne kadar değiştirdiğini gösterir; bu sayede model yorumlanabilir.

Parametreler, L1 cezalı ve sınıf ağırlıklı log-kaybın en küçüklenmesiyle bulunur:

$$\min_{\mathbf{w},b}\; \lVert \mathbf{w} \rVert_1 + C \sum_{i=1}^{n} s_{y_i}\,\log\!\left(1 + e^{-\tilde{y}_i(\mathbf{w}^\top \mathbf{x}_i + b)}\right), \qquad \tilde{y}_i \in \{-1,+1\}$$

Burada $C$ düzenlileştirmenin tersidir (küçük $C$ daha güçlü ceza demektir). $s_k = n / (2\,n_k)$ ise "balanced" sınıf ağırlığıdır: azınlık sınıftaki (kötü huylu) her hata yaklaşık 1,35 kat, çoğunluk sınıfındaki her hata yaklaşık 0,80 kat ağırlık alır. L1 normunun sıfırda türevlenemeyen köşeli yapısı, en iyi çözümde bazı katsayıların **tam olarak sıfır** olmasını sağlar. Bu, gömülü bir öznitelik seçimidir [6]. Problem dışbükeydir, dolayısıyla tek bir global en iyi çözümü vardır. Çözücü olarak koordinat inişi kullanan `liblinear` seçilmiştir [5].

## 5.2 Hiperparametreler ve eğitim süreci

Hiperparametreler, **yalnızca eğitim seti** üzerinde 10-katlı katmanlı çapraz doğrulamayla, F1 skoru en büyüklenerek ızgara aramasıyla (`GridSearchCV`) seçilmiştir. Toplam 36 kombinasyon × 10 kat = 360 model eğitilmiştir.

| Hiperparametre | Aranan değerler | Seçilen |
|---|---|---|
| `C` | 0,01; 0,03; 0,1; 0,3; 1; 3; 10; 30; 100 | **1** |
| `penalty` | L1, L2 | **L1** |
| `class_weight` | None, balanced | **balanced** |

: Hiperparametre arama uzayı

En iyi kombinasyonun CV F1 skoru **0,970**'tir (varsayılan ayarlarla 0,967). Şekil 8, $C$'nin etkisini göstermektedir. Çok küçük $C$ değerlerinde (özellikle L1'de) model aşırı basitleşir ve az öğrenir (underfitting). $C$ büyüdükçe ceza zayıflar ve model gürültüye uyum sağlamaya başlar (overfitting). En iyi değer bu iki uç arasında, $C = 1$ civarındadır.

![C hiperparametresinin CV F1 üzerindeki etkisi](../figures/08_hiperparametre.png){width=70%}

Seçilen ayarlarla son model tüm eğitim setinde (455 örnek) yeniden eğitilmiştir. **L1 cezası 30 katsayıdan 15'ini sıfırlamıştır.** Örneğin `radius`, `perimeter` ve `area` üçlüsünden yalnızca birkaçı modelde kalmıştır. Bu, §3.4'teki çoklu doğrusallığın beklenen sonucudur. Eğitimli model, standartlaştırıcıyla birlikte tek bir `Pipeline` nesnesi olarak `model/model.joblib` dosyasına kaydedilmiştir.

# 6. Deneyler ve Sonuçlar

## 6.1 Metrikler

Tıbbi tanı probleminde iki hata türünün maliyeti eşit olmadığından yalnızca doğruluk yeterli değildir. Bu nedenle şu metrikler kullanılmıştır:
**Duyarlılık** = TP/(TP+FN), yani kötü huylu vakaların ne kadarının yakalandığı (en kritik metrik);
**Kesinlik** = TP/(TP+FP);
**F1**, duyarlılık ile kesinliğin harmonik ortalaması;
**ROC-AUC**, eşikten bağımsız ayırt etme gücü.

## 6.2 Test seti sonuçları

Son model, eğitim ve ayar sürecinde hiç kullanılmamış **114 örneklik test setinde** değerlendirilmiştir. Karşılaştırma için en güçlü alternatif modeller de aynı eğitim setinde eğitilip aynı test setinde ölçülmüştür (Tablo 5).

| Model | Doğruluk | Duyarlılık | Kesinlik | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **L1-Lojistik Regresyon (seçilen)** | **0,974** | **0,952** | 0,976 | **0,964** | **0,996** |
| RBF-SVM | 0,974 | 0,929 | 1,000 | 0,963 | 0,995 |
| Rastgele Orman | 0,974 | 0,929 | 1,000 | 0,963 | 0,994 |
| Gradient Boosting | 0,965 | 0,905 | 1,000 | 0,950 | 0,995 |
| k-En Yakın Komşu (k=5) | 0,956 | 0,905 | 0,974 | 0,938 | 0,982 |

: Test seti sonuçları (n = 114; 42 kötü huylu, 72 iyi huylu)

![Karışıklık matrisi (test seti)](../figures/09_karisiklik_matrisi.png){width=42%} ![ROC eğrisi (test seti)](../figures/10_roc.png){width=46%}

## 6.3 Yorum

- **Karışıklık matrisi:** 42 kötü huylu vakanın **40'ı** doğru yakalanmış, 2'si kaçırılmıştır (FN). 72 iyi huylu vakadan yalnızca 1'i yanlışlıkla kötü huylu denmiştir (FP). Genel doğruluk %97,4'tür.
- **Alternatiflerle karşılaştırma:** RBF-SVM ve Rastgele Orman da aynı doğruluğa ulaşmıştır, ancak bunlar 3 kötü huylu vakayı kaçırmıştır (duyarlılık 0,929). Seçilen model, sınıf ağırlıklandırması sayesinde bir kötü huylu vakayı daha yakalamış, bunun karşılığında bir yanlış pozitif vermiştir. Klinik açıdan bu, tercih edilmesi gereken ödünleşimdir. Gradient Boosting ve k-NN 4 vakayı kaçırmıştır. Test seti küçük olduğu için bu farklar tek tek vakalara karşılık gelir ve istatistiksel olarak kesin değildir. Yine de çapraz doğrulama sonuçlarıyla (Tablo 3) tutarlıdır.
- **ROC-AUC = 0,996:** Model, olasılık sıralamasında neredeyse kusursuzdur. Bu, karar eşiğinin 0,5'ten aşağı çekilmesiyle duyarlılığın daha da artırılabileceğini göstermektedir (bkz. Gelecek çalışmalar).
- **ÇD ve test tutarlılığı:** CV doğruluğu (0,976 ± 0,023) ile test doğruluğu (0,974) birbirine çok yakındır. Bu, modelin aşırı öğrenmediğini göstermektedir.
- **Katsayıların yorumu (Şekil 9):** Kötü huylu yönündeki en büyük katsayılar `worst radius`, `radius error`, `worst texture`, `mean concave points` ve `worst concavity` özniteliklerine aittir. Yani büyük, dokusu düzensiz ve çekirdek sınırı içbükey olan hücreler kötü huylulukla ilişkilidir. Bu sonuç, sitopatolojideki bilinen malignite kriterleriyle (çekirdek büyümesi, düzensiz çekirdek zarı) uyumludur. Negatif katsayılar (ör. `compactness error`), diğer öznitelikler sabitken etki eden kısmi etkilerdir. Çoklu doğrusallık nedeniyle bunları tek başına nedensel olarak yorumlamak doğru değildir.

![Lojistik regresyon katsayıları (sıfır olmayan 15 öznitelik)](../figures/11_katsayilar.png){width=65%}

## 6.4 Uygulama

Model, Streamlit ile geliştirilen bir web arayüzüne entegre edilmiştir (`app.py`). Kullanıcı (i) veri setinden bir örnek hasta seçebilir, (ii) 30 özniteliği elle girebilir veya (iii) çok sayıda hasta için CSV yükleyebilir. Uygulama kötü huylu olma olasılığını, tahmini sınıfı ve tahmine en çok katkı yapan öznitelikleri (standartlaştırılmış değer × katsayı) gösterir. Çalıştırma adımları depodaki README dosyasındadır.

# 7. Sonuç ve Kaynakça

## 7.1 Kazanımlar

Bu projede FNA görüntülerinden çıkarılmış özniteliklerle meme kitlelerini sınıflandıran bir model, veri analizinden türetilmiş bir gerekçeyle seçilmiş, eğitilmiş ve bir web uygulamasına dönüştürülmüştür. Keşifsel analiz, verinin neredeyse doğrusal ayrılabilir olduğunu ve güçlü çoklu doğrusallık içerdiğini göstermiştir. Bu bulgulara uygun olarak seçilen L1 düzenlileştirmeli, sınıf ağırlıklı lojistik regresyon, öznitelik sayısını yarıya indirerek hem daha karmaşık modellerle (RBF-SVM, Rastgele Orman, Gradient Boosting) aynı ya da daha iyi başarıma ulaşmış (test doğruluğu %97,4, duyarlılık %95,2, ROC-AUC 0,996) hem de yorumlanabilir kalmıştır. Projenin temel dersi, "en güçlü" ya da en popüler model yerine verinin yapısına uygun en basit modelin genellikle en iyi seçim olduğudur.

## 7.2 Kısıtlar

- Veri seti küçüktür (569 örnek) ve tek bir merkezden (Wisconsin Üniversitesi Hastaneleri) gelmektedir. Farklı laboratuvar, boyama ve görüntüleme koşullarına genellenebilirliği sınanmamıştır.
- Öznitelikler, çekirdek sınırlarının **elle/etkileşimli** belirlenmesiyle çıkarılmıştır. Uygulama doğrudan görüntüden çalışmamakta, bu 30 sayısal değerin hazır olmasını gerektirmektedir.
- Test seti küçük olduğu için (42 kötü huylu vaka), tek bir vakadaki fark duyarlılığı yaklaşık 2,4 puan değiştirmektedir. Sonuçların güven aralıkları geniştir.
- Model yalnızca iki sınıf ayırır. Tümör alt tipi, evre veya prognoz hakkında bilgi vermez. Bir klinik tanı aracı değildir.

## 7.3 Gelecek çalışmalar

- **Eşik ayarı:** Duyarlılığı en az %99 olacak şekilde karar eşiğini doğrulama verisi üzerinde belirlemek ve kesinlikteki kaybı raporlamak.
- **Olasılık kalibrasyonu** ve bootstrap ile metriklerin güven aralıklarını hesaplamak.
- **Görüntüden uçtan uca öğrenme:** Hücre çekirdeği bölütlemesi ve CNN tabanlı özellik çıkarımıyla elle öznitelik çıkarma ihtiyacını ortadan kaldırmak.
- Farklı merkezlerden gelen veriyle **dış doğrulama** yapmak.

## 7.4 Kaynakça (IEEE)

[1] W. N. Street, W. H. Wolberg, and O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis," in *Proc. SPIE 1905, Biomedical Image Processing and Biomedical Visualization*, San Jose, CA, USA, 1993, pp. 861–870.

[2] M. F. Akay, "Support vector machines combined with feature selection for breast cancer diagnosis," *Expert Systems with Applications*, vol. 36, no. 2, pp. 3240–3247, 2009, doi: 10.1016/j.eswa.2008.01.009.

[3] H. Asri, H. Mousannif, H. Al Moatassime, and T. Noel, "Using machine learning algorithms for breast cancer risk prediction and diagnosis," *Procedia Computer Science*, vol. 83, pp. 1064–1069, 2016, doi: 10.1016/j.procs.2016.04.224.

[4] W. Yue, Z. Wang, H. Chen, A. Payne, and X. Liu, "Machine learning with applications in breast cancer diagnosis and prognosis," *Designs*, vol. 2, no. 2, p. 13, 2018.

[5] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[6] R. Tibshirani, "Regression shrinkage and selection via the lasso," *Journal of the Royal Statistical Society: Series B*, vol. 58, no. 1, pp. 267–288, 1996.

[7] W. H. Wolberg, W. N. Street, and O. L. Mangasarian, "Breast Cancer Wisconsin (Diagnostic)," UCI Machine Learning Repository, 1995, doi: 10.24432/C5DW2B.

[8] F. Bray *et al.*, "Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries," *CA: A Cancer Journal for Clinicians*, vol. 74, no. 3, pp. 229–263, 2024.

# Kullanılan Yapay Zekâ Araçları

Bu projede **Claude (Anthropic)** yapay zekâ asistanı kullanılmıştır. Kullanım amaçları şunlardır:

- **Kod yazımı:** Veri analizi ve model eğitimi betiği (`train.py`), Streamlit arayüzü (`app.py`) ve README dosyasının hazırlanması.
- **Literatür taraması:** İlgili akademik çalışmaların bulunması ve künye bilgilerinin doğrulanması.
- **Metin yazımı ve düzenleme:** Rapor metninin taslaklanması, Türkçe ifadelerin düzenlenmesi ve PDF'e dönüştürülmesi.

Tüm sayısal sonuçlar, depodaki `train.py` betiğinin çıktılarından alınmıştır ve betik yeniden çalıştırılarak aynen üretilebilir.
