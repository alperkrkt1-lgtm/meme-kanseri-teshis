# Meme Kanseri Teşhis Asistanı (YAZ332 Dönem Projesi)

İnce iğne aspirasyonu (FNA) görüntülerinden çıkarılmış 30 hücre çekirdeği özniteliğini kullanarak bir meme kitlesinin **iyi huylu** mu **kötü huylu** mu olduğunu tahmin eden makine öğrenmesi projesi.

- **Veri seti:** Wisconsin Diagnostic Breast Cancer (WDBC), 569 örnek, 30 öznitelik (UCI ML Repository; `scikit-learn` içinde hazır gelir, internetten indirme gerekmez)
- **Seçilen model:** L1 düzenlileştirmeli Lojistik Regresyon (C = 1, `class_weight="balanced"`) + standartlaştırma
- **Test sonuçları (114 örnek):** Doğruluk %97,4 · Duyarlılık (kötü huylu) %95,2 · Kesinlik %97,6 · ROC-AUC 0,996
- **Arayüz:** Streamlit web uygulaması
- **Rapor:** [`YAZ332_Proje_Raporu.pdf`](YAZ332_Proje_Raporu.pdf)

> ⚠️ Eğitim amaçlı bir projedir; klinik tanı aracı olarak kullanılamaz.

## Kurulum ve çalıştırma

Python 3.11 veya üstü gerekir.

```bash
git clone https://github.com/alperkrkt1-lgtm/meme-kanseri-teshis.git
cd meme-kanseri-teshis

python -m venv .venv
# Windows:     .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

### Uygulamayı başlatma

```bash
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılır. Uygulamada üç girdi yöntemi vardır:

1. **Veri setinden örnek hasta seç:** 0–568 arası bir numara girip "Tahmin et"e basın. Tahmin ve veri setindeki gerçek tanı birlikte gösterilir.
2. **Değerleri elle gir:** 30 özniteliği tek tek girin (varsayılan değerler medyandır).
3. **CSV dosyası yükle:** Birden çok hasta için toplu tahmin yapar ve sonucu CSV olarak indirmenizi sağlar.

Her tahminde kötü huylu olma olasılığı ve tahmine en çok katkı yapan öznitelikler gösterilir.

### Modeli yeniden eğitme (isteğe bağlı)

Eğitilmiş model `model/model.joblib` olarak depoda hazır durur. Analizi ve eğitimi baştan çalıştırmak için:

```bash
python train.py
```

Bu betik tüm grafikleri (EDA, model karşılaştırma, ROC, karışıklık matrisi vb.) `figures/` klasörüne, sonuç tablolarını `model/` klasörüne yeniden üretir.

## Depo içeriği

| Dosya | Açıklama |
|---|---|
| `app.py` | Streamlit arayüzü |
| `train.py` | EDA + model karşılaştırma + hiperparametre ayarı + değerlendirme |
| `requirements.txt` | Bağımlılıklar |
| `model/model.joblib` | Eğitilmiş model |
| `model/*.csv`, `model/*.json` | Çapraz doğrulama ve test sonuçları, veri istatistikleri |
| `01_…png` – `11_…png` | Raporda kullanılan grafikler |
| `YAZ332_Proje_Raporu.pdf` | Proje raporu |
| `rapor.md` | Raporun kaynak metni |
