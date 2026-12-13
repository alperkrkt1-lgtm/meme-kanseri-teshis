"""
Meme Kanseri Teşhis Asistanı - Streamlit arayüzü
Çalıştırma:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Meme Kanseri Teşhis Asistanı", page_icon="🔬", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model/model.joblib")


@st.cache_data
def load_examples():
    d = load_breast_cancer()
    df = pd.DataFrame(d.data, columns=d.feature_names)
    df["gercek_tani"] = ["Kötü huylu" if t == 0 else "İyi huylu" for t in d.target]
    return df


bundle = load_model()
model, features = bundle["model"], bundle["features"]
examples = load_examples()

TR = {"radius": "yarıçap", "texture": "doku", "perimeter": "çevre", "area": "alan",
      "smoothness": "pürüzsüzlük", "compactness": "kompaktlık", "concavity": "içbükeylik",
      "concave points": "içbükey nokta", "symmetry": "simetri",
      "fractal dimension": "fraktal boyut"}


def label(f):
    for en, tr in TR.items():
        if en in f:
            return f"{f}  ({tr})"
    return f


st.title("🔬 Meme Kanseri Teşhis Asistanı")
st.caption("İnce iğne aspirasyonu (FNA) görüntüsünden çıkarılan 30 hücre çekirdeği "
           "özniteliğine göre kitlenin iyi huylu / kötü huylu olma olasılığını tahmin eder. "
           "Model: L1-düzenlileştirmeli Lojistik Regresyon. "
           "⚠️ Eğitim amaçlıdır, klinik tanı aracı değildir.")

mode = st.radio("Girdi yöntemi", ["Veri setinden örnek hasta seç", "Değerleri elle gir",
                                   "CSV dosyası yükle"], horizontal=True)

inputs = None
true_label = None

if mode == "Veri setinden örnek hasta seç":
    idx = st.number_input("Örnek numarası (0-568)", 0, len(examples) - 1, 0, step=1)
    row = examples.iloc[int(idx)]
    true_label = row["gercek_tani"]
    inputs = pd.DataFrame([row[features].values], columns=features)
    with st.expander("Bu örneğin öznitelik değerleri"):
        st.dataframe(inputs.T.rename(columns={0: "değer"}), width="stretch")

elif mode == "Değerleri elle gir":
    st.write("Varsayılan değerler veri setinin medyanıdır. En etkili öznitelikler üstte.")
    vals = {}
    groups = [("Ortalama değerler (mean)", [f for f in features if f.startswith("mean")]),
              ("En kötü değerler (worst)", [f for f in features if f.startswith("worst")]),
              ("Standart hata (error)", [f for f in features if f.endswith("error")])]
    for i, (title, feats) in enumerate(groups):
        with st.expander(title, expanded=(i < 2)):
            cols = st.columns(3)
            for j, f in enumerate(feats):
                lo, hi = float(bundle["mins"][f]), float(bundle["maxs"][f])
                step = (hi - lo) / 200
                vals[f] = cols[j % 3].number_input(label(f), min_value=0.0, max_value=hi * 2,
                                                   value=float(bundle["defaults"][f]),
                                                   step=step, format="%.4f", key=f)
    inputs = pd.DataFrame([vals])[features]

else:
    st.write("30 sütunlu (sklearn öznitelik adlarıyla) bir CSV yükleyin; her satır bir hastadır.")
    up = st.file_uploader("CSV", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        missing = [f for f in features if f not in df.columns]
        if missing:
            st.error(f"Eksik sütunlar: {missing[:5]} ...")
        else:
            inputs = df[features]

if inputs is not None and st.button("Tahmin et", type="primary"):
    proba = model.predict_proba(inputs)[:, 1]
    if len(inputs) == 1:
        p = float(proba[0])
        c1, c2 = st.columns([1, 2])
        if p >= 0.5:
            c1.error(f"### Tahmin: KÖTÜ HUYLU\nOlasılık: %{p*100:.1f}")
        else:
            c1.success(f"### Tahmin: İYİ HUYLU\nKötü huylu olasılığı: %{p*100:.1f}")
        c1.progress(p, text="Kötü huylu olasılığı")
        if true_label:
            c1.info(f"Gerçek tanı (veri setinde): **{true_label}**")
        # Katkı analizi: standartlaştırılmış değer x katsayı
        scaler, clf = model.named_steps["scaler"], model.named_steps["clf"]
        z = scaler.transform(inputs)[0]
        contrib = pd.Series(z * clf.coef_[0], index=features)
        contrib = contrib[contrib.abs() > 1e-6].sort_values(key=abs, ascending=False).head(8)
        c2.write("**Tahmine en çok katkı yapan öznitelikler** (+ kötü huylu yönünde, − iyi huylu yönünde)")
        c2.bar_chart(contrib.sort_values(), horizontal=True)
    else:
        out = inputs.copy()
        out.insert(0, "kotu_huylu_olasiligi", proba.round(4))
        out.insert(0, "tahmin", ["Kötü huylu" if q >= 0.5 else "İyi huylu" for q in proba])
        st.dataframe(out, width="stretch")
        st.download_button("Sonuçları indir", out.to_csv(index=False).encode("utf-8"),
                           "tahminler.csv", "text/csv")
