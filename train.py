"""
YAZ332 Dönem Projesi - Meme Kanseri Teşhisi (Wisconsin Diagnostic Breast Cancer)
Bu betik: (1) keşifsel veri analizi grafiklerini üretir, (2) aday modelleri
çapraz doğrulama ile karşılaştırır, (3) seçilen modelin hiperparametrelerini
ayarlar, (4) test setinde değerlendirir ve (5) modeli model/ klasörüne kaydeder.

Çalıştırma:  python train.py
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
FIG = "figures"
os.makedirs(FIG, exist_ok=True)
os.makedirs("model", exist_ok=True)
sns.set_theme(style="whitegrid")

# ------------------------------------------------------------------ 1. Veri
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
# sklearn'de 0 = malignant (kötü huylu), 1 = benign. Pozitif sınıf kötü huylu olsun:
y = pd.Series((data.target == 0).astype(int), name="malignant")
df = X.copy()
df["tani"] = y.map({1: "Kötü huylu (M)", 0: "İyi huylu (B)"})

stats = {
    "n_samples": int(X.shape[0]),
    "n_features": int(X.shape[1]),
    "n_missing": int(X.isna().sum().sum()),
    "n_duplicates": int(X.duplicated().sum()),
    "n_malignant": int(y.sum()),
    "n_benign": int((1 - y).sum()),
}

# ------------------------------------------------------------------ 2. EDA
# 2a. Sınıf dengesi
plt.figure(figsize=(5, 3.5))
ax = sns.countplot(x="tani", data=df, hue="tani", palette=["#4C72B0", "#C44E52"], legend=False)
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.xlabel(""); plt.ylabel("Örnek sayısı"); plt.title("Sınıf dağılımı")
plt.tight_layout(); plt.savefig(f"{FIG}/01_sinif_dagilimi.png", dpi=150); plt.close()

# 2b. Öznitelik ölçekleri (standartlaştırma gerekçesi)
plt.figure(figsize=(9, 3.8))
X.max().sort_values().plot(kind="bar", logy=True, color="#55A868")
plt.ylabel("Maksimum değer (log)"); plt.title("Özniteliklerin ölçek farkı")
plt.xticks(fontsize=6); plt.tight_layout()
plt.savefig(f"{FIG}/02_olcek_farki.png", dpi=150); plt.close()

# 2c. Seçili özniteliklerin sınıflara göre dağılımı
sel = ["mean radius", "mean texture", "mean concave points", "worst area",
       "worst concave points", "mean smoothness"]
fig, axes = plt.subplots(2, 3, figsize=(11, 6))
for a, c in zip(axes.ravel(), sel):
    sns.kdeplot(data=df, x=c, hue="tani", fill=True, common_norm=False, ax=a,
                palette=["#C44E52", "#4C72B0"])
    a.set_title(c); a.set_xlabel("")
plt.tight_layout(); plt.savefig(f"{FIG}/03_dagilimlar.png", dpi=150); plt.close()

# 2d. Korelasyon matrisi
corr = X.corr()
plt.figure(figsize=(11, 9))
sns.heatmap(corr, cmap="coolwarm", center=0, xticklabels=True, yticklabels=True,
            cbar_kws={"shrink": .7})
plt.xticks(fontsize=6); plt.yticks(fontsize=6); plt.title("Öznitelik korelasyon matrisi")
plt.tight_layout(); plt.savefig(f"{FIG}/04_korelasyon.png", dpi=150); plt.close()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).abs()
stats["n_pairs_corr_gt_0.9"] = int((upper > 0.9).sum().sum())
stats["corr_radius_perimeter"] = round(float(corr.loc["mean radius", "mean perimeter"]), 4)
stats["corr_radius_area"] = round(float(corr.loc["mean radius", "mean area"]), 4)

# 2e. Hedefle korelasyon
tcorr = X.apply(lambda c: np.corrcoef(c, y)[0, 1]).sort_values()
plt.figure(figsize=(7, 7))
tcorr.plot(kind="barh", color=["#C44E52" if v > 0 else "#4C72B0" for v in tcorr])
plt.title("Özniteliklerin hedef (kötü huylu) ile korelasyonu"); plt.yticks(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG}/05_hedef_korelasyon.png", dpi=150); plt.close()
stats["top_target_corr"] = {k: round(float(v), 3) for k, v in tcorr.sort_values(ascending=False).head(5).items()}

# 2f. PCA - doğrusal ayrılabilirlik
Xs = StandardScaler().fit_transform(X)
pca = PCA().fit(Xs)
Z = pca.transform(Xs)[:, :2]
stats["pca_var_pc1_pc2"] = [round(float(v), 4) for v in pca.explained_variance_ratio_[:2]]
stats["pca_n_for_95"] = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.95) + 1)
plt.figure(figsize=(6, 5))
for lab, col, name in [(0, "#4C72B0", "İyi huylu"), (1, "#C44E52", "Kötü huylu")]:
    plt.scatter(Z[y == lab, 0], Z[y == lab, 1], s=12, alpha=.6, c=col, label=name)
plt.xlabel(f"PC1 (%{100*pca.explained_variance_ratio_[0]:.1f})")
plt.ylabel(f"PC2 (%{100*pca.explained_variance_ratio_[1]:.1f})")
plt.title("PCA ile 2 boyutlu izdüşüm"); plt.legend(); plt.tight_layout()
plt.savefig(f"{FIG}/06_pca.png", dpi=150); plt.close()

# Doğrusal ayrılabilirlik testi: neredeyse hiç regularize edilmemiş doğrusal SVM eğitim doğruluğu
lin = SVC(kernel="linear", C=1e4).fit(Xs, y)
stats["linear_svm_train_acc_C1e4"] = round(float(lin.score(Xs, y)), 4)
lr2 = LogisticRegression().fit(Z, y)
stats["lr_on_2_pcs_train_acc"] = round(float(lr2.score(Z, y)), 4)

# Aykırı değer oranı (IQR)
q1, q3 = X.quantile(.25), X.quantile(.75)
iqr = q3 - q1
out = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).any(axis=1)
stats["rows_with_iqr_outlier"] = int(out.sum())
stats["skew_top"] = {k: round(float(v), 2) for k, v in X.skew().sort_values(ascending=False).head(4).items()}

# ------------------------------------------------------------------ 3. Bölme
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                          random_state=RANDOM_STATE)
stats["n_train"], stats["n_test"] = len(X_tr), len(X_te)

# ------------------------------------------------------------------ 4. Model karşılaştırma
def pipe(clf):
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

candidates = {
    "Lojistik Regresyon": pipe(LogisticRegression(max_iter=5000)),
    "Doğrusal SVM": pipe(SVC(kernel="linear")),
    "RBF-SVM": pipe(SVC(kernel="rbf")),
    "k-En Yakın Komşu (k=5)": pipe(KNeighborsClassifier()),
    "Gaussian Naive Bayes": pipe(GaussianNB()),
    "Karar Ağacı": pipe(DecisionTreeClassifier(random_state=RANDOM_STATE)),
    "Rastgele Orman": pipe(RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)),
    "Gradient Boosting": pipe(GradientBoostingClassifier(random_state=RANDOM_STATE)),
}
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
rows = []
for name, m in candidates.items():
    r = cross_validate(m, X_tr, y_tr, cv=cv,
                       scoring=["accuracy", "recall", "precision", "f1", "roc_auc"])
    rows.append({"Model": name,
                 "Doğruluk": r["test_accuracy"].mean(), "Doğruluk_std": r["test_accuracy"].std(),
                 "Duyarlılık": r["test_recall"].mean(), "Kesinlik": r["test_precision"].mean(),
                 "F1": r["test_f1"].mean(), "ROC-AUC": r["test_roc_auc"].mean()})
cvdf = pd.DataFrame(rows).sort_values("F1", ascending=False)
cvdf.to_csv("model/cv_karsilastirma.csv", index=False)
print(cvdf.round(4).to_string(index=False))

plt.figure(figsize=(8, 4.5))
o = cvdf.sort_values("F1")
plt.barh(o["Model"], o["F1"], xerr=None, color="#8172B2")
for i, v in enumerate(o["F1"]):
    plt.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
plt.xlim(0.85, 1.0); plt.xlabel("10-katlı CV ortalama F1 (pozitif: kötü huylu)")
plt.title("Aday modellerin karşılaştırılması"); plt.tight_layout()
plt.savefig(f"{FIG}/07_model_karsilastirma.png", dpi=150); plt.close()

# ------------------------------------------------------------------ 5. Hiperparametre ayarı (Lojistik Regresyon)
grid = GridSearchCV(
    Pipeline([("scaler", StandardScaler()),
              ("clf", LogisticRegression(max_iter=10000, solver="liblinear", random_state=RANDOM_STATE))]),
    {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
     "clf__penalty": ["l1", "l2"],
     "clf__class_weight": [None, "balanced"]},
    scoring="f1", cv=cv, n_jobs=-1)
grid.fit(X_tr, y_tr)
best = grid.best_estimator_
stats["best_params"] = {k.replace("clf__", ""): v for k, v in grid.best_params_.items()}
stats["best_cv_f1"] = round(float(grid.best_score_), 4)
print("En iyi parametreler:", grid.best_params_, "CV F1:", grid.best_score_)

# C'nin etkisi
res = pd.DataFrame(grid.cv_results_)
res["param_clf__class_weight"] = res["param_clf__class_weight"].map(lambda v: "None" if v is None or v != v else v)
plt.figure(figsize=(6.5, 4))
for (pen, cw), g in res.groupby([res.param_clf__penalty, res.param_clf__class_weight.astype(str)], dropna=False):
    g = g.sort_values("param_clf__C")
    plt.plot(g.param_clf__C.astype(float), g.mean_test_score, marker="o", label=f"{pen}, class_weight={cw}")
plt.xscale("log"); plt.xlabel("C (düzenlileştirmenin tersi)"); plt.ylabel("CV F1")
plt.title("Hiperparametre araması"); plt.legend(fontsize=7); plt.tight_layout()
plt.savefig(f"{FIG}/08_hiperparametre.png", dpi=150); plt.close()

# ------------------------------------------------------------------ 6. Test değerlendirmesi
def evaluate(m, name):
    p = m.predict(X_te); pr = m.predict_proba(X_te)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X_te)
    return {"Model": name, "Doğruluk": accuracy_score(y_te, p), "Duyarlılık": recall_score(y_te, p),
            "Kesinlik": precision_score(y_te, p), "F1": f1_score(y_te, p), "ROC-AUC": roc_auc_score(y_te, pr)}

test_rows = [evaluate(best, "Lojistik Regresyon (ayarlı) - SEÇİLEN")]
for name in ["RBF-SVM", "Rastgele Orman", "Gradient Boosting", "k-En Yakın Komşu (k=5)"]:
    test_rows.append(evaluate(candidates[name].fit(X_tr, y_tr), name))
testdf = pd.DataFrame(test_rows)
testdf.to_csv("model/test_sonuclari.csv", index=False)
print(testdf.round(4).to_string(index=False))

y_pred = best.predict(X_te)
stats["classification_report"] = classification_report(
    y_te, y_pred, target_names=["İyi huylu", "Kötü huylu"], output_dict=True)
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(y_te, y_pred, display_labels=["İyi huylu", "Kötü huylu"],
                                        cmap="Blues", ax=ax, colorbar=False)
ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title("Karışıklık matrisi (test)")
plt.tight_layout(); plt.savefig(f"{FIG}/09_karisiklik_matrisi.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(5, 4.5))
RocCurveDisplay.from_estimator(best, X_te, y_te, ax=ax, name="Lojistik Regresyon")
RocCurveDisplay.from_estimator(candidates["Rastgele Orman"], X_te, y_te, ax=ax, name="Rastgele Orman")
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_title("ROC eğrisi (test)")
plt.tight_layout(); plt.savefig(f"{FIG}/10_roc.png", dpi=150); plt.close()

# Katsayılar (yorumlanabilirlik)
coef = pd.Series(best.named_steps["clf"].coef_[0], index=X.columns)
coef = coef[coef.abs() > 1e-9].sort_values()
stats["n_nonzero_coef"] = int(len(coef))
plt.figure(figsize=(6.5, max(3, 0.28 * len(coef))))
plt.barh(coef.index, coef.values, color=["#C44E52" if v > 0 else "#4C72B0" for v in coef])
plt.title("Lojistik regresyon katsayıları (standartlaştırılmış)"); plt.xlabel("Katsayı")
plt.yticks(fontsize=7); plt.tight_layout()
plt.savefig(f"{FIG}/11_katsayilar.png", dpi=150); plt.close()

# ------------------------------------------------------------------ 7. Kaydet
joblib.dump({"model": best, "features": list(X.columns),
             "defaults": X.median().to_dict(), "mins": X.min().to_dict(),
             "maxs": X.max().to_dict()}, "model/model.joblib")
with open("model/istatistikler.json", "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2, default=str)
print(json.dumps({k: v for k, v in stats.items() if k != "classification_report"},
                 ensure_ascii=False, indent=1, default=str))
