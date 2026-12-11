import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import unicodedata
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


# ---------------------------------------------------------
# 0. KLASÖR, DOSYA YOLLARI VE GÜVENLİ OKUMA YARDIMCILARI
# ---------------------------------------------------------
DATA_PATH = Path(r"C:\Users\LENOVO\Downloads\employee_churn.csv")
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(val: str) -> str:
    s = str(val).replace("\r", "").replace("\n", "").strip().lower()
    replacements = {
        "²": "i",
        "ı": "i",
        "İ": "i",
        "ğ": "g",
        "ü": "u",
        "ş": "s",
        "ö": "o",
        "ç": "c",
        "ý": "i",
        "þ": "s",
        "ð": "g",
    }
    for old, new in replacements.items():
        s = s.replace(old, new)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(s.split())


def load_churn_csv(path: Path) -> pd.DataFrame:
    bad_chars = ["²", "ý", "þ", "ð", "\ufffd"]
    chosen_enc = "latin1"
    for enc in ("cp1254", "cp1252", "latin1", "utf-8-sig"):
        try:
            probe = pd.read_csv(path, encoding=enc, sep=";", nrows=5)
            joined_cols = " ".join(probe.columns.astype(str))
            if probe.shape[1] >= 10 and not any(ch in joined_cols for ch in bad_chars):
                chosen_enc = enc
                break
        except UnicodeDecodeError:
            continue

    # Dosyayı noktalı virgül ayırıcıyla oku; gerekirse otomatik ayırıcıya düş
    df_loaded = pd.read_csv(path, encoding=chosen_enc, sep=";")
    if df_loaded.shape[1] < 2:
        df_loaded = pd.read_csv(path, encoding=chosen_enc, sep=None, engine="python")

    # Sütun adlarındaki satır sonu ve fazla boşlukları temizle
    df_loaded.columns = [
        " ".join(str(c).replace("\r", "").replace("\n", "").split()).strip()
        for c in df_loaded.columns
    ]

    # Metin sütunlarındaki satır sonu ve kenar boşluklarını temizle
    for col in df_loaded.select_dtypes(include=["object", "string"]).columns:
        df_loaded[col] = (
            df_loaded[col]
            .astype(str)
            .where(df_loaded[col].notna(), np.nan)
            .apply(lambda v: " ".join(v.replace("\r", "").replace("\n", "").split()).strip() if pd.notna(v) else np.nan)
        )

    print(f"CSV '{chosen_enc}' kodlaması ve ';' ayırıcı ile okundu. Boyut: {df_loaded.shape}")
    return df_loaded


df = load_churn_csv(DATA_PATH)
norm_col_map = {normalize_text(c): c for c in df.columns}


def find_col(candidates, fallback_idx=None):
    for cand in candidates:
        key = normalize_text(cand)
        if key in norm_col_map:
            return norm_col_map[key]
    if fallback_idx is not None and fallback_idx < len(df.columns):
        return df.columns[fallback_idx]
    raise KeyError(f"Sutun bulunamadi: {candidates}. Mevcut sutunlar: {df.columns.tolist()}")


col_gender = find_col(["cinsiyet"], 0)
col_age = find_col(["yas", "yaş"], 1)
col_children = find_col(["cocuksayisi", "cocuk sayisi", "çocuk sayısı"], 2)
col_marital = find_col(["medenidurum", "medeni durum"], 3)
col_edu = find_col(["egitimdurumu", "egitim durumu", "eğitim durumu"], 4)
col_city = find_col(["sehir", "şehir"], 5)
col_trend = find_col(["trend"], 6)
col_mean = find_col(["ortalama"], 7)
col_cv = find_col(["cv"], 8)
target_col = find_col(["ayrilmadurumu", "ayrilma durumu", "ayrılma durumu"], 9)

# Sayısal olması gereken sütunları güvenle sayıya çevir
for num_c in [col_age, col_children, col_trend, col_mean, col_cv, target_col]:
    df[num_c] = pd.to_numeric(df[num_c], errors="coerce")


# ---------------------------------------------------------
# 1. VERİ YÜKLEME VE KEŞİFSEL ÖZET (EDA)
# ---------------------------------------------------------
eda_lines = [
    f"Satir x Sutun: {df.shape}",
    f"Bulunan Sutun Adlari: {df.columns.tolist()}",
    "\n--- Sutun Tipleri ---",
    df.dtypes.to_string(),
    "\n--- Eksik Degerler ---",
    df.isnull().sum().to_string(),
    f"\n--- Hedef Degisken ({target_col}) Sayilari ---",
    df[target_col].value_counts(dropna=False).to_string(),
    f"\n--- Hedef Degisken ({target_col}) Oranlari ---",
    df[target_col].value_counts(normalize=True).round(4).to_string(),
    f"\n--- Egitim Durumu ({col_edu}) Degerleri ---\n{df[col_edu].dropna().unique().tolist()}",
    f"\n--- Benzersiz Sehir ({col_city}) Sayisi: {df[col_city].nunique()} ---",
    df[col_city].value_counts().to_string(),
]
eda_text = "\n".join(eda_lines)
(OUTPUT_DIR / "01_eda_summary.txt").write_text(eda_text, encoding="utf-8")
print("Adim 1 tamamlandi -> results/01_eda_summary.txt")


# ---------------------------------------------------------
# 2. ÖZELLİK MÜHENDİSLİĞİ (SATIR İÇİ ÖZGÜN ÖZELLİKLER)
# ---------------------------------------------------------
def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    eps = 1e-6

    trend_num = pd.to_numeric(d[col_trend], errors="coerce")
    mean_num = pd.to_numeric(d[col_mean], errors="coerce")
    cv_num = pd.to_numeric(d[col_cv], errors="coerce")
    children_num = pd.to_numeric(d[col_children], errors="coerce")

    # Ortalama satış hacmine göre normalize edilmiş aylık satış trendi
    d["rel_trend"] = trend_num / (mean_num.abs() + eps)

    # Negatif satış trendi ile yüksek varyasyon katsayısının (CV) birleşik risk skoru
    neg_trend_flag = (trend_num < 0).astype(float)
    d["instability_score"] = cv_num * (1.0 + neg_trend_flag)

    # Medeni durum ve çocuk sayısından türetilen aile sorumluluk göstergesi
    married_norm = d[col_marital].astype(str).apply(normalize_text)
    married_flag = married_norm.isin({"1", "evet", "true", "married", "e"}).astype(float)
    d["family_load"] = children_num + 0.5 * married_flag

    return d


df_fe = add_engineered_features(df)
df_fe.to_csv(OUTPUT_DIR / "02_engineered_features.csv", index=False, encoding="utf-8-sig")
print("Adim 2 tamamlandi -> results/02_engineered_features.csv")

X_raw = df.drop(columns=[target_col])
X_fe = df_fe.drop(columns=[target_col])
y = df[target_col].astype(int)


# ---------------------------------------------------------
# 3. SIZINTISIZ ÖN İŞLEME HATTI VE DÖNÜŞÜM ÖNİZLEMESİ
# ---------------------------------------------------------
def get_education_categories(series: pd.Series):
    canonical_order = ["ilkokul", "ortaokul", "lise", "yuksekokul", "universite"]
    unique_vals = series.dropna().astype(str).tolist()
    norm_to_orig = {}
    for v in unique_vals:
        nv = normalize_text(v)
        if nv not in norm_to_orig:
            norm_to_orig[nv] = v

    ordered = [norm_to_orig[k] for k in canonical_order if k in norm_to_orig]
    remaining = [v for v in unique_vals if v not in ordered]
    seen = set()
    final_cats = []
    for item in ordered + remaining:
        if item not in seen:
            seen.add(item)
            final_cats.append(item)
    return [final_cats]


edu_categories = get_education_categories(df[col_edu])


def build_preprocessor(num_cols):
    binary_cols = [col_gender, col_marital]
    ordinal_cols = [col_edu]
    nominal_cols = [col_city]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    binary_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
    ])

    ordinal_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ord", OrdinalEncoder(
            categories=edu_categories,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    nominal_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("bin", binary_pipe, binary_cols),
            ("ord", ordinal_pipe, ordinal_cols),
            ("nom", nominal_pipe, nominal_cols),
        ],
        remainder="drop",
    )


raw_num_cols = [col_age, col_children, col_trend, col_mean, col_cv]
fe_num_cols = raw_num_cols + ["rel_trend", "instability_score", "family_load"]

preview_prep = build_preprocessor(fe_num_cols)
X_preview_arr = preview_prep.fit_transform(X_fe)
if hasattr(X_preview_arr, "toarray"):
    X_preview_arr = X_preview_arr.toarray()
preview_df = pd.DataFrame(X_preview_arr, columns=preview_prep.get_feature_names_out())
preview_df.head(50).to_csv(OUTPUT_DIR / "03_preprocessed_preview.csv", index=False, encoding="utf-8-sig")
print("Adim 3 tamamlandi -> results/03_preprocessed_preview.csv (ilk 50 satir)")


# ---------------------------------------------------------
# 4. 5 KATLI ÇAPRAZ GEÇERLEME (HAM vs ÖZELLİK MÜHENDİSLİĞİ)
# ---------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def evaluate_models(X_data, num_cols, tag):
    preprocessor = build_preprocessor(num_cols)

    models = {
        f"LogisticRegression_{tag}": LogisticRegression(max_iter=1000, random_state=42),
        f"RandomForest_{tag}": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        f"GradientBoosting_{tag}": GradientBoostingClassifier(random_state=42),
        f"HistGradientBoosting_{tag}": HistGradientBoostingClassifier(random_state=42),
        f"SoftVotingEnsemble_{tag}": VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
                ("gb", GradientBoostingClassifier(random_state=42)),
                ("hgb", HistGradientBoostingClassifier(random_state=42)),
            ],
            voting="soft",
        ),
    }

    summary_rows = []
    fold_rows = []

    for name, clf in models.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])
        scores = cross_validate(pipe, X_data, y, cv=cv, scoring=scoring, n_jobs=-1)

        for fold_idx in range(5):
            fold_rows.append({
                "Model": name,
                "Fold": fold_idx + 1,
                "Accuracy": round(scores["test_accuracy"][fold_idx], 4),
                "Precision": round(scores["test_precision"][fold_idx], 4),
                "Recall": round(scores["test_recall"][fold_idx], 4),
                "F1": round(scores["test_f1"][fold_idx], 4),
                "ROC_AUC": round(scores["test_roc_auc"][fold_idx], 4),
            })

        summary_rows.append({
            "Model": name,
            "Accuracy_Mean": round(scores["test_accuracy"].mean(), 4),
            "Accuracy_Std": round(scores["test_accuracy"].std(), 4),
            "Precision_Mean": round(scores["test_precision"].mean(), 4),
            "Recall_Mean": round(scores["test_recall"].mean(), 4),
            "F1_Mean": round(scores["test_f1"].mean(), 4),
            "F1_Std": round(scores["test_f1"].std(), 4),
            "ROC_AUC_Mean": round(scores["test_roc_auc"].mean(), 4),
            "ROC_AUC_Std": round(scores["test_roc_auc"].std(), 4),
        })

    return pd.DataFrame(summary_rows), pd.DataFrame(fold_rows)


sum_raw, fold_raw = evaluate_models(X_raw, raw_num_cols, "Raw")
sum_fe, fold_fe = evaluate_models(X_fe, fe_num_cols, "FE")

all_folds = pd.concat([fold_raw, fold_fe], ignore_index=True)
all_summary = pd.concat([sum_raw, sum_fe], ignore_index=True)

all_folds.to_csv(OUTPUT_DIR / "04_fold_by_fold_scores.csv", index=False, encoding="utf-8-sig")
all_summary.to_csv(OUTPUT_DIR / "05_model_comparison_summary.csv", index=False, encoding="utf-8-sig")
print("Adim 4 tamamlandi -> results/04_fold_by_fold_scores.csv & 05_model_comparison_summary.csv")


# ---------------------------------------------------------
# 5. HİPERPARAMETRE OPTİMİZASYONU (5-FOLD RANDOMIZED SEARCH)
# ---------------------------------------------------------
rf_tune_pipe = Pipeline(steps=[
    ("prep", build_preprocessor(fe_num_cols)),
    ("clf", RandomForestClassifier(random_state=42, n_jobs=-1)),
])

param_distributions = {
    "clf__n_estimators": [200, 300, 500],
    "clf__max_depth": [None, 6, 10, 15, 20],
    "clf__min_samples_split": [2, 5, 10],
    "clf__min_samples_leaf": [1, 2, 4],
    "clf__max_features": ["sqrt", "log2", 0.7],
}

search = RandomizedSearchCV(
    estimator=rf_tune_pipe,
    param_distributions=param_distributions,
    n_iter=25,
    scoring="f1",
    cv=cv,
    random_state=42,
    n_jobs=-1,
)
search.fit(X_fe, y)

cv_trials = (
    pd.DataFrame(search.cv_results_)
    .sort_values(by="rank_test_score")
    [["rank_test_score", "mean_test_score", "std_test_score", "params"]]
)
cv_trials.to_csv(OUTPUT_DIR / "06_tuning_all_trials.csv", index=False, encoding="utf-8-sig")

best_scores = cross_validate(search.best_estimator_, X_fe, y, cv=cv, scoring=scoring, n_jobs=-1)
tuned_row = pd.DataFrame([{
    "Model": "RandomForest_FE_Tuned",
    "Accuracy_Mean": round(best_scores["test_accuracy"].mean(), 4),
    "Accuracy_Std": round(best_scores["test_accuracy"].std(), 4),
    "Precision_Mean": round(best_scores["test_precision"].mean(), 4),
    "Recall_Mean": round(best_scores["test_recall"].mean(), 4),
    "F1_Mean": round(best_scores["test_f1"].mean(), 4),
    "F1_Std": round(best_scores["test_f1"].std(), 4),
    "ROC_AUC_Mean": round(best_scores["test_roc_auc"].mean(), 4),
    "ROC_AUC_Std": round(best_scores["test_roc_auc"].std(), 4),
}])

final_summary = pd.concat([all_summary, tuned_row], ignore_index=True)
final_summary.to_csv(OUTPUT_DIR / "05_model_comparison_summary.csv", index=False, encoding="utf-8-sig")
print("Adim 5 tamamlandi -> results/06_tuning_all_trials.csv (ve ozet tablo guncellendi)")


# ---------------------------------------------------------
# 6. OUT-OF-FOLD TAHMİNLER, KARIŞIKLIK MATRİSİ VE ÖZELLİK ÖNEMİ
# ---------------------------------------------------------
best_model = search.best_estimator_

oof_pred = cross_val_predict(best_model, X_fe, y, cv=cv, method="predict", n_jobs=-1)
oof_prob = cross_val_predict(best_model, X_fe, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]

oof_df = df_fe.copy()
oof_df["oof_pred_class"] = oof_pred
oof_df["oof_pred_prob_churn"] = np.round(oof_prob, 4)
oof_df.to_csv(OUTPUT_DIR / "07_oof_predictions.csv", index=False, encoding="utf-8-sig")

cm = confusion_matrix(y, oof_pred)
cm_df = pd.DataFrame(
    cm,
    index=["Gercek_0_Calisiyor", "Gercek_1_Ayrilmis"],
    columns=["Tahmin_0_Calisiyor", "Tahmin_1_Ayrilmis"],
)
cm_df.to_csv(OUTPUT_DIR / "07_confusion_matrix.csv", encoding="utf-8-sig")

feature_names = best_model.named_steps["prep"].get_feature_names_out()
importances = best_model.named_steps["clf"].feature_importances_
fi_df = (
    pd.DataFrame({"Feature": feature_names, "Importance": importances})
    .sort_values(by="Importance", ascending=False)
    .reset_index(drop=True)
)
fi_df.to_csv(OUTPUT_DIR / "08_feature_importances.csv", index=False, encoding="utf-8-sig")

print("Adim 6 tamamlandi -> results/07_oof_predictions.csv, 07_confusion_matrix.csv, 08_feature_importances.csv")
print("\n" + "=" * 60)
print("OZET KARSILASTIRMA TABLOSU")
print("=" * 60)
print(final_summary.to_string(index=False))