# ISL 533 - Veri Madenciliği | Ödev-I: Çalışan İşten Ayrılma Eğilimi Sınıflandırması

Bu depo, **ISL 533 - Veri Madenciliği** dersi **Ödev-I** kapsamında perakende sektöründe görev yapan satış temsilcilerinin işten ayrılma eğilimini (`ayrilmadurumu`) tahmin etmek amacıyla geliştirilen uçtan uca, veri sızıntısız (*leakage-free*) Python sınıflandırma hattını ve deneysel çıktıları içermektedir.

---

## 1. Problem Tanımı ve Veri Seti Özeti

Çalışmada perakende sektöründeki satış temsilcilerine ait demografik bilgileri ve aylık satış performansı göstergelerini barındıran **1.187 kayıt** ve **10 nitelikten** oluşan veri seti kullanılmıştır. Veri setinde eksik gözlem bulunmamaktadır.

- **Demografik ve Kategorik Nitelikler:** `cinsiyet` (İkili), `yas` (Sayısal), `cocuksayisi` (Sayısal), `medenidurum` (İkili), `egitimdurumu` (Sıralı: İlkokul, Ortaokul, Lise, Yüksekokul, Üniversite), `sehir` (Nominal: İSTANBUL, ANKARA, İZMİR, BURSA, DİĞER)
- **Satış Performansı Nitelikleri:** `ortalama` (Aylık ortalama satış), `trend` (Satış eğilimi), `cv` (Satış varyasyon katsayısı)
- **Hedef Değişken (`ayrilmadurumu`):**
  - `1` (**Ayrılmış**): **702** gözlem (**%59.14**)
  - `0` (**Çalışıyor**): **485** gözlem (**%40.86**)

> **Not:** Ham veri seti (`employee_churn.csv`) gizlilik ve depo temizliği kuralları gereği `.gitignore` ile versiyon kontrolü dışında tutulmuştur.

---

## 2. Metodoloji ve Sızıntısız Modelleme Kurgusu

Veri sızıntısını (*data leakage*) tamamen önlemek amacıyla tüm eksik değer doldurma, ölçeklendirme ve kategorik kodlama adımları `scikit-learn` `ColumnTransformer` ve `Pipeline` mimarisi içerisine yerleştirilmiş; model değerlendirme ve hiperparametre aramaları **5 katlı katmanlı çapraz geçerleme** (`StratifiedKFold`, `n_splits=5`, `shuffle=True`, `random_state=42`) ile yürütülmüştür.

### 2.1. Veri Ön İşleme
- **Kodlama ve Metin Temizliği:** Noktalı virgül (`;`) ayırıcılı ve Türkçe karakter kodlamalı (`cp1254`) ham dosya güvenli okuma fonksiyonuyla ayrıştırılmış, sütun ve metin değerlerindeki satır sonu/boşluk karakterleri temizlenmiştir.
- **Tip Bazlı Dönüşüm (`ColumnTransformer`):**
  - *Sayısal değişkenler:* `SimpleImputer(strategy="median")` + `StandardScaler()`
  - *İkili kategorik değişkenler (`cinsiyet`, `medenidurum`):* `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(drop="if_binary", handle_unknown="ignore")`
  - *Sıralı kategorik değişken (`egitimdurumu`):* `SimpleImputer(strategy="most_frequent")` + `OrdinalEncoder` (`ilkokul` < `ortaokul` < `lise` < `yuksekokul` < `universite`)
  - *Nominal kategorik değişken (`sehir`):* `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`

### 2.2. Özellik Mühendisliği (Feature Engineering)
Alan bilgisine dayalı olarak satış performansı ve demografik yapı üzerinden üç yeni öznitelik türetilmiştir:
1. **`rel_trend`**: Ortalama satış hacmine göre normalize edilmiş aylık satış trendi (`trend / (|ortalama| + 1e-6)`).
2. **`instability_score`**: Negatif satış eğilimi ile yüksek varyasyon katsayısını (`cv`) birleştiren satış istikrarsızlık/risk skoru (`cv * (1 + I(trend < 0))`).
3. **`family_load`**: Çocuk sayısı ve medeni durumdan türetilen aile sorumluluk göstergesi (`cocuksayisi + 0.5 * evli_bayragi`).

### 2.3. Topluluk Öğrenme (Ensemble Learning) ve Hiperparametre Optimizasyonu
- **Karşılaştırılan Modeller:** Taban model olarak `LogisticRegression` ile topluluk modelleri `RandomForest`, `GradientBoosting`, `HistGradientBoosting` ve bu üç ağaç tabanlı topluluğu olasılık bazlı birleştiren `SoftVotingEnsemble` hem ham (`Raw`) hem de özellik mühendisliği uygulanmış (`FE`) veri kümelerinde değerlendirilmiştir.
- **Hiperparametre Optimizasyonu (`RandomForest_FE_Tuned`):** Özellik mühendisliği uygulanmış veri üzerinde `RandomizedSearchCV` (`n_iter=25`, `scoring="f1"`, 5-fold CV) ile ince ayar yapılmıştır. En iyi parametre kombinasyonu:
  - `n_estimators=500`, `max_depth=6`, `max_features=0.7`, `min_samples_leaf=4`, `min_samples_split=2`

---

## 3. Deneysel Bulgular (5-Fold CV)

### 3.1. Model Karşılaştırma Özeti

| Model | Accuracy (Mean ± Std) | Precision | Recall | F1-Score (Mean ± Std) | ROC-AUC (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression_Raw` | 0.6461 ± 0.0240 | 0.6750 | 0.7764 | 0.7218 ± 0.0185 | 0.7189 ± 0.0152 |
| `RandomForest_Raw` | 0.7271 ± 0.0215 | 0.7694 | 0.7708 | 0.7694 ± 0.0190 | 0.7880 ± 0.0169 |
| `GradientBoosting_Raw` | 0.7355 ± 0.0282 | 0.7761 | 0.7779 | 0.7766 ± 0.0245 | 0.7983 ± 0.0282 |
| `HistGradientBoosting_Raw` | 0.7068 ± 0.0217 | 0.7485 | 0.7622 | 0.7544 ± 0.0193 | 0.7704 ± 0.0199 |
| `SoftVotingEnsemble_Raw` | 0.7330 ± 0.0338 | 0.7761 | 0.7722 | 0.7737 ± 0.0289 | 0.7924 ± 0.0217 |
| `LogisticRegression_FE` | 0.6908 ± 0.0139 | 0.7261 | 0.7678 | 0.7461 ± 0.0084 | 0.7692 ± 0.0070 |
| `RandomForest_FE` | 0.7254 ± 0.0150 | 0.7650 | 0.7736 | 0.7689 ± 0.0155 | 0.7858 ± 0.0196 |
| `GradientBoosting_FE` | 0.7364 ± 0.0275 | 0.7732 | 0.7850 | 0.7787 ± 0.0241 | 0.8000 ± 0.0232 |
| `HistGradientBoosting_FE` | 0.7161 ± 0.0212 | 0.7580 | 0.7651 | 0.7610 ± 0.0188 | 0.7742 ± 0.0218 |
| `SoftVotingEnsemble_FE` | 0.7305 ± 0.0255 | 0.7707 | 0.7750 | 0.7726 ± 0.0230 | 0.7938 ± 0.0226 |
| **`RandomForest_FE_Tuned`** | **0.7524 ± 0.0324** | **0.7860** | **0.7993** | **0.7921 ± 0.0289** | **0.8045 ± 0.0271** |

- **Özellik Mühendisliğinin Katkısı:** Doğrusal tabanlı `LogisticRegression` modelinde türetilmiş özellikler sayesinde Accuracy `0.6461` → `0.6908`, F1 `0.7218` → `0.7461` ve ROC-AUC `0.7189` → `0.7692` seviyesine yükselmiş, aynı zamanda katlar arası standart sapma belirgin biçimde düşmüştür.
- **En İyi Model Performansı:** Hiperparametre optimizasyonu uygulanan **`RandomForest_FE_Tuned`**, tüm değerlendirme ölçütlerinde en yüksek başarıyı (`Accuracy: 0.7524 ± 0.0324`, `F1: 0.7921 ± 0.0289`, `ROC-AUC: 0.8045 ± 0.0271`) sağlamıştır.

### 3.2. Out-of-Fold Karışıklık Matrisi (`RandomForest_FE_Tuned`)

5 katlı çapraz geçerleme üzerinden üretilen out-of-fold (`cross_val_predict`) tahminlerine ait karışıklık matrisi:

| Gerçek \ Tahmin | Tahmin: 0 (Çalışıyor) | Tahmin: 1 (Ayrılmış) | Toplam |
| :--- | :---: | :---: | :---: |
| **Gerçek: 0 (Çalışıyor)** | 332 (TN) | 153 (FP) | 485 |
| **Gerçek: 1 (Ayrılmış)** | 141 (FN) | 561 (TP) | 702 |
| **Toplam** | 473 | 714 | **1.187** |

Model, işten ayrılan 702 personelin **561'ini (%79.9)** doğru tespit ederek insan kaynakları erken uyarı sistemleri açısından yüksek duyarlılık (*Recall*) ve dengeli kesinlik (*Precision: %78.6*) sunmaktadır.

### 3.3. Özellik Önem Düzeyleri (Feature Importances)

`RandomForest_FE_Tuned` modelinde karar mekanizmasını yönlendiren en etkili değişkenler satış hacmi ve satış istikrarı göstergeleri olmuştur:

| Sıra | Özellik | Önem Skoru |
| :---: | :--- | :---: |
| 1 | `num__ortalama` | 0.2876 |
| 2 | `num__rel_trend` *(Türetilmiş)* | 0.2813 |
| 3 | `num__trend` | 0.1248 |
| 4 | `num__cv` | 0.1016 |
| 5 | `num__instability_score` *(Türetilmiş)* | 0.0898 |
| 6 | `num__yas` | 0.0665 |
| 7 | `ord__egitimdurumu` | 0.0130 |
| 8 | Diğer demografik ve bölgesel öznitelikler (9 sütun toplamı) | 0.0355 |

Türetilen `rel_trend` (%28.13) ve `instability_score` (%8.98) değişkenleri tek başlarına toplam model öneminin **%37.1'ini** oluşturarak özellik mühendisliği adımının karar ağaçları üzerindeki doğrudan katkısını doğrulamıştır.

---

## 4. Literatür ile Metodolojik Karşılaştırma (Pekel Ozmen & Ozcan, 2022)

**Pekel Ozmen ve Ozcan (2022)**, aynı perakende çalışan veri seti üzerinde sayısal öznitelikleri yapay görüntü matrislerine dönüştürerek Evrişimli Sinir Ağları (CNN) ile Kümeleme ve Karar Ağaçları Topluluğu (ECDT) modelleri geliştirmiş; model başarımını tek seferlik **70:30 holdout** eğitim/test bölünmesiyle raporlamıştır.

Bu çalışmanın referans makaleden ayrışan başlıca metodolojik üstünlükleri ve farklılıkları şunlardır:
1. **Tablosal Temsil ve Yorumlanabilir Özellik Mühendisliği:** Tablosal veriyi 2 boyutlu görüntü matrisine dönüştürmenin getirebileceği bilgi kaybı ve yorumlanabilirlik güçlüğü yerine, doğrudan satış dinamiklerini yansıtan anlamlı oran ve etkileşim terimleri (`rel_trend`, `instability_score`, `family_load`) üretilmiştir.
2. **Sızıntısız Değerlendirme ve Çapraz Geçerleme Güvenilirliği:** Tek bir rastgele 70:30 bölünmesine bağlı varyans riski yerine, sızıntısız `Pipeline` içinde **5 katlı katmanlı çapraz geçerleme (`StratifiedKFold`)** uygulanmış ve tüm metrikler katlar arası standart sapmalarıyla (`± std`) birlikte raporlanmıştır.
3. **Çok Boyutlu Metrik Analizi:** Sınıf dağılımının (%59.14 / %40.86) tek başına doğruluk (*Accuracy*) metriğini yanıltma riskine karşı `Precision`, `Recall`, `F1-Score`, `ROC-AUC` ve out-of-fold karışıklık matrisi bütüncül biçimde değerlendirilmiştir.

---

## 5. Depo Yapısı ve Çalıştırma

```text
.
├── .gitignore
├── README.md
├── churn_pipeline.py
└── results/
    ├── 01_eda_summary.txt
    ├── 02_engineered_features.csv
    ├── 03_preprocessed_preview.csv
    ├── 04_fold_by_fold_scores.csv
    ├── 05_model_comparison_summary.csv
    ├── 06_tuning_all_trials.csv
    ├── 07_confusion_matrix.csv
    ├── 07_oof_predictions.csv
    └── 08_feature_importances.csv
```

### Gereksinimler ve Çalıştırma
Python 3.9+ ortamında `numpy`, `pandas` ve `scikit-learn` kütüphaneleri ile çalıştırılabilir:

```bash
pip install numpy pandas scikit-learn
python churn_pipeline.py
```

Betik çalıştırıldığında `DATA_PATH` konumundaki veri setini okur ve tüm analiz, çapraz geçerleme, hiperparametre optimizasyonu ve tahmin çıktılarını `results/` dizini altına otomatik olarak üretir.
