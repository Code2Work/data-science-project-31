# Data Science Project 31 — Titanic Survival Prediction (Logistic Regression)

**Modül**: ML-03 (Sınıflandırma 1) • **Süre**: 3-4 saat

## 🎯 Proje Senaryosu

Bir maritime tarih müzesi için **junior data scientist** olarak işe alındın. Müze, 1912 Titanic faciasının yolcu kayıtlarını dijitalleştirdi ve ziyaretçilere interaktif bir deneyim sunmak istiyor: ziyaretçi kendi profilini girince (yaş, cinsiyet, bilet sınıfı vb.) **hayatta kalma olasılığını** tahmin eden bir model.

Bu projede klasik Titanic veri setini kullanacaksın ama production mantığıyla:
- Veri temizleme + missing value imputation
- Kategorik feature encoding
- Logistic Regression Pipeline (Scaler + LR)
- Confusion matrix + precision/recall/F1
- **Coefficient yorumlama** (hangi feature hayatta kalmayı ne kadar etkiliyor?)
- Threshold tuning (recall'u sabit tutarak precision'ı optimize et)
- Cross-validation

Bu projede ML-03 dersinde öğrendiklerini birleştirip uygulayacaksın:
- ✅ **Logistic Regression** teorisi + uygulaması
- ✅ **Categorical encoding** (Sex, Embarked → numeric)
- ✅ **Missing value handling** (age median, embarked mode, deck Unknown)
- ✅ **Pipeline** (StandardScaler + LogisticRegression)
- ✅ **Classification metrics** (accuracy, precision, recall, F1, confusion matrix)
- ✅ **Coefficient interpretation** — en kritiği
- ✅ **Threshold tuning** (precision_recall_curve)
- ✅ **Cross-validation** (cv=5)

## 📦 Proje Kurulumu

```bash
# Fork + clone
git clone <your-fork-url>
cd data-science-project-31

# Virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate          # Windows

# Dependencies
pip install -r requirements.txt

# Auto test runner (dosya değişince çalışır)
python watch.py

# Manuel test
pytest tests/test_question.py -v
```

## 🔑 Kaizu Bağlantısı — `kaizu_config.py`

Skorunun Kaizu hesabına yazılması için **`kaizu_config.py`** dosyasını aç ve **`USER_ID`** alanını kendi user_id'nle değiştir:

```python
USER_ID = 0      # ← Kaizu profilinden alıp buraya yaz
PROJECT_ID = 711 # ← Bu projeye ait, dokunma
```

User_id'ni Kaizu profilinden bulabilirsin (Profile → Settings → User ID).

Skor göndermek için tüm testleri toplu çalıştırmalısın:

```bash
python tests/test_question.py
```

Bu komut tüm testleri çalıştırır, **passed/total oranını otomatik Kaizu'ya gönderir**. Geliştirme sırasında `pytest -v` kullanmaya devam edebilirsin (skor göndermez).

## 📊 Dataset

**Kaynak**: `seaborn.load_dataset('titanic')` (Kaggle Titanic veri setinin temizlenmiş hali)
**Boyut**: 891 satır × 15 sütun
**Target**: `survived` (0 = öldü, 1 = hayatta kaldı)
**Class dağılımı**: 549 öldü / 342 hayatta (~%38 pozitif sınıf — hafif dengesiz)

### Feature Dictionary

| Sütun         | Tip       | Açıklama                                                |
|---------------|-----------|---------------------------------------------------------|
| `survived`    | int       | Target: 0=öldü, 1=hayatta kaldı                         |
| `pclass`      | int       | Bilet sınıfı: 1 (üst), 2 (orta), 3 (alt)                |
| `sex`         | object    | Cinsiyet: 'male' / 'female'                             |
| `age`         | float     | Yaş (177 missing değer var)                             |
| `sibsp`       | int       | Gemideki kardeş + eş sayısı                             |
| `parch`       | int       | Gemideki ebeveyn + çocuk sayısı                         |
| `fare`        | float     | Bilet ücreti (£)                                        |
| `embarked`    | object    | Biniş limanı: C (Cherbourg), Q (Queenstown), S (Southampton) — 2 missing |
| `class`       | category  | pclass'ın metin hali: 'First', 'Second', 'Third'        |
| `who`         | object    | 'man', 'woman', 'child'                                 |
| `adult_male`  | bool      | Yetişkin erkek mi?                                      |
| `deck`        | category  | Güverte (A-G, 688 missing — çoğu kişide yok)            |
| `embark_town` | object    | embarked'ın uzun hali                                   |
| `alive`       | object    | survived'ın metin hali: 'yes' / 'no' (**leakage!** kullanma) |
| `alone`       | bool      | Tek başına mı yolculuk ediyor?                          |

### Örnek 3 Satır

```
   survived  pclass     sex   age  sibsp  parch     fare embarked  ...
0         0       3    male  22.0      1      0   7.2500        S
1         1       1  female  38.0      1      0  71.2833        C
2         1       3  female  26.0      0      0   7.9250        S
```

### Domain Notu

15 Nisan 1912'de RMS Titanic, Atlantik'te buzdağına çarparak battı. 2224 yolcu ve mürettebattan 1500'den fazlası hayatını kaybetti. "Kadınlar ve çocuklar önce" politikası uygulandı, üst sınıf yolcular cankurtaran botlarına daha kolay erişti. Veri setindeki en kuvvetli sinyaller: `sex` (kadın olmak hayatta kalma şansını ciddi artırır), `pclass` (üst sınıf avantajlı), `age` (çocuklar avantajlı), `fare` (yüksek ücret = üst sınıf = avantaj).

Bu veri klasik bir ML problemidir çünkü:
- Küçük (891 satır → hızlı iterate)
- Hem numerik hem kategorik feature içerir
- Missing value problemi gerçek (age, deck)
- Class biraz dengesiz (38% pozitif)
- Domain yorumlanabilir (coefficient'lar mantıklı çıkıyor)

### Preprocessing İpuçları

- `age` → median ile doldur (177 missing)
- `embarked` → mode ile doldur (2 missing)
- `deck` → 'Unknown' string'iyle doldur (çok missing — feature olarak kullanmazsan da df'i copy ile koru)
- `sex` → male=0, female=1 (manuel map)
- `embarked` → one-hot (drop_first=True ile multicollinearity'den kaçın)
- **`alive`, `class`, `who`, `adult_male`, `deck`, `embark_town`, `alone` → KULLANMA** (ya leakage ya redundant)

## 📋 Görevler (`tasks/task_manager.py`)

`task_manager.py` dosyasındaki fonksiyonları sırayla doldur. Her task altta testler pass olana kadar düzenlenmeli.

1. **`load_titanic_data()`** — seaborn'dan Titanic yükle
2. **`explore_data(df)`** — shape, missing, class distribution, survival rate
3. **`handle_missing(df)`** — age/embarked/deck imputation (copy üzerinden)
4. **`select_features(df)`** — 7 feature seç (X, y dön)
5. **`encode_categoricals(X)`** — sex map + embarked one-hot
6. **`split_data(X, y)`** — 80/20, stratify, random_state=42
7. **`build_pipeline()`** — StandardScaler + LogisticRegression
8. **`train_model(pipeline, X_train, y_train)`** — fit
9. **`evaluate_model(pipeline, X_test, y_test)`** — 5 metrik dön
10. **`get_coefficients(pipeline, feature_names)`** — coef'ları abs sort
11. **`predict_passenger(pipeline, passenger_dict)`** — yeni yolcu için tahmin + olasılık
12. **`find_threshold_for_recall(...)`** — recall=0.85'i sağlayan threshold
13. **`evaluate_at_threshold(...)`** — custom threshold ile re-evaluate
14. **`cross_validate_model(...)`** — 5-fold CV
15. **`run_pipeline()`** — tüm akış uçtan uca

## 🎓 Öğrenme Hedefleri

Bu projeyi bitirdiğinde:
- [x] Logistic Regression'ın sigmoid ve linear part'ını anlayacaksın
- [x] Categorical encoding'in (ordinal vs one-hot) farkını bileceksin
- [x] Missing value strategilerini (median, mode, constant) uygulayacaksın
- [x] Pipeline ile preprocessing + model'i birleştireceksin
- [x] Confusion matrix'i okuyabilecek, precision/recall/F1 yorumlayabileceksin
- [x] Coefficient'lara bakarak hangi feature'ın ne kadar etkili olduğunu anlayacaksın
- [x] Threshold tuning ile recall/precision trade-off'unu yöneteceksin
- [x] Cross-validation ile modelin variance'ını ölçeceksin

## 🧪 Testler

Test dosyası: `tests/test_question.py` (17+ test)

Tümü pass olmalı:
- Veri yükleme + shape (891, 15)
- explore_data → survival_rate ≈ 0.38
- handle_missing → age/embarked NaN kalmasın
- encode_categoricals → sex 0/1, embarked one-hot
- split_data → stratify
- Pipeline tipi doğru
- evaluate_model → accuracy > 0.75
- get_coefficients → abs sort
- predict_passenger → 0/1 ve probability
- find_threshold_for_recall → recall ≥ 0.85
- cross_validate_model → 5 fold
- run_pipeline → test_accuracy > 0.75

## 📊 Beklenen Sonuçlar

```
Train: 712 örnek, Test: 179 örnek (stratify ile)
Test accuracy: ~%78-82
CV mean accuracy: ~%78-81
Top feature: sex (kadın olmak +çok büyük katsayı)
2. sırada: pclass (negatif — 3. sınıf dezavantajlı)
3. sırada: age (negatif — yaşlı dezavantajlı)
```

## 💡 İpuçları

- LR mesafe tabanlı değil ama scaling yine de coefficient yorumlamayı kolaylaştırır
- `pd.get_dummies(X, columns=['embarked'], drop_first=True)` → 2 kolon üretir
- Missing handling'i `df.copy()` üzerinde yap, orijinali bozma
- `random_state=42` her yerde sabit
- `LogisticRegression(max_iter=1000)` — default 100, convergence için artır

## 🚫 Dikkat

- `tests/test_question.py` dosyasını **değiştirme**
- `random_state=42` değerini değiştirme (testler fail olur)
- `_solution/` klasörü yok (DB'de saklanır, dersin haftası geçince açılır)
- Dokunabileceğin **2 dosya**: `tasks/task_manager.py` (kodu yaz) + `kaizu_config.py` (sadece USER_ID)
- `alive` kolonunu kullanma — direkt target'in metin hali = leakage
