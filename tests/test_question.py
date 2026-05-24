import pytest
import sys
import os
import numpy as np
import pandas as pd
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tasks.task_manager import (
    load_titanic_data, explore_data, handle_missing, select_features,
    encode_categoricals, split_data, build_pipeline, train_model,
    evaluate_model, get_coefficients, predict_passenger,
    find_threshold_for_recall, evaluate_at_threshold, cross_validate_model,
    run_pipeline,
)


# ──────────────────────────────────────────────────────
# Fixture helpers
# ──────────────────────────────────────────────────────
def _prepare_xy():
    """Test'ler için ortak preprocessing — load → clean → select → encode."""
    data = load_titanic_data()
    df = handle_missing(data['df'])
    X, y = select_features(df)
    X = encode_categoricals(X)
    return X, y


def _prepare_trained():
    """Eğitilmiş pipeline + test seti."""
    X, y = _prepare_xy()
    X_train, X_test, y_train, y_test = split_data(X, y)
    pipe = build_pipeline()
    pipe = train_model(pipe, X_train, y_train)
    return pipe, X_train, X_test, y_train, y_test


# 1. load_titanic_data
def test_load_titanic_returns_dict():
    data = load_titanic_data()
    assert isinstance(data, dict)
    assert 'df' in data
    assert 'target_col' in data
    assert data['target_col'] == 'survived'


def test_load_titanic_shape():
    data = load_titanic_data()
    assert data['df'].shape == (891, 15)


# 2. explore_data
def test_explore_data_structure():
    data = load_titanic_data()
    result = explore_data(data['df'])
    assert set(result.keys()) == {'shape', 'missing', 'class_distribution', 'survival_rate'}
    assert result['shape'] == (891, 15)


def test_explore_data_survival_rate():
    data = load_titanic_data()
    result = explore_data(data['df'])
    # 342/891 ≈ 0.3838
    assert 0.35 < result['survival_rate'] < 0.42
    assert result['class_distribution'][0] == 549
    assert result['class_distribution'][1] == 342


# 3. handle_missing
def test_handle_missing_no_nan_in_age_embarked():
    data = load_titanic_data()
    cleaned = handle_missing(data['df'])
    assert cleaned['age'].isnull().sum() == 0
    assert cleaned['embarked'].isnull().sum() == 0


def test_handle_missing_does_not_mutate_original():
    data = load_titanic_data()
    original_age_nan = data['df']['age'].isnull().sum()
    _ = handle_missing(data['df'])
    assert data['df']['age'].isnull().sum() == original_age_nan


# 4. select_features
def test_select_features_columns():
    data = load_titanic_data()
    df = handle_missing(data['df'])
    X, y = select_features(df)
    expected = {'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked'}
    assert set(X.columns) == expected
    assert len(y) == len(X)


# 5. encode_categoricals
def test_encode_categoricals_sex_numeric():
    data = load_titanic_data()
    df = handle_missing(data['df'])
    X, _ = select_features(df)
    X_enc = encode_categoricals(X)
    # sex artık 0/1 olmalı
    assert set(X_enc['sex'].unique()).issubset({0, 1})


def test_encode_categoricals_embarked_onehot():
    data = load_titanic_data()
    df = handle_missing(data['df'])
    X, _ = select_features(df)
    X_enc = encode_categoricals(X)
    # 'embarked' kolonu kalmamalı; embarked_Q ve embarked_S olmalı (drop_first=True)
    assert 'embarked' not in X_enc.columns
    embarked_cols = [c for c in X_enc.columns if c.startswith('embarked_')]
    assert len(embarked_cols) == 2


# 6. split_data
def test_split_data_sizes():
    X, y = _prepare_xy()
    X_train, X_test, y_train, y_test = split_data(X, y)
    assert X_train.shape[0] == 712  # 891 * 0.8 ≈ 712
    assert X_test.shape[0] == 179


def test_split_data_stratified():
    X, y = _prepare_xy()
    _, _, y_train, y_test = split_data(X, y)
    # Train ve test'te pozitif sınıf oranı yakın olmalı
    train_rate = y_train.mean()
    test_rate = y_test.mean()
    assert abs(train_rate - test_rate) < 0.02


# 7. build_pipeline
def test_build_pipeline_steps():
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    pipe = build_pipeline()
    assert isinstance(pipe, Pipeline)
    assert isinstance(pipe.named_steps['scaler'], StandardScaler)
    assert isinstance(pipe.named_steps['lr'], LogisticRegression)


# 8. train_model + 9. evaluate_model
def test_evaluate_model_metrics():
    pipe, _, X_test, _, y_test = _prepare_trained()
    result = evaluate_model(pipe, X_test, y_test)
    assert set(result.keys()) == {'accuracy', 'precision', 'recall', 'f1', 'confusion_matrix'}
    assert 0 <= result['accuracy'] <= 1
    assert result['confusion_matrix'].shape == (2, 2)


def test_evaluate_model_accuracy_threshold():
    pipe, _, X_test, _, y_test = _prepare_trained()
    result = evaluate_model(pipe, X_test, y_test)
    assert result['accuracy'] > 0.75  # LR + bu feature'larla 78-82 bekleniyor


# 10. get_coefficients
def test_get_coefficients_sorted_by_abs():
    pipe, X_train, _, _, _ = _prepare_trained()
    coefs = get_coefficients(pipe, list(X_train.columns))
    assert len(coefs) == X_train.shape[1]
    abs_values = [abs(c[1]) for c in coefs]
    # azalan sıra
    assert abs_values == sorted(abs_values, reverse=True)


def test_get_coefficients_sex_is_top():
    # Titanic'te en önemli feature: sex (kadın olmak çok büyük avantaj)
    pipe, X_train, _, _, _ = _prepare_trained()
    coefs = get_coefficients(pipe, list(X_train.columns))
    assert coefs[0][0] == 'sex'


# 11. predict_passenger
def test_predict_passenger_structure():
    pipe, X_train, _, _, _ = _prepare_trained()
    sample = {col: 0 for col in X_train.columns}
    sample.update({'pclass': 1, 'sex': 1, 'age': 30, 'fare': 100})
    result = predict_passenger(pipe, sample)
    assert set(result.keys()) == {'predicted', 'probability'}
    assert result['predicted'] in (0, 1)
    assert 0 <= result['probability'] <= 1


def test_predict_passenger_female_first_class_survives():
    # 1. sınıf kadın → çok yüksek hayatta kalma olasılığı
    pipe, X_train, _, _, _ = _prepare_trained()
    sample = {col: 0 for col in X_train.columns}
    sample.update({'pclass': 1, 'sex': 1, 'age': 30.0, 'sibsp': 0, 'parch': 0, 'fare': 100.0})
    result = predict_passenger(pipe, sample)
    assert result['predicted'] == 1
    assert result['probability'] > 0.7


# 12. find_threshold_for_recall
def test_find_threshold_for_recall():
    pipe, _, X_test, _, y_test = _prepare_trained()
    result = find_threshold_for_recall(pipe, X_test, y_test, target_recall=0.85)
    assert set(result.keys()) == {'threshold', 'recall_achieved', 'precision_at_threshold'}
    assert result['recall_achieved'] >= 0.85
    assert 0 <= result['threshold'] <= 1


# 13. evaluate_at_threshold
def test_evaluate_at_threshold_low_threshold_higher_recall():
    pipe, _, X_test, _, y_test = _prepare_trained()
    default_res = evaluate_model(pipe, X_test, y_test)
    low_thresh_res = evaluate_at_threshold(pipe, X_test, y_test, threshold=0.3)
    # threshold düşürünce recall artar (genelde)
    assert low_thresh_res['recall'] >= default_res['recall']


# 14. cross_validate_model
def test_cross_validate_model():
    X, y = _prepare_xy()
    pipe = build_pipeline()
    result = cross_validate_model(pipe, X, y, cv=5)
    assert set(result.keys()) == {'mean_accuracy', 'std_accuracy', 'scores'}
    assert len(result['scores']) == 5
    assert 0.7 < result['mean_accuracy'] < 0.9


# 15. run_pipeline
def test_run_pipeline_full():
    result = run_pipeline()
    expected_keys = {'test_accuracy', 'test_f1', 'cv_mean_accuracy',
                     'top_3_features', 'sample_prediction'}
    assert set(result.keys()) == expected_keys
    assert result['test_accuracy'] > 0.75
    assert len(result['top_3_features']) == 3
    assert 'predicted' in result['sample_prediction']


# ──────────────────────────────────────────────────────
# Kaizu skor gönderimi — bu kısma DOKUNMA
# ──────────────────────────────────────────────────────

import requests


def _send_score(user_score):
    """Kaizu API'sine skor gönder. user_id ve project_id kaizu_config'ten gelir."""
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    try:
        from kaizu_config import USER_ID, PROJECT_ID
    except ImportError:
        print("⚠️  kaizu_config.py bulunamadı — skor gönderilmeyecek.")
        return

    if USER_ID == 0:
        print("⚠️  kaizu_config.py'de USER_ID=0 — kendi ID'ni yazmadın, skor gönderilmeyecek.")
        return

    url = "https://kaizu-api-8cd10af40cb3.herokuapp.com/projectLog"
    payload = {
        "user_id": USER_ID,
        "project_id": PROJECT_ID,
        "user_score": user_score,
        "is_auto": True,
    }
    try:
        r = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=10)
        if r.status_code in (200, 201):
            print(f"✅ Skor gönderildi: {user_score}")
        else:
            print(f"⚠️  Skor gönderilemedi (HTTP {r.status_code})")
    except Exception as e:
        print(f"⚠️  Skor gönderilirken hata: {e}")


class _ResultCollector:
    def __init__(self):
        self.passed = 0
        self.failed = 0

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed += 1


def run_tests():
    """Tüm testleri çalıştır + skoru Kaizu'ya gönder."""
    collector = _ResultCollector()
    pytest.main([os.path.dirname(__file__), "-q"], plugins=[collector])
    total = collector.passed + collector.failed
    if total == 0:
        print("Hiç test çalışmadı.")
        return
    user_score = round((collector.passed / total) * 100, 2)
    print(f"\n📊 Toplam başarılı : {collector.passed}/{total}")
    print(f"📊 Skor            : {user_score}")
    _send_score(user_score)


if __name__ == "__main__":
    run_tests()
