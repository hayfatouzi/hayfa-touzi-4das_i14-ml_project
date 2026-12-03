import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)

# ==========================================
# DONNEES UTILISEES POUR LES TESTS
# ==========================================


@pytest.fixture
def sample_data():
    X = np.array(
        [
            [600, 25],
            [700, 35],
            [500, 50],
            [800, 28],
            [450, 60],
            [750, 30],
            [400, 55],
            [650, 40],
        ]
    )

    y = np.array([0, 0, 1, 0, 1, 0, 1, 1])

    return X, y


@pytest.fixture
def trained_model(sample_data):
    X, y = sample_data
    return train_model(X, y)


@pytest.fixture
def sample_csv(tmp_path):
    data = pd.DataFrame(
        {
            "RowNumber": range(1, 11),
            "CustomerId": range(1001, 1011),
            "Surname": ["Client"] * 10,
            "Geography": ["France"] * 10,
            "Gender": ["Male", "Female"] * 5,
            "CreditScore": range(600, 610),
            "Age": range(25, 35),
            "Exited": [0, 1] * 5,
        }
    )

    csv_path = tmp_path / "test_data.csv"
    data.to_csv(csv_path, index=False)

    return csv_path


# ==========================================
# 1. TESTS DE prepare_data()
# ==========================================


def test_prepare_data_normal(sample_csv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    x_train, x_test, y_train, y_test = prepare_data(sample_csv)

    assert x_train.shape == (8, 3)
    assert x_test.shape == (2, 3)
    assert len(y_train) == 8
    assert len(y_test) == 2
    assert (tmp_path / "scaler.joblib").exists()
    assert np.allclose(x_train.mean(axis=0), 0)


def test_prepare_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_data(tmp_path / "inexistant.csv")


def test_prepare_data_reuse_scaler(sample_csv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # Creation du scaler pendant l'entrainement
    x_train1, x_test1, _, _ = prepare_data(sample_csv, fit_scaler=True)

    scaler_path = tmp_path / "scaler.joblib"

    # Conservation du contenu original du scaler
    original_content = scaler_path.read_bytes()

    # Reutilisation du scaler existant
    x_train2, x_test2, _, _ = prepare_data(sample_csv, fit_scaler=False)

    # Verification des resultats
    assert np.allclose(x_train1, x_train2)
    assert np.allclose(x_test1, x_test2)

    # Verification que le scaler n'a pas ete modifie
    assert scaler_path.read_bytes() == original_content


def test_prepare_data_missing_scaler(sample_csv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError):
        prepare_data(sample_csv, fit_scaler=False)


# ==========================================
# 2. TESTS DE train_model()
# ==========================================


def test_train_model_normal(sample_data):
    X, y = sample_data

    model = train_model(X, y)

    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "classes_")
    assert model.n_estimators == 100


def test_train_model_empty_data():
    X = np.empty((0, 2))
    y = np.array([])

    with pytest.raises(ValueError):
        train_model(X, y)


# ==========================================
# 3. TESTS DE evaluate_model()
# ==========================================


def test_evaluate_model_normal(trained_model, sample_data):
    X, y = sample_data

    accuracy = evaluate_model(trained_model, X, y)

    expected = np.mean(trained_model.predict(X) == y)

    assert 0 <= accuracy <= 1
    assert accuracy == pytest.approx(expected)


def test_evaluate_model_invalid_size(trained_model, sample_data):
    X, y = sample_data

    with pytest.raises(ValueError):
        evaluate_model(trained_model, X, y[:-1])


# ==========================================
# 4. TESTS DE save_model()
# ==========================================


def test_save_model_normal(trained_model, tmp_path):
    model_path = tmp_path / "test_model.joblib"

    save_model(trained_model, model_path)

    assert model_path.exists()
    assert model_path.stat().st_size > 0


def test_save_model_invalid_path(trained_model, tmp_path):
    invalid_path = tmp_path / "inexistant" / "model.joblib"

    with pytest.raises(FileNotFoundError):
        save_model(trained_model, invalid_path)


# ==========================================
# 5. TESTS DE load_model()
# ==========================================


def test_load_model_normal(trained_model, sample_data, tmp_path):
    X, _ = sample_data

    model_path = tmp_path / "test_model.joblib"

    save_model(trained_model, model_path)

    loaded_model = load_model(model_path)

    assert isinstance(loaded_model, RandomForestClassifier)

    assert np.array_equal(
        trained_model.predict(X),
        loaded_model.predict(X),
    )


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "inexistant.joblib")


# ==========================================
# 6. TESTS DE predict()
# ==========================================


def test_predict_normal(trained_model, sample_data, tmp_path, monkeypatch):
    X, _ = sample_data

    monkeypatch.chdir(tmp_path)

    save_model(trained_model)

    predictions = predict(X)

    assert len(predictions) == len(X)

    assert np.array_equal(
        predictions,
        trained_model.predict(X),
    )


def test_predict_invalid_features(trained_model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    save_model(trained_model)

    invalid_features = np.array([[600, 25, 100]])

    with pytest.raises(ValueError):
        predict(invalid_features)
