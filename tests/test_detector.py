import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ai_traffic.detector import Detector, Prediction


class FakeModel:
    def __init__(self, feature_names):
        self.feature_names_in_ = np.array(feature_names)

    def predict(self, frame):
        return np.array([0])

    def predict_proba(self, frame):
        return np.array([[0.2, 0.8]])


class FakeEncoder:
    def inverse_transform(self, values):
        return np.array([[" DDoS "]])


def make_detector(feature_names, medians=None):
    detector = Detector.__new__(Detector)
    detector._model = FakeModel(feature_names)
    detector._encoder = FakeEncoder()
    detector.feature_names = list(feature_names)
    detector._medians = medians
    return detector


def test_init_loads_artifacts(monkeypatch, tmp_path):
    model = FakeModel(["a", "b"])
    encoder = FakeEncoder()
    medians = pd.Series({"a": 1.0, "b": 2.0})

    def fake_load(path):
        name = Path(path).name
        return {
            "model.pkl": model,
            "encoder.pkl": encoder,
            "medians.pkl": medians,
        }[name]

    monkeypatch.setattr("ai_traffic.detector.joblib.load", fake_load)
    for name in ("model.pkl", "encoder.pkl", "medians.pkl"):
        (tmp_path / name).touch()

    detector = Detector(
        model_path=tmp_path / "model.pkl",
        encoder_path=tmp_path / "encoder.pkl",
        medians_path=tmp_path / "medians.pkl",
    )

    assert detector.feature_names == ["a", "b"]
    assert detector._model is model
    assert detector._encoder is encoder
    assert detector._medians is medians


def test_load_medians_none():
    assert Detector._load_medians(None) is None


def test_load_medians_missing_warns(tmp_path):
    with pytest.warns(UserWarning, match="не найден"):
        assert Detector._load_medians(tmp_path / "missing.pkl") is None


def test_load_medians_existing(tmp_path):
    path = tmp_path / "medians.pkl"
    medians = pd.Series({"a": 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        joblib.dump(medians, path)
        loaded = Detector._load_medians(path)

    assert loaded.equals(medians)


def test_prepare_orders_columns_and_fills_medians():
    detector = make_detector(["a", "b"], medians=pd.Series({"a": 1.0, "b": 2.0}))

    frame = detector.prepare({"b": 5, "extra": 100, "a": np.inf})

    assert list(frame.columns) == ["a", "b"]
    assert frame.iloc[0]["a"] == 1.0
    assert frame.iloc[0]["b"] == 5
    assert "extra" not in frame.columns


def test_prepare_missing_column_and_no_medians_fills_zero():
    detector = make_detector(["a", "b"], medians=None)

    frame = detector.prepare({"a": np.inf})

    assert list(frame.columns) == ["a", "b"]
    assert frame.iloc[0]["a"] == 0
    assert frame.iloc[0]["b"] == 0


def test_prepare_medians_missing_feature_fills_zero():
    detector = make_detector(["a", "b"], medians=pd.Series({"a": 1.0}))

    frame = detector.prepare({"b": 3})

    assert frame.iloc[0]["a"] == 1.0
    assert frame.iloc[0]["b"] == 3


def test_prepare_strips_column_names():
    detector = make_detector(["a"], medians=None)

    frame = detector.prepare({" a ": 7})

    assert list(frame.columns) == ["a"]
    assert frame.iloc[0]["a"] == 7


def test_predict_returns_label_and_confidence():
    detector = make_detector(["a", "b"], medians=None)

    prediction = detector.predict({"a": 1, "b": 2})

    assert prediction == Prediction(label="DDoS", confidence=0.8)
