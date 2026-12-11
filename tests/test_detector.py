import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ai_traffic.detector import Detector, Prediction


class FakeModel:
    """Повторяет форму реального артефакта: 15 one-hot выходов."""

    def __init__(self, feature_names):
        self.feature_names_in_ = np.array(feature_names)
        self.params = {}
        self.batch_sizes = []

    def set_params(self, **params):
        self.params.update(params)
        return self

    def predict(self, frame):
        self.batch_sizes.append(len(frame))
        first = frame[self.feature_names_in_[0]].to_numpy(dtype=float)
        encoded = np.zeros((len(frame), 15), dtype=int)
        encoded[np.arange(len(frame)), first.astype(int) % 15] = 1
        return encoded

    def predict_proba(self, frame):
        self.batch_sizes.append(len(frame))
        first = frame[self.feature_names_in_[0]].to_numpy(dtype=float)
        confidence = 0.5 + (first % 10) / 20.0
        return [np.column_stack([1 - confidence, confidence]) for _ in range(15)]


class FakeEncoder:
    def inverse_transform(self, values):
        values = np.asarray(values)
        return np.array([[f"class_{int(np.argmax(row))}"] for row in values])


class FlatEncoder:
    """Эмуляция LabelEncoder: метки возвращаются плоским массивом."""

    def inverse_transform(self, values):
        values = np.asarray(values)
        if values.ndim == 2:
            values = np.argmax(values, axis=1)
        return np.array([f"class_{int(value)}" for value in values])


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
    assert model.params == {"rf__n_jobs": 1}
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

    assert prediction == Prediction(label="class_1", confidence=0.55)


def test_predict_many_matches_predict_per_row():
    detector = make_detector(["a", "b"], medians=None)
    rows = [
        {"a": 1, "b": 0},
        {"a": 3, "b": 1},
        {"a": 7, "b": 2},
    ]

    batch = detector.predict_many(rows)

    assert batch == [detector.predict(row) for row in rows]
    assert detector._model.batch_sizes[:2] == [3, 3]


def test_predict_many_empty_returns_empty_list():
    detector = make_detector(["a"], medians=None)

    assert detector.predict_many([]) == []
    assert detector._model.batch_sizes == []


def test_predict_many_accepts_single_probability_output():
    detector = make_detector(["a", "b"], medians=None)
    detector._model.predict = lambda frame: np.ones(len(frame), dtype=int)
    detector._model.predict_proba = lambda frame: np.tile(
        [0.2, 0.8], (len(frame), 1)
    )
    detector._encoder = FlatEncoder()

    predictions = detector.predict_many([{"a": 1}, {"a": 2}])

    assert [(item.label, item.confidence) for item in predictions] == [
        ("class_1", 0.8),
        ("class_1", 0.8),
    ]


def test_predict_many_confidence_uses_predicted_output():
    detector = make_detector(["a"], medians=None)

    class ConflictingModel(FakeModel):
        def predict_proba(self, frame):
            size = len(frame)
            first = np.tile([0.2, 0.8], (size, 1))
            other = np.tile([0.9, 0.1], (size, 1))
            return [first] + [other] * 14

    detector._model = ConflictingModel(["a"])

    predictions = detector.predict_many([{"a": 1}])

    # a=1 -> предсказан выход 1; вероятность именно класса 1 равна 0.1,
    # а не 0.8/0.9 из первого выхода.
    assert predictions[0].label == "class_1"
    assert predictions[0].confidence == 0.1


def test_predict_many_confidence_is_not_max_of_output():
    detector = make_detector(["a"], medians=None)

    class LowProbabilityModel(FakeModel):
        def predict_proba(self, frame):
            size = len(frame)
            outputs = [np.tile([0.1, 0.9], (size, 1)) for _ in range(15)]
            outputs[3] = np.tile([0.95, 0.05], (size, 1))
            return outputs

    detector._model = LowProbabilityModel(["a"])

    prediction = detector.predict({"a": 3})

    assert prediction.label == "class_3"
    assert prediction.confidence == 0.05


def test_predict_many_supports_flat_label_encoder():
    detector = make_detector(["a"], medians=None)
    detector._encoder = FlatEncoder()

    assert detector.predict({"a": 3}).label == "class_3"


def test_predict_many_rejects_bad_encoder_shape():
    detector = make_detector(["a"], medians=None)

    class BadEncoder:
        def inverse_transform(self, values):
            return np.zeros((1, 2), dtype=object)

    detector._encoder = BadEncoder()

    with pytest.raises(ValueError, match="encoder вернул форму"):
        detector.predict_many([{"a": 1}, {"a": 2}])


def test_predict_many_rejects_predict_length_mismatch():
    detector = make_detector(["a"], medians=None)
    detector._model.predict = lambda frame: np.array([[0, 1] + [0] * 13])
    detector._model.predict_proba = lambda frame: [
        np.tile([0.2, 0.8], (1, 1))
    ] * 15

    class TwoLabelsEncoder:
        def inverse_transform(self, values):
            return np.array([["class_0"], ["class_1"]])

    detector._encoder = TwoLabelsEncoder()

    with pytest.raises(ValueError, match="predict вернул 1 строк"):
        detector.predict_many([{"a": 1}, {"a": 2}])


def test_predict_many_rejects_3d_predict():
    detector = make_detector(["a"], medians=None)
    detector._model.predict = lambda frame: np.zeros((len(frame), 2, 2))

    with pytest.raises(ValueError, match="неожиданная форма predict"):
        detector.predict_many([{"a": 1}])


def test_predict_many_rejects_multioutput_proba_for_single_output():
    detector = make_detector(["a"], medians=None)
    detector._model.predict = lambda frame: np.ones(len(frame), dtype=int)
    detector._model.predict_proba = lambda frame: [
        np.tile([0.2, 0.8], (len(frame), 1))
    ]

    with pytest.raises(ValueError, match="multi-output"):
        detector.predict_many([{"a": 1}])


def test_predict_many_rejects_bad_proba_shape():
    detector = make_detector(["a"], medians=None)
    detector._model.predict = lambda frame: np.ones(len(frame), dtype=int)
    detector._model.predict_proba = lambda frame: np.zeros((len(frame), 2, 2))

    with pytest.raises(ValueError, match="predict_proba вернул форму"):
        detector.predict_many([{"a": 1}])
