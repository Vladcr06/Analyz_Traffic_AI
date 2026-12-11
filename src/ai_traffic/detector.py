import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

from . import config


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


class Detector:
    def __init__(
        self,
        model_path: str | Path = config.MODEL_PATH,
        encoder_path: str | Path = config.ENCODER_PATH,
        medians_path: str | Path | None = config.MEDIANS_PATH,
    ):
        self._model = joblib.load(model_path)
        self._model.set_params(rf__n_jobs=1)
        self._encoder = joblib.load(encoder_path)
        self.feature_names = list(self._model.feature_names_in_)
        self._medians = self._load_medians(medians_path)

    @staticmethod
    def _load_medians(path):
        if path is None:
            return None
        path = Path(path)
        if not path.exists():
            warnings.warn(
                f"{path} не найден: NaN и inf будут заменены нулями",
                stacklevel=3,
            )
            return None
        return joblib.load(path)

    def prepare_many(self, rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
        """Оставляет только колонки модели, в её порядке, без inf/NaN."""
        frame = pd.DataFrame([dict(row) for row in rows])
        frame.columns = [str(column).strip() for column in frame.columns]

        for name in self.feature_names:
            if name not in frame.columns:
                frame[name] = np.nan

        frame = frame[self.feature_names]
        frame = frame.replace([np.inf, -np.inf], np.nan)

        if self._medians is None:
            return frame.fillna(0)

        medians = self._medians.reindex(self.feature_names).fillna(0)
        return frame.fillna(medians)

    def prepare(self, row: Mapping[str, object]) -> pd.DataFrame:
        return self.prepare_many([row])

    def predict_many(self, rows: Sequence[Mapping[str, object]]) -> list[Prediction]:
        """Возвращает метку и уверенность именно в этой метке.

        Модель — multi-output классификатор: ``predict`` даёт one-hot матрицу
        ``(n, n_outputs)``, а ``predict_proba`` — список массивов ``(n, 2)``.
        Уверенность берётся из выхода, соответствующего предсказанному классу.
        """
        rows = list(rows)
        if not rows:
            return []

        frame = self.prepare_many(rows)
        encoded = np.asarray(self._model.predict(frame))
        probabilities = self._model.predict_proba(frame)
        labels = _flat_labels(self._encoder.inverse_transform(encoded), len(rows))
        confidences = _predicted_confidences(encoded, probabilities, len(rows))
        return [
            Prediction(
                label=str(labels[index]).strip(),
                confidence=float(confidences[index]),
            )
            for index in range(len(rows))
        ]

    def predict(self, row: Mapping[str, object]) -> Prediction:
        return self.predict_many([row])[0]


def _flat_labels(labels, count: int) -> list[object]:
    """Приводит выход ``inverse_transform`` к плоскому списку меток.

    ``LabelEncoder`` возвращает массив ``(n,)``, ``OneHotEncoder`` — ``(n, 1)``.
    """
    values = np.asarray(labels)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or len(values) != count:
        raise ValueError(
            f"encoder вернул форму {np.asarray(labels).shape}, "
            f"ожидалось ({count},) или ({count}, 1)"
        )
    return list(values)


def _predicted_confidences(encoded: np.ndarray, probabilities, count: int) -> np.ndarray:
    """Вероятность класса, который выбрала модель, для каждой строки.

    Для multi-output модели ``encoded`` — one-hot ``(n, n_outputs)``, а
    ``probabilities`` — список массивов по одному на выход. Для single-output
    модели ``encoded`` — индексы классов ``(n,)``, ``probabilities`` — матрица
    ``(n, n_classes)``.
    """
    if encoded.ndim == 1:
        predicted = encoded.astype(int)
    elif encoded.ndim == 2:
        predicted = np.argmax(encoded, axis=1)
    else:
        raise ValueError(f"неожиданная форма predict: {encoded.shape}")

    if len(predicted) != count:
        raise ValueError(
            f"predict вернул {len(predicted)} строк вместо {count}"
        )

    if isinstance(probabilities, (list, tuple)):
        if encoded.ndim != 2:
            raise ValueError("multi-output вероятности требуют 2D predict")
        confidences = np.empty(count, dtype=float)
        for index, output_index in enumerate(predicted):
            output = np.asarray(probabilities[output_index])
            value = output[index]
            confidences[index] = float(value[1] if np.ndim(value) else value)
        return confidences

    matrix = np.asarray(probabilities)
    if matrix.ndim != 2 or matrix.shape[0] != count:
        raise ValueError(
            f"predict_proba вернул форму {matrix.shape}, ожидалось ({count}, n_classes)"
        )
    return matrix[np.arange(count), predicted]
