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
        rows = list(rows)
        if not rows:
            return []

        frame = self.prepare_many(rows)
        encoded = self._model.predict(frame)
        probabilities = _first_output(self._model.predict_proba(frame))
        labels = self._encoder.inverse_transform(encoded)
        return [
            Prediction(
                label=str(labels[index][0]).strip(),
                confidence=float(np.max(probabilities[index])),
            )
            for index in range(len(rows))
        ]

    def predict(self, row: Mapping[str, object]) -> Prediction:
        return self.predict_many([row])[0]


def _first_output(probabilities) -> np.ndarray:
    """Приводит выход predict_proba к матрице ``(n, n_classes)``.

    Multi-output лес возвращает список массивов (по одному на выход), модель
    с одиночным выходом — один массив. Уверенность всегда считается по первому
    выходу, как в прежней реализации.
    """
    if isinstance(probabilities, (list, tuple)):
        return np.asarray(probabilities[0])
    return np.asarray(probabilities)