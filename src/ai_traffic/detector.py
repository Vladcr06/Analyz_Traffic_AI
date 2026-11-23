import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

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

    def prepare(self, row: Mapping[str, object]) -> pd.DataFrame:
        """Оставляет только колонки модели, в её порядке, без inf/NaN."""
        frame = pd.DataFrame([dict(row)])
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

    def predict(self, row: Mapping[str, object]) -> Prediction:
        frame = self.prepare(row)
        encoded = self._model.predict(frame)
        probabilities = self._model.predict_proba(frame)
        label = str(self._encoder.inverse_transform(encoded)[0][0]).strip()
        return Prediction(label=label, confidence=float(np.max(probabilities[0])))