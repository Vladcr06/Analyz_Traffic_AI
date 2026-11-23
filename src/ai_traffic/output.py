import csv
from pathlib import Path
from typing import Mapping, Sequence

from .detector import Prediction

IDENTIFIER_COLUMNS = [
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Timestamp",
]


def format_alert(index: int, prediction: Prediction) -> str:
    return f"Поток {index}: {prediction.label} (уверенность: {prediction.confidence:.2%})"


class FlowCsvWriter:
    def __init__(self, path: str | Path, columns: Sequence[str]):
        self._path = Path(path)
        self._columns = list(columns)
        self._file = None
        self._writer = None

    def __enter__(self) -> "FlowCsvWriter":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._file,
            fieldnames=[*self._columns, "Label"],
            extrasaction="ignore",
        )
        self._writer.writeheader()
        return self

    def write(self, row: Mapping[str, object], label: str) -> None:
        record = {column: row.get(column, "") for column in self._columns}
        record["Label"] = label
        self._writer.writerow(record)

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._file is not None:
            self._file.close()
        return False