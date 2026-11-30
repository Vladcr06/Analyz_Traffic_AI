import csv

from ai_traffic.detector import Prediction
from ai_traffic.output import IDENTIFIER_COLUMNS, FlowCsvWriter, format_alert


def test_format_alert():
    assert (
        format_alert(3, Prediction("DDoS", 0.9742))
        == "Поток 3: DDoS (уверенность: 97.42%)"
    )


def test_identifier_columns():
    assert IDENTIFIER_COLUMNS == [
        "Flow ID",
        "Src IP",
        "Src Port",
        "Dst IP",
        "Dst Port",
        "Protocol",
        "Timestamp",
    ]


def test_writer_creates_directories_and_writes_columns(tmp_path):
    path = tmp_path / "nested" / "flows.csv"

    with FlowCsvWriter(path, ["Flow ID", "Src IP"]) as writer:
        writer.write(
            {"Src IP": "10.0.0.1", "Flow ID": "f1", "extra": "ignored"}, "BENIGN"
        )
        writer.write({"Flow ID": "f2"}, "DDoS")

    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert rows == [
        {"Flow ID": "f1", "Src IP": "10.0.0.1", "Label": "BENIGN"},
        {"Flow ID": "f2", "Src IP": "", "Label": "DDoS"},
    ]


def test_writer_exit_without_enter_is_safe(tmp_path):
    writer = FlowCsvWriter(tmp_path / "flows.csv", ["a"])

    assert writer.__exit__(None, None, None) is False


def test_writer_header_order(tmp_path):
    path = tmp_path / "flows.csv"

    with FlowCsvWriter(path, ["b", "a"]) as writer:
        writer.write({"a": 1, "b": 2}, "BENIGN")

    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header == "b,a,Label"
