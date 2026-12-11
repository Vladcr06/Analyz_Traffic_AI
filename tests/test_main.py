import ai_traffic.__main__ as main_module
from ai_traffic.__main__ import PREVIEW_LIMIT, _emit, build_parser, main
from ai_traffic.detector import Prediction


class FakeDetector:
    feature_names = ["feature"]

    def predict(self, row):
        return Prediction("BENIGN", 0.5)


class FakeReader:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_build_parser_offline_defaults():
    args = build_parser().parse_args(["offline", "capture.pcap"])

    assert args.command == "offline"
    assert args.pcap == "capture.pcap"
    assert args.out is None
    assert args.all is False
    assert args.idle_timeout == 60.0
    assert args.activity_timeout == 5_000_000


def test_build_parser_live_defaults():
    args = build_parser().parse_args(["live", "--iface", "Ethernet"])

    assert args.command == "live"
    assert args.iface == "Ethernet"
    assert args.bpf == "tcp or udp"


def test_emit_hides_benign_by_default(capsys):
    _emit(0, Prediction("BENIGN", 0.99), show_all=False)

    assert capsys.readouterr().out == ""


def test_emit_shows_attack(capsys):
    _emit(1, Prediction("DDoS", 0.97), show_all=False)

    assert "Поток 1: DDoS" in capsys.readouterr().out


def test_emit_show_all(capsys):
    _emit(2, Prediction("BENIGN", 0.99), show_all=True)

    assert "Поток 2: BENIGN" in capsys.readouterr().out


def test_build_detector(monkeypatch):
    captured = {}

    class FakeDetectorInit:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(main_module, "Detector", FakeDetectorInit)
    args = build_parser().parse_args(
        [
            "offline",
            "x.pcap",
            "--model",
            "m.pkl",
            "--encoder",
            "e.pkl",
            "--medians",
            "med.pkl",
        ]
    )

    detector = main_module._build_detector(args)

    assert isinstance(detector, FakeDetectorInit)
    assert captured == {
        "model_path": "m.pkl",
        "encoder_path": "e.pkl",
        "medians_path": "med.pkl",
    }


def test_main_dispatches_offline(monkeypatch):
    monkeypatch.setattr(main_module, "_run_offline", lambda args: 11)

    assert main(["offline", "x.pcap"]) == 11


def test_main_dispatches_live(monkeypatch):
    monkeypatch.setattr(main_module, "_run_live", lambda args: 22)

    assert main(["live"]) == 22


def test_run_offline_without_out(monkeypatch, capsys):
    monkeypatch.setattr(main_module, "_build_detector", lambda args: FakeDetector())
    monkeypatch.setattr(main_module, "read_pcap", lambda path: iter([]))
    results = [
        ({"Flow ID": "f1"}, Prediction("BENIGN", 0.9)),
        ({"Flow ID": "f2"}, Prediction("DDoS", 0.8)),
    ]
    monkeypatch.setattr(main_module, "detect_flows", lambda *a, **kw: iter(results))

    code = main(["offline", "x.pcap"])

    out = capsys.readouterr().out
    assert code == 0
    assert out.splitlines() == ["Поток 1: DDoS (уверенность: 80.00%)"]


def test_run_offline_without_out_limits_preview(monkeypatch, capsys):
    monkeypatch.setattr(main_module, "_build_detector", lambda args: FakeDetector())
    monkeypatch.setattr(main_module, "read_pcap", lambda path: iter([]))
    results = [
        ({"Flow ID": f"f{index}"}, Prediction("DDoS", 0.8))
        for index in range(8)
    ]
    monkeypatch.setattr(main_module, "detect_flows", lambda *a, **kw: iter(results))

    code = main(["offline", "x.pcap"])

    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    assert len(lines) == PREVIEW_LIMIT
    assert all(line.startswith("Поток ") for line in lines)


def test_run_offline_with_out(monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "_build_detector", lambda args: FakeDetector())
    monkeypatch.setattr(main_module, "read_pcap", lambda path: iter([]))
    results = [({"Flow ID": "f1", "feature": 1}, Prediction("BENIGN", 0.9))]
    monkeypatch.setattr(main_module, "detect_flows", lambda *a, **kw: iter(results))
    out = tmp_path / "flows.csv"

    code = main(["offline", "x.pcap", "--out", str(out)])

    text = out.read_text(encoding="utf-8")
    assert code == 0
    assert text.splitlines()[0].endswith("feature,Label")
    assert "f1" in text
    assert "BENIGN" in text


def test_run_live_without_out(monkeypatch, capsys):
    monkeypatch.setattr(main_module, "_build_detector", lambda args: FakeDetector())
    monkeypatch.setattr(main_module, "LiveReader", FakeReader)
    monkeypatch.setattr(main_module, "group_packets", lambda reader: iter([]))
    results = [({"Flow ID": "f1"}, Prediction("DDoS", 0.8))]
    monkeypatch.setattr(main_module, "detect_flows", lambda *a, **kw: iter(results))

    code = main(["live"])

    assert code == 0
    assert "Поток 0: DDoS" in capsys.readouterr().out


def test_run_live_with_out(monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "_build_detector", lambda args: FakeDetector())
    monkeypatch.setattr(main_module, "LiveReader", FakeReader)
    monkeypatch.setattr(main_module, "group_packets", lambda reader: iter([]))
    results = [({"Flow ID": "f1", "feature": 1}, Prediction("BENIGN", 0.9))]
    monkeypatch.setattr(main_module, "detect_flows", lambda *a, **kw: iter(results))
    out = tmp_path / "live.csv"

    code = main(["live", "--out", str(out)])

    assert code == 0
    assert "f1" in out.read_text(encoding="utf-8")
