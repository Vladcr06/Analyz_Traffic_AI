from ai_traffic.detector import Prediction
from ai_traffic.pipeline import detect_flows


class FakeDetector:
    def __init__(self):
        self.rows = []

    def predict(self, row):
        self.rows.append(row)
        return Prediction("BENIGN", 0.9)


def test_detect_flows_yields_row_and_prediction(monkeypatch):
    calls = {}

    def fake_flow_features(key, pkts, activity_timeout):
        calls["key"] = key
        calls["pkts"] = pkts
        calls["activity_timeout"] = activity_timeout
        return {"feature": 1}

    monkeypatch.setattr("ai_traffic.pipeline.flow_features", fake_flow_features)
    detector = FakeDetector()
    flow = (("10.0.0.1", 1, "10.0.0.2", 2, "TCP"), ["pkt"])

    result = list(detect_flows([flow], detector, activity_timeout=123))

    assert result == [({"feature": 1}, Prediction("BENIGN", 0.9))]
    assert calls["key"][0] == "10.0.0.1"
    assert calls["pkts"] == ["pkt"]
    assert calls["activity_timeout"] == 123
    assert detector.rows == [{"feature": 1}]
