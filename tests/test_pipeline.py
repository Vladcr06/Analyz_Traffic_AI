from ai_traffic.detector import Prediction
from ai_traffic.pipeline import detect_flows


class FakeDetector:
    def __init__(self):
        self.rows = []
        self.batches = []

    def predict_many(self, rows):
        rows = list(rows)
        self.batches.append(rows)
        self.rows.extend(rows)
        return [
            Prediction(f"label-{row['feature']}", 0.9)
            for row in rows
        ]

    def predict(self, row):
        return self.predict_many([row])[0]


def fake_flow_features(key, pkts, activity_timeout):
    return {"feature": key[1]}


def make_flows(count):
    return [
        (("10.0.0.1", index, "10.0.0.2", 2, "TCP"), ["pkt"])
        for index in range(count)
    ]


def test_detect_flows_yields_row_and_prediction(monkeypatch):
    calls = {}

    def record_flow_features(key, pkts, activity_timeout):
        calls["key"] = key
        calls["pkts"] = pkts
        calls["activity_timeout"] = activity_timeout
        return {"feature": 1}

    monkeypatch.setattr("ai_traffic.pipeline.flow_features", record_flow_features)
    detector = FakeDetector()
    flow = (("10.0.0.1", 1, "10.0.0.2", 2, "TCP"), ["pkt"])

    result = list(detect_flows([flow], detector, activity_timeout=123))

    assert result == [({"feature": 1}, Prediction("label-1", 0.9))]
    assert calls["key"][0] == "10.0.0.1"
    assert calls["pkts"] == ["pkt"]
    assert calls["activity_timeout"] == 123
    assert detector.rows == [{"feature": 1}]


def test_detect_flows_predicts_in_batches_and_keeps_order(monkeypatch):
    monkeypatch.setattr("ai_traffic.pipeline.flow_features", fake_flow_features)
    detector = FakeDetector()

    result = list(detect_flows(make_flows(5), detector, batch_size=2))

    assert [prediction.label for _, prediction in result] == [
        f"label-{index}" for index in range(5)
    ]
    assert [len(batch) for batch in detector.batches] == [2, 2, 1]


def test_detect_flows_flushes_partial_batch_at_end(monkeypatch):
    monkeypatch.setattr("ai_traffic.pipeline.flow_features", fake_flow_features)
    detector = FakeDetector()

    result = list(detect_flows(make_flows(3), detector, batch_size=10))

    assert len(result) == 3
    assert [len(batch) for batch in detector.batches] == [3]


def test_detect_flows_empty_input_does_not_call_detector():
    detector = FakeDetector()

    assert list(detect_flows([], detector)) == []
    assert detector.batches == []


def test_detect_flows_batch_size_one_predicts_each_flow(monkeypatch):
    monkeypatch.setattr("ai_traffic.pipeline.flow_features", fake_flow_features)
    detector = FakeDetector()

    result = list(detect_flows(make_flows(3), detector, batch_size=1))

    assert [prediction.label for _, prediction in result] == [
        "label-0",
        "label-1",
        "label-2",
    ]
    assert [len(batch) for batch in detector.batches] == [1, 1, 1]


def test_detect_flows_flushes_when_interval_elapsed(monkeypatch):
    current = {"time": 0.0}

    def advancing_flow_features(key, pkts, activity_timeout):
        current["time"] += 0.6
        return {"feature": key[1]}

    monkeypatch.setattr("ai_traffic.pipeline.flow_features", advancing_flow_features)
    detector = FakeDetector()

    result = list(
        detect_flows(
            make_flows(2),
            detector,
            batch_size=10,
            flush_interval=0.5,
            clock=lambda: current["time"],
        )
    )

    assert [prediction.label for _, prediction in result] == [
        "label-0",
        "label-1",
    ]
    assert [len(batch) for batch in detector.batches] == [1, 1]


def test_detect_flows_flushes_on_tick(monkeypatch):
    monkeypatch.setattr("ai_traffic.pipeline.flow_features", fake_flow_features)
    detector = FakeDetector()
    first, second = make_flows(2)

    result = list(
        detect_flows(
            [first, None, second],
            detector,
            batch_size=10,
            flush_interval=10_000.0,
        )
    )

    assert [prediction.label for _, prediction in result] == [
        "label-0",
        "label-1",
    ]
    assert [len(batch) for batch in detector.batches] == [1, 1]
