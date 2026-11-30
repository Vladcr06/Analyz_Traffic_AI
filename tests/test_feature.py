import datetime

import pytest
from scapy.all import IP, TCP, Raw

from ai_traffic.features import flow_features


def tcp_packet(src, sport, dst, dport, ts, payload=b"", flags="A"):
    pkt = IP(src=src, dst=dst) / TCP(sport=sport, dport=dport, flags=flags)
    if payload:
        pkt = pkt / Raw(payload)
    built = IP(bytes(pkt))
    built.time = ts
    return built


KEY = ("10.0.0.1", 1234, "10.0.0.2", 80, "TCP")


def test_flow_features_simple_tcp_flow():
    pkts = [
        tcp_packet(*KEY[:2], *KEY[2:4], 0.0, flags="S"),
        tcp_packet(*KEY[:2], *KEY[2:4], 0.5, b"a" * 10, flags="PA"),
        tcp_packet("10.0.0.2", 80, "10.0.0.1", 1234, 1.0, b"b" * 5),
    ]
    f = flow_features(KEY, pkts)

    assert f["Flow ID"] == "10.0.0.1-1234-10.0.0.2-80-TCP"
    assert f["Protocol"] == "TCP"
    assert isinstance(f["Timestamp"], datetime.datetime)
    assert f["Total Fwd Packets"] == 2
    assert f["Total Backward Packets"] == 1
    assert f["Total Length of Fwd Packets"] == 10
    assert f["Total Length of Bwd Packets"] == 5
    assert f["Fwd Packet Length Max"] == 10
    assert f["Fwd Packet Length Min"] == 0
    assert f["Fwd Packet Length Mean"] == pytest.approx(5.0)
    assert f["Fwd Packet Length Std"] == pytest.approx(5.0)
    assert f["Flow Duration"] == 1_000_000
    assert f["Flow Bytes/s"] == pytest.approx(15.0)
    assert f["Flow Packets/s"] == pytest.approx(3.0)
    assert f["Min Packet Length"] == 0
    assert f["Max Packet Length"] == 10
    assert f["Packet Length Variance"] == pytest.approx(50 / 3)
    assert f["SYN Flag Count"] == 1
    assert f["ACK Flag Count"] == 2
    assert f["PSH Flag Count"] == 1
    assert f["Fwd Header Length"] == 80
    assert f["Bwd Header Length"] == 40
    assert f["Fwd Header Length.1"] == 80
    assert f["act_data_pkt_fwd"] == 1
    assert f["min_seg_size_forward"] == 40
    assert f["Down/Up Ratio"] == pytest.approx(0.5)
    assert f["Average Packet Size"] == pytest.approx(5.0)
    assert f["Active Mean"] == pytest.approx(1_000_000)
    assert f["Idle Mean"] == 0


def test_flow_features_single_syn_does_not_crash():
    f = flow_features(KEY, [tcp_packet(*KEY[:2], *KEY[2:4], 0.0, flags="S")])
    assert f["Fwd Packet Length Max"] == 0
    assert f["Max Packet Length"] == 0
    assert f["Flow Bytes/s"] == 0