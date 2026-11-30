import datetime

import pytest
from scapy.all import IP, TCP, UDP, Raw

from ai_traffic.features import (
    active_idle_stats,
    calc_bulk,
    flow_features,
    payload_stats,
    subflow_count,
)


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


def udp_packet(src, sport, dst, dport, ts, payload=b""):
    pkt = IP(src=src, dst=dst) / UDP(sport=sport, dport=dport)
    if payload:
        pkt = pkt / Raw(payload)
    built = IP(bytes(pkt))
    built.time = ts
    return built


def test_payload_stats_empty():
    assert payload_stats([]) == (0, 0, 0, 0.0, 0.0)


def test_payload_stats_values():
    total, maximum, minimum, mean, std = payload_stats([1, 2, 3])

    assert (total, maximum, minimum) == (6, 3, 1)
    assert mean == pytest.approx(2.0)
    assert std == pytest.approx(0.816496580927726)


def test_calc_bulk_empty():
    assert calc_bulk([]) == (0, 0, 0, 0)


def test_calc_bulk_counts_series_of_four():
    pkts = [
        tcp_packet("10.0.0.1", 1, "10.0.0.2", 2, ts, b"x" * 10)
        for ts in (1.0, 1.1, 1.2, 1.3)
    ]

    states, packets, size, duration = calc_bulk(pkts)

    assert (states, packets, size) == (1, 4, 40)
    assert duration == pytest.approx(300_000)


def test_calc_bulk_extends_series():
    pkts = [
        tcp_packet("10.0.0.1", 1, "10.0.0.2", 2, ts, b"x" * 10)
        for ts in (1.0, 1.1, 1.2, 1.3, 1.4)
    ]

    states, packets, size, duration = calc_bulk(pkts)

    assert (states, packets, size) == (1, 5, 50)
    assert duration == pytest.approx(400_000)


def test_calc_bulk_splits_on_gap():
    pkts = [
        tcp_packet("10.0.0.1", 1, "10.0.0.2", 2, ts, b"x" * 10)
        for ts in (1.0, 1.1, 1.2, 1.3, 3.0, 3.1, 3.2, 3.3)
    ]

    states, packets, size, duration = calc_bulk(pkts)

    assert (states, packets, size) == (2, 8, 80)
    assert duration == pytest.approx(600_000)


def test_calc_bulk_accepts_other_last_bulk_ts():
    pkts = [
        tcp_packet("10.0.0.1", 1, "10.0.0.2", 2, ts, b"x" * 10)
        for ts in (1.0, 1.1, 1.2, 1.3)
    ]

    states, packets, size, _ = calc_bulk(pkts, other_last_bulk_ts=1_000_000)

    assert (states, packets, size) == (1, 4, 40)


def test_calc_bulk_uses_zero_as_missing_sentinel():
    # Известная особенность: start_helper == 0 означает «серия не начата»,
    # поэтому пакет с time == 0 не открывает bulk-серию.
    pkts = [
        tcp_packet("10.0.0.1", 1, "10.0.0.2", 2, ts, b"x" * 10)
        for ts in (0.0, 0.1, 0.2, 0.3, 0.4)
    ]

    states, packets, size, duration = calc_bulk(pkts)

    assert (states, packets, size) == (1, 4, 40)
    assert duration == pytest.approx(300_000)


def test_subflow_count_no_gaps():
    pkts = [
        tcp_packet("10.0.0.1", 1, "10.0.0.2", 2, ts)
        for ts in (0.0, 0.5, 1.0)
    ]
    assert subflow_count(pkts) == 0


def test_subflow_count_gaps():
    pkts = [
        tcp_packet("10.0.0.1", 1, "10.0.0.2", 2, ts)
        for ts in (0.0, 1.1, 2.2)
    ]
    assert subflow_count(pkts) == 2


def test_subflow_count_empty():
    assert subflow_count([]) == 0


def test_active_idle_stats_empty_and_single():
    assert active_idle_stats([], 5_000_000) == ([], [])
    assert active_idle_stats([1.0], 5_000_000) == ([], [])


def test_active_idle_stats_continuous():
    active, idle = active_idle_stats([0.0, 0.5, 1.0], 5_000_000)

    assert active == pytest.approx([1_000_000])
    assert idle == []


def test_active_idle_stats_splits_on_gap():
    active, idle = active_idle_stats([0.0, 1.0, 7.0, 8.0], 5_000_000)

    assert active == pytest.approx([1_000_000, 1_000_000])
    assert idle == pytest.approx([6_000_000])


def test_active_idle_stats_only_idle():
    active, idle = active_idle_stats([0.0, 6.0], 5_000_000)

    assert active == []
    assert idle == pytest.approx([6_000_000])


def test_flow_features_udp_flow():
    pkts = [
        udp_packet("10.0.0.1", 5353, "10.0.0.2", 53, 0.0, b"abc"),
        udp_packet("10.0.0.2", 53, "10.0.0.1", 5353, 1.0, b"de"),
    ]

    f = flow_features(("10.0.0.1", 5353, "10.0.0.2", 53, "UDP"), pkts)

    assert f["Protocol"] == "UDP"
    assert f["Total Fwd Packets"] == 1
    assert f["Total Backward Packets"] == 1
    assert f["Total Length of Fwd Packets"] == 3
    assert f["Total Length of Bwd Packets"] == 2
    assert f["Fwd Header Length"] == 28
    assert f["Bwd Header Length"] == 28
    assert f["Init_Win_bytes_forward"] == 0
    assert f["SYN Flag Count"] == 0