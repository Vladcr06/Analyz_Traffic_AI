import pytest
from scapy.all import ICMP, IP, Raw, TCP, UDP

from ai_traffic.packets import get_hdr_len, get_payload_len, iat_stats, safe_div


def build(pkt, ts=0.0):
    built = IP(bytes(pkt))
    built.time = ts
    return built


def tcp_packet(payload=b"abc"):
    pkt = IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=1234, dport=80)
    if payload:
        pkt = pkt / Raw(payload)
    return build(pkt)


def udp_packet(payload=b"hello"):
    pkt = IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1234, dport=53)
    if payload:
        pkt = pkt / Raw(payload)
    return build(pkt)


def test_tcp_payload_and_header_lengths():
    pkt = tcp_packet(b"abc")
    assert get_payload_len(pkt) == 3
    assert get_hdr_len(pkt) == 40


def test_udp_payload_and_header_lengths():
    pkt = udp_packet(b"hello")
    assert get_payload_len(pkt) == 5
    assert get_hdr_len(pkt) == 28


def test_empty_payload():
    assert get_payload_len(tcp_packet(b"")) == 0
    assert get_payload_len(udp_packet(b"")) == 0


def test_non_tcp_udp_has_no_payload():
    pkt = build(IP(src="10.0.0.1", dst="10.0.0.2") / ICMP())
    assert get_payload_len(pkt) == 0


def test_iat_stats_requires_two_timestamps():
    assert iat_stats([]) == (0, 0, 0, 0, 0)
    assert iat_stats([1.0]) == (0, 0, 0, 0, 0)


def test_iat_stats_computes_microseconds():
    total, mean, std, maximum, minimum = iat_stats([0.0, 0.5, 1.5])
    assert total == pytest.approx(1_500_000)
    assert mean == pytest.approx(750_000)
    assert std == pytest.approx(250_000)
    assert maximum == pytest.approx(1_000_000)
    assert minimum == pytest.approx(500_000)


def test_safe_div():
    assert safe_div(4, 2) == 2
    assert safe_div(4, 0) == 0
    assert safe_div(0, 0) == 0
