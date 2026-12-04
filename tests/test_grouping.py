from scapy.all import IP, TCP, UDP

from ai_traffic.grouping import group_packets

SESSIONS = {
    "s1": ("10.0.0.1", 1111, "10.0.0.2", 80, "TCP"),
    "s2": ("10.0.0.3", 2222, "10.0.0.4", 53, "UDP"),
    "s3": ("10.0.0.5", 3333, "10.0.0.6", 443, "TCP"),
    "s4": ("10.0.0.7", 4444, "10.0.0.8", 8080, "TCP"),
}
DATA = [
    ("s1", 1.0), ("s1", 2.0), ("s2", 3.0), ("s3", 4.0), ("s1", 5.0),
    ("s2", 7.0), ("s1", 8.0), ("s3", 9.0), ("s4", 9.5), ("s3", 10.0),
    ("s1", 11.0),
]


def make_packet(name, ts):
    src, sport, dst, dport, proto = SESSIONS[name]
    layer = TCP if proto == "TCP" else UDP
    pkt = IP(src=src, dst=dst) / layer(sport=sport, dport=dport)
    pkt.time = ts
    return pkt


def reverse_packet(pkt, ts):
    rev = pkt.copy()
    rev[IP].src, rev[IP].dst = pkt[IP].dst, pkt[IP].src
    if TCP in rev:
        rev[TCP].sport, rev[TCP].dport = pkt[TCP].dport, pkt[TCP].sport
    else:
        rev[UDP].sport, rev[UDP].dport = pkt[UDP].dport, pkt[UDP].sport
    rev.time = ts
    return rev


def test_group_packets_merges_both_directions():
    fwd = make_packet("s1", 1.0)
    bwd = reverse_packet(fwd, 2.0)

    groups = list(group_packets([fwd, bwd]))

    assert len(groups) == 1
    key, pkts = groups[0]
    assert key == ("10.0.0.1", 1111, "10.0.0.2", 80, "TCP")
    assert pkts == [fwd, bwd]


def test_group_packets_uses_first_packet_direction_as_forward():
    fwd = make_packet("s1", 1.0)
    bwd = reverse_packet(fwd, 2.0)

    groups = list(group_packets([bwd, fwd]))

    assert len(groups) == 1
    key, pkts = groups[0]
    assert key == ("10.0.0.2", 80, "10.0.0.1", 1111, "TCP")
    assert pkts == [bwd, fwd]


def test_group_packets_flushes_idle_sessions():
    packets = [make_packet(name, ts) for name, ts in DATA]
    groups = list(group_packets(packets, idle_timeout=4))
    assert [key for key, _ in groups] == [
        SESSIONS["s3"],
        SESSIONS["s1"],
        SESSIONS["s2"],
        SESSIONS["s3"],
        SESSIONS["s4"],
    ]
    assert [len(pkts) for _, pkts in groups] == [1, 5, 2, 2, 1]


def test_group_packets_flushes_on_tick(monkeypatch):
    monkeypatch.setattr("ai_traffic.grouping.time.time", lambda: 100.0)
    groups = list(group_packets([make_packet("s1", 0.0), None], idle_timeout=4))
    assert groups[0][0] == SESSIONS["s1"]
    assert groups[1] is None


def test_group_packets_flushes_long_lived_sessions(monkeypatch):
    monkeypatch.setattr("ai_traffic.grouping.config.MAX_SESSION_TIMEOUT", 10.0)
    packets = [
        make_packet("s1", 0.0),
        make_packet("s1", 5.0),
        make_packet("s1", 15.0),
    ]

    groups = list(group_packets(packets, idle_timeout=60))

    assert [len(pkts) for _, pkts in groups] == [2, 1]


def test_group_packets_flushes_at_max_session_packets(monkeypatch):
    monkeypatch.setattr("ai_traffic.grouping.config.MAX_SESSION_PACKETS", 3)
    packets = [make_packet("s1", float(ts)) for ts in range(4)]

    groups = list(group_packets(packets, idle_timeout=60))

    assert [len(pkts) for _, pkts in groups] == [3, 1]


def test_group_packets_ignores_non_tcp_udp():
    from scapy.all import ICMP

    pkt = IP(src="10.0.0.1", dst="10.0.0.2") / ICMP()
    pkt.time = 0.0
    assert list(group_packets([pkt])) == []