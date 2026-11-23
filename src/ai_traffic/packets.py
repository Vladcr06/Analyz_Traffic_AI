from typing import Sequence

import numpy as np
from scapy.all import IP, TCP, UDP
from scapy.packet import Packet

FlowKey = tuple[str, int, str, int, str]


def get_payload_len(pkt: Packet) -> int:
    if TCP in pkt:
        return max(0, len(pkt[IP]) - pkt[IP].ihl * 4 - pkt[TCP].dataofs * 4)
    if UDP in pkt:
        return max(0, len(pkt[IP]) - pkt[IP].ihl * 4 - 8)
    return 0


def get_hdr_len(pkt: Packet) -> int:
    if TCP in pkt:
        return pkt[IP].ihl * 4 + pkt[TCP].dataofs * 4
    return pkt[IP].ihl * 4 + 8


def iat_stats(times: Sequence[float]) -> tuple[float, float, float, float, float]:
    if len(times) < 2:
        return 0, 0, 0, 0, 0
    iats = [(times[i + 1] - times[i]) * 1_000_000 for i in range(len(times) - 1)]
    return sum(iats), np.mean(iats), np.std(iats), max(iats), min(iats)


def safe_div(a: float, b: float) -> float:
    return a / b if b != 0 else 0