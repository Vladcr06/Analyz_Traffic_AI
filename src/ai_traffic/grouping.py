import time
from typing import Iterable, Iterator

from scapy.all import IP, TCP, UDP
from scapy.packet import Packet

from . import config
from .packets import FlowKey


def _canonical_key(
    src_ip: str, sport: int, dst_ip: str, dport: int, proto: str
) -> FlowKey:
    """Ключ разговора без направления: A→B и B→A попадают в одну сессию."""
    src = (src_ip, sport)
    dst = (dst_ip, dport)
    first, second = (src, dst) if src <= dst else (dst, src)
    return (first[0], first[1], second[0], second[1], proto)


def group_packets(
    packets: Iterable[Packet | None],
    idle_timeout: float = config.SESSION_IDLE_TIMEOUT,
) -> Iterator[tuple[FlowKey, list[Packet]] | None]:
    """Склеивает пакеты в сессии.

    ``None`` — «тик» LiveReader: проверяем таймауты и пробрасываем тик дальше,
    чтобы конвейер мог сбросить накопленную пачку.
    """
    flows: dict[FlowKey, tuple[FlowKey, list[Packet]]] = {}

    for pkt in packets:
        now = time.time() if pkt is None else float(pkt.time)
        for canon in list(flows):
            key, pkts = flows[canon]
            idle = now - float(pkts[-1].time) > idle_timeout
            long_lived = now - float(pkts[0].time) > config.MAX_SESSION_TIMEOUT
            full = len(pkts) >= config.MAX_SESSION_PACKETS
            if idle or long_lived or full:
                del flows[canon]
                yield key, pkts

        if pkt is None:
            yield None
            continue

        if IP in pkt and (TCP in pkt or UDP in pkt):
            ip = pkt[IP]
            proto = "TCP" if TCP in pkt else "UDP"
            if proto == "TCP":
                sport, dport = pkt[TCP].sport, pkt[TCP].dport
            else:
                sport, dport = pkt[UDP].sport, pkt[UDP].dport
            key = (ip.src, sport, ip.dst, dport, proto)
            _, pkts = flows.setdefault(_canonical_key(*key), (key, []))
            pkts.append(pkt)

    yield from flows.values()