from typing import Iterable, Iterator, Sequence

from scapy.packet import Packet

from . import config
from .detector import Prediction
from .features import flow_features
from .packets import FlowKey


def detect_flows(
    flows: Iterable[tuple[FlowKey, Sequence[Packet]]],
    detector,
    activity_timeout: float = config.ACTIVITY_TIMEOUT,
) -> Iterator[tuple[dict[str, object], Prediction]]:
    for key, pkts in flows:
        row = flow_features(key, pkts, activity_timeout)
        yield row, detector.predict(row)