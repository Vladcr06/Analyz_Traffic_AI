import time
from typing import Iterable, Iterator, Sequence

from scapy.packet import Packet

from . import config
from .detector import Prediction
from .features import flow_features
from .packets import FlowKey

Flow = tuple[FlowKey, Sequence[Packet]]


def detect_flows(
    flows: Iterable[Flow | None],
    detector,
    activity_timeout: float = config.ACTIVITY_TIMEOUT,
    batch_size: int = config.BATCH_SIZE,
    flush_interval: float = config.FLUSH_INTERVAL,
    clock=time.monotonic,
) -> Iterator[tuple[dict[str, object], Prediction]]:
    batch: list[dict[str, object]] = []
    last_flush = clock()

    def flush():
        nonlocal last_flush
        if batch:
            rows = list(batch)
            batch.clear()
            predictions = detector.predict_many(rows)
            last_flush = clock()
            return list(zip(rows, predictions))
        last_flush = clock()
        return []

    for item in flows:
        if item is None:
            yield from flush()
            continue

        key, pkts = item
        batch.append(flow_features(key, pkts, activity_timeout))
        if len(batch) >= batch_size or clock() - last_flush >= flush_interval:
            yield from flush()

    yield from flush()
