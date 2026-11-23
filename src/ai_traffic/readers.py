import threading
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Iterator, Optional

from scapy.packet import Packet
from scapy.sendrecv import AsyncSniffer
from scapy.utils import PcapReader

from . import config


def read_pcap(path: str | Path) -> Iterator[Packet]:
    with PcapReader(str(path)) as reader:
        for pkt in reader:
            yield pkt


class LiveReader:
    """Потоковый аналог PcapReader: отдаёт пакеты с интерфейса по мере прихода.

    Итератор возвращает пакеты scapy, а если в течение ``tick`` секунд
    трафика не было — ``None`` («тик»). Тик нужен, чтобы вызывающий код мог
    сбрасывать flow, у которых истёк SESSION_IDLE_TIMEOUT.
    """

    def __init__(
        self,
        iface=None,
        bpf: str = config.DEFAULT_BPF,
        tick: float = config.LIVE_TICK,
        maxsize: int = 10_000,
        start_timeout: float = 10.0,
    ):
        self.iface = iface
        self.bpf = bpf
        self.tick = tick
        self.maxsize = maxsize
        self.start_timeout = start_timeout

        self._queue: Queue = Queue(maxsize=maxsize)
        self._started = threading.Event()
        self._sniffer: Optional[AsyncSniffer] = None
        self._closed = False

    def start(self) -> "LiveReader":
        if self._closed:
            raise RuntimeError("LiveReader уже закрыт")
        if self._sniffer is not None:
            return self

        sniffer = AsyncSniffer(
            iface=self.iface,
            filter=self.bpf,
            store=False,
            prn=self._enqueue,
            started_callback=self._started.set,
        )
        self._sniffer = sniffer
        sniffer.start()

        if not self._started.wait(self.start_timeout):
            self._sniffer = None
            error = sniffer.exception
            if sniffer.running and hasattr(sniffer, "continue_sniff"):
                try:
                    sniffer.stop()
                except Exception:
                    pass
            raise RuntimeError(
                f"не удалось запустить захват "
                f"(iface={self.iface!r}, bpf={self.bpf!r})"
            ) from error
        return self

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        sniffer, self._sniffer = self._sniffer, None
        if sniffer is not None and sniffer.running:
            try:
                sniffer.stop()
            except Exception:
                pass

    def stop(self) -> None:
        self.close()

    @property
    def running(self) -> bool:
        return (
            not self._closed
            and self._sniffer is not None
            and self._sniffer.running
        )

    def __enter__(self) -> "LiveReader":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def __iter__(self) -> "LiveReader":
        return self

    def __next__(self) -> Optional[Packet]:
        if self._closed:
            raise StopIteration
        if self._sniffer is None:
            self.start()

        try:
            return self._queue.get(timeout=self.tick)
        except Empty:
            pass

        sniffer = self._sniffer
        if sniffer is not None and not sniffer.running:
            error = sniffer.exception
            self.close()
            if error is not None:
                raise RuntimeError("сниффер неожиданно остановился") from error
            raise StopIteration

        return None  # тик: трафика не было

    def packets(self) -> Iterator[Packet]:
        for pkt in self:
            if pkt is not None:
                yield pkt

    def _enqueue(self, pkt: Packet) -> None:
        try:
            self._queue.put_nowait(pkt)
        except Full:
            pass  # очередь переполнена — пакет отбрасываем, сниффер не блокируем