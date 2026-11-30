import pytest
from scapy.all import IP, TCP, UDP, wrpcap

from ai_traffic.readers import LiveReader, read_pcap


class DummySniffer:
    def __init__(self, running=True, exception=None):
        self.running = running
        self.exception = exception
        self.stopped = False

    def stop(self):
        self.stopped = True
        self.running = False


class FakeSniffer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.running = False
        self.exception = None

    def start(self):
        self.running = True
        self.kwargs["started_callback"]()

    def stop(self):
        self.running = False


class NeverStartedSniffer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.running = False
        self.exception = None

    def start(self):
        pass

    def stop(self):
        self.running = False


class SnifferWithContinue:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.running = False
        self.exception = None

    def start(self):
        self.running = True  # started_callback не вызывается

    def continue_sniff(self):
        pass

    def stop(self):
        self.running = False


class ExplodingSniffer:
    def __init__(self):
        self.running = True
        self.exception = None

    def stop(self):
        raise RuntimeError("stop failed")


class FakeIterable:
    def __init__(self, values):
        self._values = iter(values)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._values)


def make_packet():
    return IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=1, dport=2)


def test_read_pcap(tmp_path):
    path = tmp_path / "sample.pcap"
    packets = [
        make_packet(),
        IP(src="10.0.0.3", dst="10.0.0.4") / UDP(sport=3, dport=4),
    ]
    wrpcap(str(path), packets)

    restored = list(read_pcap(path))

    assert len(restored) == 2
    assert restored[0][IP].src == "10.0.0.1"
    assert UDP in restored[1]


def test_live_reader_enqueue_and_close():
    reader = LiveReader(tick=0.01)
    reader._sniffer = DummySniffer(running=True)
    pkt = make_packet()
    reader._enqueue(pkt)

    assert next(reader) is pkt
    assert reader.running is True

    sniffer = reader._sniffer
    reader.close()

    assert sniffer.stopped is True
    assert reader.running is False
    with pytest.raises(StopIteration):
        next(reader)
    reader.close()  # повторный close безопасен


def test_live_reader_tick_when_sniffer_stopped():
    reader = LiveReader(tick=0.01)
    reader._sniffer = DummySniffer(running=False)

    with pytest.raises(StopIteration):
        next(reader)

    assert reader.running is False


def test_live_reader_raises_when_sniffer_failed():
    error = RuntimeError("boom")
    reader = LiveReader(tick=0.01)
    reader._sniffer = DummySniffer(running=False, exception=error)

    with pytest.raises(RuntimeError, match="сниффер неожиданно остановился") as exc:
        next(reader)

    assert exc.value.__cause__ is error


def test_live_reader_drops_packet_when_queue_full():
    reader = LiveReader(tick=0.01, maxsize=1)
    reader._sniffer = DummySniffer(running=True)

    reader._enqueue(make_packet())
    reader._enqueue(make_packet())

    assert reader._queue.qsize() == 1


def test_live_reader_packets_skips_ticks():
    reader = LiveReader(tick=0.01)
    reader._sniffer = DummySniffer(running=True)
    pkt = make_packet()
    reader._enqueue(pkt)

    gen = reader.packets()
    assert next(gen) is pkt

    reader.close()
    with pytest.raises(StopIteration):
        next(gen)


def test_live_reader_start_after_close_raises():
    reader = LiveReader()
    reader.close()

    with pytest.raises(RuntimeError, match="уже закрыт"):
        reader.start()


def test_live_reader_start_success(monkeypatch):
    monkeypatch.setattr("ai_traffic.readers.AsyncSniffer", FakeSniffer)
    reader = LiveReader(start_timeout=0.1)

    assert reader.start() is reader
    assert reader.running is True
    assert reader.start() is reader  # повторный запуск не создаёт новый сниффер

    reader.stop()
    assert reader.running is False


def test_live_reader_starts_on_first_next(monkeypatch):
    monkeypatch.setattr("ai_traffic.readers.AsyncSniffer", FakeSniffer)
    reader = LiveReader(tick=0.01, start_timeout=0.1)

    assert next(reader) is None

    reader.close()


def test_live_reader_context_manager(monkeypatch):
    monkeypatch.setattr("ai_traffic.readers.AsyncSniffer", FakeSniffer)

    with LiveReader(start_timeout=0.1) as reader:
        assert reader.running is True

    assert reader.running is False


def test_live_reader_start_timeout(monkeypatch):
    monkeypatch.setattr("ai_traffic.readers.AsyncSniffer", NeverStartedSniffer)
    reader = LiveReader(start_timeout=0.01)

    with pytest.raises(RuntimeError, match="не удалось запустить захват"):
        reader.start()

    assert reader._sniffer is None


def test_live_reader_start_timeout_stops_running_sniffer(monkeypatch):
    monkeypatch.setattr("ai_traffic.readers.AsyncSniffer", SnifferWithContinue)
    reader = LiveReader(start_timeout=0.01)

    with pytest.raises(RuntimeError, match="не удалось запустить захват"):
        reader.start()

    assert reader._sniffer is None


def test_live_reader_start_timeout_ignores_stop_errors(monkeypatch):
    class SnifferWithBrokenStop:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.running = False
            self.exception = None

        def start(self):
            self.running = True

        def continue_sniff(self):
            pass

        def stop(self):
            raise RuntimeError("stop failed")

    monkeypatch.setattr("ai_traffic.readers.AsyncSniffer", SnifferWithBrokenStop)
    reader = LiveReader(start_timeout=0.01)

    with pytest.raises(RuntimeError, match="не удалось запустить захват"):
        reader.start()

    assert reader._sniffer is None


def test_live_reader_close_ignores_stop_errors():
    reader = LiveReader()
    reader._sniffer = ExplodingSniffer()

    reader.close()

    assert reader._closed is True
    assert reader._sniffer is None


def test_packets_skips_none_ticks():
    values = FakeIterable([None, make_packet()])

    result = list(LiveReader.packets(values))

    assert len(result) == 1
