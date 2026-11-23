import argparse
# скачать pcap файл Tuesday
from . import config
from .detector import Detector
from .grouping import group_packets
from .output import IDENTIFIER_COLUMNS, FlowCsvWriter, format_alert
from .pipeline import detect_flows
from .readers import LiveReader, read_pcap



def _add_artifact_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=config.MODEL_PATH, help="путь к model.pkl")
    parser.add_argument("--encoder", default=config.ENCODER_PATH, help="путь к encoder.pkl")
    parser.add_argument("--medians", default=config.MEDIANS_PATH, help="путь к medians.pkl")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai_traffic",
        description="NIDS: офлайн-разбор pcap и live-детект",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    offline = subparsers.add_parser("offline", help="разобрать pcap и сохранить метки")
    offline.add_argument("pcap")
    offline.add_argument("--out", default=None, help="CSV со всеми потоками")
    offline.add_argument("--all", action="store_true", help="печатать и BENIGN-потоки")
    offline.add_argument("--idle-timeout", type=float, default=config.SESSION_IDLE_TIMEOUT)
    offline.add_argument("--activity-timeout", type=float, default=config.ACTIVITY_TIMEOUT)
    _add_artifact_args(offline)

    live = subparsers.add_parser("live", help="детект с сетевого интерфейса")
    live.add_argument("--iface", default=None)
    live.add_argument("--bpf", default=config.DEFAULT_BPF)
    live.add_argument("--out", default=None, help="CSV со всеми потоками")
    _add_artifact_args(live)

    return parser


def _build_detector(args: argparse.Namespace) -> Detector:
    return Detector(
        model_path=args.model,
        encoder_path=args.encoder,
        medians_path=args.medians,
    )


def _emit(index: int, prediction, show_all: bool) -> None:
    if show_all or prediction.label != "BENIGN":
        print(format_alert(index, prediction))


def _run_offline(args: argparse.Namespace) -> int:
    detector = _build_detector(args)
    flows = group_packets(read_pcap(args.pcap), idle_timeout=args.idle_timeout)
    results = detect_flows(flows, detector, activity_timeout=args.activity_timeout)

    if args.out is None:
        for index, (_, prediction) in enumerate(results):
            print('a')
            _emit(index, prediction, show_all=args.all)
            if index > 5:
                break
        return 0

    columns = IDENTIFIER_COLUMNS + detector.feature_names
    with FlowCsvWriter(args.out, columns) as writer:
        for index, (row, prediction) in enumerate(results):
            writer.write(row, prediction.label)
            _emit(index, prediction, show_all=args.all)
    return 0


def _run_live(args: argparse.Namespace) -> int:
    detector = _build_detector(args)
    columns = IDENTIFIER_COLUMNS + detector.feature_names

    with LiveReader(iface=args.iface, bpf=args.bpf) as reader:
        results = detect_flows(group_packets(reader), detector)
        if args.out is None:
            for index, (_, prediction) in enumerate(results):
                _emit(index, prediction, show_all=False)
            return 0

        with FlowCsvWriter(args.out, columns) as writer:
            for index, (row, prediction) in enumerate(results):
                writer.write(row, prediction.label)
                _emit(index, prediction, show_all=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "offline":
        return _run_offline(args)
    return _run_live(args)



if __name__ == "__main__":
    raise SystemExit(main())