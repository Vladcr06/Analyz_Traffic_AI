from __future__ import annotations

import datetime
from typing import Sequence

import numpy as np
from scapy.all import IP, TCP
from scapy.packet import Packet

from . import config
from .packets import FlowKey, get_hdr_len, get_payload_len, iat_stats, safe_div


def payload_stats(values: Sequence[int]) -> tuple[int, int, int, float, float]:
    """sum, max, min, mean, std. Пустой список даёт нули (фикс max([]))."""
    if not values:
        return 0, 0, 0, 0.0, 0.0
    return (
        int(sum(values)),
        int(max(values)),
        int(min(values)),
        float(np.mean(values)),
        float(np.std(values)),
    )


def calc_bulk(packets_list, other_last_bulk_ts=0, own_last_bulk_ts=0):
    """Bulk-серии: 4+ пакета с данными и паузами меньше 1 секунды."""
    state_count = 0
    pkt_count = 0
    size_total = 0
    duration = 0
    pkt_count_helper = 0
    start_helper = 0
    size_helper = 0
    last_bulk_ts = own_last_bulk_ts

    for p in packets_list:
        ts = float(p.time) * 1_000_000
        size = get_payload_len(p)
        if other_last_bulk_ts > start_helper:
            start_helper = 0
        if size <= 0:
            continue
        if start_helper == 0:
            start_helper = ts
            pkt_count_helper = 1
            size_helper = size
            last_bulk_ts = ts
        else:
            if (ts - last_bulk_ts) / 1_000_000 > 1.0:
                start_helper = ts
                last_bulk_ts = ts
                pkt_count_helper = 1
                size_helper = size
            else:
                pkt_count_helper += 1
                size_helper += size
                if pkt_count_helper == 4:
                    state_count += 1
                    pkt_count += pkt_count_helper
                    size_total += size_helper
                    duration += ts - start_helper
                elif pkt_count_helper > 4:
                    pkt_count += 1
                    size_total += size
                    duration += ts - last_bulk_ts
                last_bulk_ts = ts

    return state_count, pkt_count, size_total, duration


def subflow_count(pkts: Sequence[Packet], gap: float = 1.0) -> int:
    count = 0
    last_ts = None
    for p in pkts:
        ts = float(p.time)
        if last_ts is not None and ts - last_ts > gap:
            count += 1
        last_ts = ts
    return count


def active_idle_stats(
    timestamps: Sequence[float],
    threshold_us: float,
) -> tuple[list[float], list[float]]:
    """Активные и простаивающие интервалы потока, в микросекундах."""
    if not timestamps:
        return [], []

    active = []
    idle = []
    start = end = timestamps[0]

    for ts in timestamps[1:]:
        if (ts - end) * 1_000_000 > threshold_us:
            if end > start:
                active.append((end - start) * 1_000_000)
            idle.append((ts - end) * 1_000_000)
            start = end = ts
        else:
            end = ts

    if end > start:
        active.append((end - start) * 1_000_000)

    return active, idle


def flow_features(
    key: FlowKey,
    pkts: Sequence[Packet],
    activity_timeout: float = config.ACTIVITY_TIMEOUT,
) -> dict[str, object]:
    """Признаки потока в схеме CICFlowMeter (бывшая strin)."""
    src_ip, sport, dst_ip, dport, proto = key

    fwd_pkts = [p for p in pkts if p[IP].src == src_ip and p[IP].dst == dst_ip]
    fwd_timestamps = [float(p.time) for p in fwd_pkts]
    fwd_iat_total, fwd_iat_mean, fwd_iat_std, fwd_iat_max, fwd_iat_min = iat_stats(
        fwd_timestamps
    )

    fwd_hdr = [get_hdr_len(p) for p in fwd_pkts]
    min_seg_size_forward = min(fwd_hdr) if fwd_hdr else 0
    fwd_hdr_sum = sum(fwd_hdr)

    fwd_payload = [get_payload_len(p) for p in fwd_pkts]
    sum_payload, max_payload, min_payload, mean_payload, std_payload = payload_stats(
        fwd_payload
    )

    bwd_pkts = [p for p in pkts if p[IP].src == dst_ip and p[IP].dst == src_ip]
    bwd_timestamps = [float(p.time) for p in bwd_pkts]
    bwd_payload = [get_payload_len(p) for p in bwd_pkts]
    bwd_hdr = [get_hdr_len(p) for p in bwd_pkts]
    bwd_iat_total, bwd_iat_mean, bwd_iat_std, bwd_iat_max, bwd_iat_min = iat_stats(
        bwd_timestamps
    )

    sum_bwd = sum(bwd_payload) if bwd_payload else 0
    max_bwd = max(bwd_payload) if bwd_payload else 0
    min_bwd = min(bwd_payload) if bwd_payload else 0
    mean_bwd = np.mean(bwd_payload) if bwd_payload else 0

    timestamps = [float(p.time) for p in pkts]
    all_payload = fwd_payload + bwd_payload
    flow_iat_total, flow_iat_mean, flow_iat_std, flow_iat_max, flow_iat_min = iat_stats(
        timestamps
    )

    duration = (timestamps[-1] - timestamps[0]) * 1_000_000 if len(timestamps) > 1 else 0
    duration_s = duration / 1_000_000

    fwd_psh = sum(1 for p in fwd_pkts if TCP in p and p[TCP].flags & 0x08)
    bwd_psh = sum(1 for p in bwd_pkts if TCP in p and p[TCP].flags & 0x08)
    fwd_urg = sum(1 for p in fwd_pkts if TCP in p and p[TCP].flags & 0x20)
    bwd_urg = sum(1 for p in bwd_pkts if TCP in p and p[TCP].flags & 0x20)

    fin_count = sum(1 for p in pkts if TCP in p and p[TCP].flags & 0x01)
    syn_count = sum(1 for p in pkts if TCP in p and p[TCP].flags & 0x02)
    rst_count = sum(1 for p in pkts if TCP in p and p[TCP].flags & 0x04)
    psh_count = sum(1 for p in pkts if TCP in p and p[TCP].flags & 0x08)
    ack_count = sum(1 for p in pkts if TCP in p and p[TCP].flags & 0x10)
    urg_count = sum(1 for p in pkts if TCP in p and p[TCP].flags & 0x20)
    cwe_count = sum(1 for p in pkts if TCP in p and p[TCP].flags & 0x80)
    ece_count = sum(1 for p in pkts if TCP in p and p[TCP].flags & 0x40)

    init_win_fwd = fwd_pkts[0][TCP].window if fwd_pkts and TCP in fwd_pkts[0] else 0
    init_win_bwd = bwd_pkts[0][TCP].window if bwd_pkts and TCP in bwd_pkts[0] else 0

    act_data_pkt_fwd = sum(1 for p in fwd_pkts if get_payload_len(p) >= 1)

    # --- BULK ---
    f_bulk_state, f_bulk_pkts, f_bulk_size, f_bulk_dur = calc_bulk(fwd_pkts, 0, 0)
    b_bulk_state, b_bulk_pkts, b_bulk_size, b_bulk_dur = calc_bulk(bwd_pkts, 0, 0)

    f_avg_bytes_bulk = safe_div(f_bulk_size, f_bulk_state)
    f_avg_pkts_bulk = safe_div(f_bulk_pkts, f_bulk_state)
    f_avg_bulk_rate = safe_div(f_bulk_size, f_bulk_dur / 1_000_000)
    b_avg_bytes_bulk = safe_div(b_bulk_size, b_bulk_state)
    b_avg_pkts_bulk = safe_div(b_bulk_pkts, b_bulk_state)
    b_avg_bulk_rate = safe_div(b_bulk_size, b_bulk_dur / 1_000_000)

    # --- SUBFLOW ---
    sf_count = subflow_count(pkts)
    sf_fpackets = safe_div(len(fwd_pkts), sf_count) if sf_count > 0 else 0
    sf_fbytes = safe_div(sum_payload, sf_count) if sf_count > 0 else 0
    sf_bpackets = safe_div(len(bwd_pkts), sf_count) if sf_count > 0 else 0
    sf_bbytes = safe_div(sum_bwd, sf_count) if sf_count > 0 else 0

    # --- ACTIVE / IDLE ---
    flow_active, flow_idle = active_idle_stats(timestamps, activity_timeout)

    total_bytes = sum(all_payload)
    total_pkts = len(pkts)

    return {
        "Flow ID": f"{src_ip}-{sport}-{dst_ip}-{dport}-{proto}",
        "Src IP": src_ip,
        "Src Port": sport,
        "Dst IP": dst_ip,
        "Dst Port": dport,
        "Protocol": proto,
        "Timestamp": datetime.datetime.fromtimestamp(float(pkts[0].time)),
        "Fwd Header Length.1": fwd_hdr_sum,
        "Destination Port": dport,
        "Flow Duration": duration,
        "Total Fwd Packets": len(fwd_pkts),
        "Total Backward Packets": len(bwd_pkts),
        "Total Length of Fwd Packets": sum_payload,
        "Total Length of Bwd Packets": sum_bwd,
        "Fwd Packet Length Max": max_payload,
        "Fwd Packet Length Min": min_payload,
        "Fwd Packet Length Mean": mean_payload,
        "Fwd Packet Length Std": std_payload,
        "Bwd Packet Length Max": max_bwd,
        "Bwd Packet Length Min": min_bwd,
        "Bwd Packet Length Mean": mean_bwd,
        "Bwd Packet Length Std": np.std(bwd_payload) if bwd_payload else 0,
        "Flow Bytes/s": safe_div(total_bytes, duration_s),
        "Flow Packets/s": safe_div(total_pkts, duration_s),
        "Flow IAT Mean": flow_iat_mean,
        "Flow IAT Std": flow_iat_std,
        "Flow IAT Max": flow_iat_max,
        "Flow IAT Min": flow_iat_min,
        "Fwd IAT Total": fwd_iat_total,
        "Fwd IAT Mean": fwd_iat_mean,
        "Fwd IAT Std": fwd_iat_std,
        "Fwd IAT Max": fwd_iat_max,
        "Fwd IAT Min": fwd_iat_min,
        "Bwd IAT Total": bwd_iat_total,
        "Bwd IAT Mean": bwd_iat_mean,
        "Bwd IAT Std": bwd_iat_std,
        "Bwd IAT Max": bwd_iat_max,
        "Bwd IAT Min": bwd_iat_min,
        "Fwd PSH Flags": fwd_psh,
        "Bwd PSH Flags": bwd_psh,
        "Fwd URG Flags": fwd_urg,
        "Bwd URG Flags": bwd_urg,
        "Fwd Header Length": fwd_hdr_sum,
        "Bwd Header Length": sum(bwd_hdr),
        "Fwd Packets/s": safe_div(len(fwd_pkts), duration_s),
        "Bwd Packets/s": safe_div(len(bwd_pkts), duration_s),
        "Min Packet Length": min(all_payload) if all_payload else 0,
        "Max Packet Length": max(all_payload) if all_payload else 0,
        "Packet Length Mean": np.mean(all_payload) if all_payload else 0,
        "Packet Length Std": np.std(all_payload) if all_payload else 0,
        "Packet Length Variance": np.var(all_payload) if all_payload else 0,
        "FIN Flag Count": fin_count,
        "SYN Flag Count": syn_count,
        "RST Flag Count": rst_count,
        "PSH Flag Count": psh_count,
        "ACK Flag Count": ack_count,
        "URG Flag Count": urg_count,
        "CWE Flag Count": cwe_count,
        "ECE Flag Count": ece_count,
        "Down/Up Ratio": safe_div(len(bwd_pkts), len(fwd_pkts)),
        "Average Packet Size": safe_div(total_bytes, total_pkts),
        "Avg Fwd Segment Size": mean_payload,
        "Avg Bwd Segment Size": mean_bwd,
        "Fwd Avg Bytes/Bulk": f_avg_bytes_bulk,
        "Fwd Avg Packets/Bulk": f_avg_pkts_bulk,
        "Fwd Avg Bulk Rate": f_avg_bulk_rate,
        "Bwd Avg Bytes/Bulk": b_avg_bytes_bulk,
        "Bwd Avg Packets/Bulk": b_avg_pkts_bulk,
        "Bwd Avg Bulk Rate": b_avg_bulk_rate,
        "Subflow Fwd Packets": sf_fpackets,
        "Subflow Fwd Bytes": sf_fbytes,
        "Subflow Bwd Packets": sf_bpackets,
        "Subflow Bwd Bytes": sf_bbytes,
        "Init_Win_bytes_forward": init_win_fwd,
        "Init_Win_bytes_backward": init_win_bwd,
        "act_data_pkt_fwd": act_data_pkt_fwd,
        "min_seg_size_forward": min_seg_size_forward,
        "Active Mean": np.mean(flow_active) if flow_active else 0,
        "Active Std": np.std(flow_active) if flow_active else 0,
        "Active Max": max(flow_active) if flow_active else 0,
        "Active Min": min(flow_active) if flow_active else 0,
        "Idle Mean": np.mean(flow_idle) if flow_idle else 0,
        "Idle Std": np.std(flow_idle) if flow_idle else 0,
        "Idle Max": max(flow_idle) if flow_idle else 0,
        "Idle Min": min(flow_idle) if flow_idle else 0,
    }