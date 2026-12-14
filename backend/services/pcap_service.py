"""Scapy-based PCAP/PCAPNG parsing, bidirectional flow extraction, and feature compatibility validation."""

from __future__ import annotations

import logging
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from scapy.layers.inet import IP, TCP, UDP
from scapy.utils import PcapNgReader, PcapReader

from backend.config import MAX_PCAP_PACKETS
from backend.services.model_service import model_service

logger = logging.getLogger("cep.pcap_service")

SUBFLOW_THRESHOLD_SECONDS = 1.0
FLOW_TIMEOUT_SECONDS = 120.0


@dataclass
class FlowAccumulator:
    """Accumulates bidirectional packet statistics for one 5-tuple flow."""

    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    protocol: int
    start_ts: float
    last_ts: float
    subflow_count: int = 1
    fwd_lengths: list[int] = field(default_factory=list)
    bwd_lengths: list[int] = field(default_factory=list)
    urg_flag_count: int = 0
    init_bwd_win_bytes: float | None = None

    def add_packet(
        self,
        ts: float,
        is_forward: bool,
        payload_len: int,
        is_tcp: bool,
        tcp_urg: bool,
        tcp_win: int | None,
    ) -> None:
        if (ts - self.last_ts) > SUBFLOW_THRESHOLD_SECONDS:
            self.subflow_count += 1
        self.last_ts = max(self.last_ts, ts)

        if is_tcp and tcp_urg:
            self.urg_flag_count += 1

        if is_forward:
            self.fwd_lengths.append(payload_len)
        else:
            self.bwd_lengths.append(payload_len)
            if is_tcp and self.init_bwd_win_bytes is None and tcp_win is not None:
                self.init_bwd_win_bytes = float(tcp_win)

    def to_feature_dict(self) -> dict[str, Any]:
        duration_sec = max(self.last_ts - self.start_ts, 0.0)
        all_lengths = self.fwd_lengths + self.bwd_lengths
        bwd_count = len(self.bwd_lengths)
        bwd_total = float(sum(self.bwd_lengths))
        bwd_mean = (bwd_total / bwd_count) if bwd_count > 0 else 0.0
        bwd_max = float(max(self.bwd_lengths)) if bwd_count > 0 else 0.0
        bwd_pps = (bwd_count / duration_sec) if (duration_sec > 0 and bwd_count > 0) else 0.0
        pkt_min = float(min(all_lengths)) if all_lengths else 0.0
        fwd_min = float(min(self.fwd_lengths)) if self.fwd_lengths else 0.0
        init_bwd_win = self.init_bwd_win_bytes if self.init_bwd_win_bytes is not None else -1.0
        subflow_bwd_bytes = bwd_total / max(self.subflow_count, 1)

        return {
            "flow_id": f"{self.src_ip}:{self.src_port}->{self.dst_ip}:{self.dst_port} (proto={self.protocol})",
            "src_ip": self.src_ip,
            "src_port": self.src_port,
            "dst_ip": self.dst_ip,
            "dst_port": self.dst_port,
            "protocol": self.protocol,
            "fwd_packets": len(self.fwd_lengths),
            "bwd_packets": bwd_count,
            "duration_seconds": round(duration_sec, 6),
            # Exact Top-10 model features:
            "URG Flag Count": float(self.urg_flag_count),
            "Bwd Packets/s": float(bwd_pps),
            "Packet Length Min": pkt_min,
            "Bwd Packet Length Max": bwd_max,
            "Bwd Packet Length Mean": float(bwd_mean),
            "Avg Bwd Segment Size": float(bwd_mean),
            "Bwd Packets Length Total": bwd_total,
            "Init Bwd Win Bytes": float(init_bwd_win),
            "Fwd Packet Length Min": fwd_min,
            "Subflow Bwd Bytes": float(subflow_bwd_bytes),
        }


class PcapService:
    """Manages asynchronous PCAP/PCAPNG parsing and compatibility-gated prediction."""

    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}

    def create_job(self, filename: str, file_size_bytes: int) -> str:
        job_id = str(uuid.uuid4())
        self.jobs[job_id] = {
            "job_id": job_id,
            "filename": filename,
            "file_size_bytes": file_size_bytes,
            "status": "queued",
            "total_packets": 0,
            "parsed_packets": 0,
            "skipped_packets": 0,
            "extracted_flows": 0,
            "extraction_errors": [],
            "compatibility": None,
            "predictions_allowed": False,
            "preview_features": [],
            "prediction_summary": None,
            "predictions": [],
            "notice": (
                "PCAP Analyzer processes only the uploaded capture file offline "
                "and does not monitor your live network."
            ),
        }
        return job_id

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self.jobs.get(job_id)

    def _open_reader(self, path: Path):
        if path.suffix.lower() == ".pcapng":
            return PcapNgReader(str(path))
        return PcapReader(str(path))

    def process_pcap_file(self, job_id: str, raw_bytes: bytes, suffix: str) -> None:
        """Parse uploaded PCAP/PCAPNG bytes, extract flows, validate compatibility, and predict."""
        job = self.jobs[job_id]
        job["status"] = "processing"

        flows: dict[tuple[Any, ...], FlowAccumulator] = {}
        active_key_map: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        total_packets = 0
        parsed_packets = 0
        skipped_packets = 0
        tcp_packets = 0
        udp_packets = 0
        errors: list[str] = []

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_bytes)
                tmp_path = Path(tmp.name)

            with self._open_reader(tmp_path) as reader:
                for pkt in reader:
                    total_packets += 1
                    if total_packets > MAX_PCAP_PACKETS:
                        errors.append(
                            f"Packet limit ({MAX_PCAP_PACKETS}) reached; remaining packets truncated."
                        )
                        break

                    try:
                        if not pkt.haslayer(IP):
                            skipped_packets += 1
                            continue
                        ip_layer = pkt[IP]
                        ts = float(pkt.time)

                        if pkt.haslayer(TCP):
                            l4 = pkt[TCP]
                            proto = 6
                            sport = int(l4.sport)
                            dport = int(l4.dport)
                            payload_len = len(bytes(l4.payload))
                            is_tcp = True
                            tcp_urg = bool(int(l4.flags) & 0x20)
                            tcp_win = int(l4.window)
                            tcp_packets += 1
                        elif pkt.haslayer(UDP):
                            l4 = pkt[UDP]
                            proto = 17
                            sport = int(l4.sport)
                            dport = int(l4.dport)
                            payload_len = len(bytes(l4.payload))
                            is_tcp = False
                            tcp_urg = False
                            tcp_win = None
                            udp_packets += 1
                        else:
                            skipped_packets += 1
                            continue

                        parsed_packets += 1
                        ep_a = (ip_layer.src, sport)
                        ep_b = (ip_layer.dst, dport)
                        canonical = (
                            (ep_a, ep_b, proto)
                            if ep_a <= ep_b
                            else (ep_b, ep_a, proto)
                        )

                        flow_key = active_key_map.get(canonical)
                        if flow_key is not None:
                            acc = flows[flow_key]
                            if (ts - acc.last_ts) > FLOW_TIMEOUT_SECONDS:
                                flow_key = None

                        if flow_key is None:
                            flow_key = (canonical, total_packets)
                            active_key_map[canonical] = flow_key
                            flows[flow_key] = FlowAccumulator(
                                src_ip=ip_layer.src,
                                src_port=sport,
                                dst_ip=ip_layer.dst,
                                dst_port=dport,
                                protocol=proto,
                                start_ts=ts,
                                last_ts=ts,
                            )

                        acc = flows[flow_key]
                        is_forward = (
                            ip_layer.src == acc.src_ip and sport == acc.src_port
                        )
                        acc.add_packet(
                            ts=ts,
                            is_forward=is_forward,
                            payload_len=payload_len,
                            is_tcp=is_tcp,
                            tcp_urg=tcp_urg,
                            tcp_win=tcp_win,
                        )
                    except Exception as exc:  # noqa: BLE001
                        skipped_packets += 1
                        if len(errors) < 10:
                            errors.append(f"Packet #{total_packets}: {exc}")

        except Exception as exc:  # noqa: BLE001
            job["status"] = "failed"
            job["extraction_errors"] = [f"Failed to parse capture file: {exc}"]
            return
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        flow_records = [acc.to_feature_dict() for acc in flows.values()]
        job["total_packets"] = total_packets
        job["parsed_packets"] = parsed_packets
        job["skipped_packets"] = skipped_packets
        job["extracted_flows"] = len(flow_records)
        job["extraction_errors"] = errors

        if len(flow_records) == 0:
            job["status"] = "completed"
            job["predictions_allowed"] = False
            job["compatibility"] = {
                "compatible": False,
                "reason": (
                    "No valid IP/TCP or IP/UDP bidirectional flows could be extracted "
                    "from this capture."
                ),
                "unavailable_features": model_service.features,
                "required_processing": (
                    "Provide a PCAP/PCAPNG containing IPv4 TCP or UDP traffic, or pre-extract "
                    "flow tables using CICFlowMeter."
                ),
                "feature_status": [
                    {
                        "feature": f,
                        "status": "unavailable",
                        "notes": "Requires IP+TCP/UDP packets.",
                    }
                    for f in model_service.features
                ],
            }
            return

        flows_df = pd.DataFrame(flow_records)
        validation = model_service.validate_columns(list(flows_df.columns))

        feature_status = [
            {
                "feature": "URG Flag Count",
                "status": "extracted" if tcp_packets > 0 else "defaulted_no_tcp",
                "notes": (
                    "Count of TCP packets with URG flag set."
                    if tcp_packets > 0
                    else "No TCP packets in capture; set to 0 per CICFlowMeter UDP convention."
                ),
            },
            {
                "feature": "Bwd Packets/s",
                "status": "approximated",
                "notes": "Computed from Scapy packet timestamps (bwd_count / flow_duration_s). Single-packet/zero-duration flows yield 0.0.",
            },
            {
                "feature": "Packet Length Min",
                "status": "extracted",
                "notes": "Minimum L4 payload length across forward & backward packets.",
            },
            {
                "feature": "Bwd Packet Length Max",
                "status": "extracted",
                "notes": "Maximum L4 payload length of backward packets.",
            },
            {
                "feature": "Bwd Packet Length Mean",
                "status": "extracted",
                "notes": "Mean L4 payload length of backward packets.",
            },
            {
                "feature": "Avg Bwd Segment Size",
                "status": "extracted",
                "notes": "Backward payload bytes / backward packet count (matches CICFlowMeter).",
            },
            {
                "feature": "Bwd Packets Length Total",
                "status": "extracted",
                "notes": "Total L4 payload bytes of backward packets.",
            },
            {
                "feature": "Init Bwd Win Bytes",
                "status": "extracted" if tcp_packets > 0 else "defaulted_no_tcp",
                "notes": (
                    "Initial TCP window size of first backward TCP packet (-1 if no backward TCP)."
                    if tcp_packets > 0
                    else "No TCP packets in capture; set to -1 per CICFlowMeter UDP convention."
                ),
            },
            {
                "feature": "Fwd Packet Length Min",
                "status": "extracted",
                "notes": "Minimum L4 payload length of forward packets.",
            },
            {
                "feature": "Subflow Bwd Bytes",
                "status": "approximated",
                "notes": "Backward bytes divided by subflows split at >1.0s inter-packet gap.",
            },
        ]

        job["preview_features"] = flow_records[:50]
        job["compatibility"] = {
            "compatible": validation["valid"],
            "reason": (
                "All 10 Top-10 features extracted from bidirectional IP/TCP/UDP flows. "
                "Note: CIC-DDoS2019 training data was generated by CICFlowMeter; Scapy L4 "
                "extraction closely mirrors those definitions without NIC LRO/TSO coalescing."
            ),
            "unavailable_features": validation["missing_features"],
            "required_processing": (
                "For 100% bit-exact parity with CIC-DDoS2019 training tables, process raw "
                "PCAPs through CICFlowMeter."
            ),
            "packet_breakdown": {
                "tcp_packets": tcp_packets,
                "udp_packets": udp_packets,
                "skipped_non_ip_or_other": skipped_packets,
            },
            "feature_status": feature_status,
        }

        if not validation["valid"]:
            job["status"] = "completed"
            job["predictions_allowed"] = False
            return

        pred_result = model_service.predict_dataframe(flows_df, max_display_rows=1000)
        for idx, rec in enumerate(pred_result["predictions"]):
            rec["flow_id"] = flow_records[idx]["flow_id"]
            rec["protocol"] = flow_records[idx]["protocol"]
            rec["duration_seconds"] = flow_records[idx]["duration_seconds"]

        job["predictions_allowed"] = True
        job["prediction_summary"] = pred_result["summary"]
        job["predictions"] = pred_result["predictions"]
        job["status"] = "completed"


pcap_service = PcapService()
