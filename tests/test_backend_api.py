"""End-to-end tests for FastAPI backend, model preprocessing, SHAP, PCAP, and replay."""

from __future__ import annotations

import io
import time
import tempfile
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.l2 import ARP, Ether
from scapy.utils import wrpcap

from backend.main import app


def test_health_and_metadata_endpoints() -> None:
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert data["explainer_loaded"] is True
        assert data["feature_count"] == 10

        info = client.get("/api/model/info").json()
        assert info["feature_count"] == 10
        assert info["features"][0] == "URG Flag Count"
        assert info["hyperparameters"]["n_estimators"] == 300

        metrics = client.get("/api/model/metrics").json()
        assert round(metrics["evaluation_metrics"]["accuracy"], 6) == 0.977048
        assert metrics["evaluation_metrics"]["confusion_matrix"]["tp"] == 247853
        assert len(metrics["three_way_comparison"]) == 3

        ds = client.get("/api/dataset/summary").json()
        assert ds["total_flow_rows"] == 431371
        assert ds["retained_feature_count"] == 65

        dist = client.get("/api/dataset/distribution").json()
        assert len(dist["attack_categories"]) > 5


def test_csv_prediction_validation_and_imputation() -> None:
    with TestClient(app) as client:
        # 1. Invalid CSV missing required features -> blocked cleanly
        bad_csv = "Protocol,Flow Duration\n6,100\n"
        r_bad = client.post(
            "/api/predict/csv",
            files={"file": ("bad.csv", bad_csv.encode(), "text/csv")},
        )
        assert r_bad.status_code == 200
        bad_body = r_bad.json()
        assert bad_body["validation"]["valid"] is False
        assert len(bad_body["validation"]["missing_features"]) == 10
        assert bad_body["predictions"] == []

        # 2. Valid CSV with Inf/NaN -> imputed using saved training medians
        sample_resp = client.get("/api/dataset/sample-csv?rows=10")
        assert sample_resp.status_code == 200
        df = pd.read_csv(io.StringIO(sample_resp.text))
        df.loc[0, "Bwd Packets/s"] = float("inf")
        csv_bytes = df.to_csv(index=False).encode()

        r_ok = client.post(
            "/api/predict/csv",
            files={"file": ("sample.csv", csv_bytes, "text/csv")},
        )
        assert r_ok.status_code == 200
        ok_body = r_ok.json()
        assert ok_body["validation"]["valid"] is True
        assert ok_body["summary"]["total_flows"] == 10
        assert ok_body["summary"]["imputed_cells"] >= 1
        # Verify saved training median (0.07483366876840591) was applied, not test CSV median
        assert abs(ok_body["predictions"][0]["features"]["Bwd Packets/s"] - 0.07483366876840591) < 1e-9
        assert ok_body["evaluation"] is not None
        assert len(ok_body["predictions"]) == 10

        # 3. Single prediction and CSV export
        info = client.get("/api/model/info").json()
        single_payload = {f: float(df.iloc[1][f]) for f in info["features"]}
        r_single = client.post("/api/predict/single", json={"features": single_payload})
        assert r_single.status_code == 200
        assert r_single.json()["prediction"]["predicted_class"] in (0, 1)

        r_export = client.post(
            "/api/predict/csv/export",
            files={"file": ("sample.csv", csv_bytes, "text/csv")},
        )
        assert r_export.status_code == 200
        assert "predicted_label" in r_export.text


def test_shap_global_and_local_explainability() -> None:
    with TestClient(app) as client:
        g = client.get("/api/explain/global?sample_size=40")
        assert g.status_code == 200
        g_data = g.json()
        assert len(g_data["feature_importance"]) == 10
        assert len(g_data["summary_plot"]) == 10

        sample_resp = client.get("/api/dataset/sample-csv?rows=5")
        df = pd.read_csv(io.StringIO(sample_resp.text))
        info = client.get("/api/model/info").json()
        row_features = {f: float(df.iloc[0][f]) for f in info["features"]}

        loc = client.post("/api/explain/local", json={"features": row_features})
        assert loc.status_code == 200
        l_data = loc.json()
        assert len(l_data["contributions"]) == 10
        assert len(l_data["narrative"]) >= 1
        # Verify SHAP additivity against predicted malicious probability
        shap_sum = sum(c["shap_value"] for c in l_data["contributions"])
        assert abs((l_data["base_value"] + shap_sum) - l_data["probability_malicious"]) < 1e-3


        # Verify SHAP uses exact same preprocessing (Inf imputed to training median) and additivity
        from backend.services.model_service import model_service
        from backend.services.shap_service import shap_service

        row_with_inf = dict(row_features)
        row_with_inf["Bwd Packets/s"] = float("inf")
        pred_inf = model_service.predict_single(row_with_inf)
        loc_inf = shap_service.explain_local(row_with_inf)
        assert abs(loc_inf["probability_malicious"] - pred_inf["prediction"]["probability_malicious"]) < 1e-6
        assert abs((loc_inf["base_value"] + sum(c["shap_value"] for c in loc_inf["contributions"])) - loc_inf["probability_malicious"]) < 1e-3


def test_pcap_parsing_and_compatibility_gate() -> None:
    with TestClient(app) as client:
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Valid TCP/UDP PCAP with 2 URG packets + FIN termination + new flow on same 5-tuple
            valid_pcap = Path(tmpdir) / "sample_traffic.pcap"
            pkts = [
                Ether() / IP(src="192.168.1.10", dst="10.0.0.5") / TCP(sport=12345, dport=80, flags="SU", window=8192) / b"GET / HTTP/1.1",
                Ether() / IP(src="10.0.0.5", dst="192.168.1.10") / TCP(sport=80, dport=12345, flags="FAU", window=64240) / b"HTTP/1.1 200 OK",
                # Same 5-tuple after FIN -> must start a new flow
                Ether() / IP(src="192.168.1.10", dst="10.0.0.5") / TCP(sport=12345, dport=80, flags="S", window=8192) / b"NEW",
                Ether() / IP(src="192.168.1.11", dst="10.0.0.5") / UDP(sport=5555, dport=53) / b"dnsquery",
            ]
            for i, p in enumerate(pkts):
                p.time = 1700000000.0 + i * 0.05
            wrpcap(str(valid_pcap), pkts)

            up = client.post(
                "/api/pcap/upload",
                files={"file": ("sample_traffic.pcap", valid_pcap.read_bytes(), "application/octet-stream")},
            )
            assert up.status_code == 200
            job_id = up.json()["job_id"]

            for _ in range(20):
                st = client.get(f"/api/pcap/status/{job_id}").json()
                if st["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.1)
            assert st["status"] == "completed"
            assert st["extracted_flows"] == 3
            # Predictions disabled pending CICFlowMeter parity validation
            assert st["predictions_allowed"] is False
            assert st["predictions"] == []
            assert st["compatibility"]["compatible"] is False
            assert len(st["preview_features"]) == 3
            # First TCP flow had 2 URG packets -> URG Flag Count == 2.0 (count, not boolean)
            assert st["preview_features"][0]["URG Flag Count"] == 2.0
            assert st["preview_features"][0]["Subflow Bwd Bytes"] == st["preview_features"][0]["Bwd Packets Length Total"]

            exp = client.get(f"/api/pcap/export/{job_id}")
            assert exp.status_code == 200
            assert "URG Flag Count" in exp.text

            # 2. ARP-only PCAP -> compatibility gate blocks predictions
            arp_pcap = Path(tmpdir) / "arp_only.pcap"
            wrpcap(str(arp_pcap), [Ether() / ARP(pdst="192.168.1.1")])
            up2 = client.post(
                "/api/pcap/upload",
                files={"file": ("arp_only.pcap", arp_pcap.read_bytes(), "application/octet-stream")},
            )
            job2 = up2.json()["job_id"]
            for _ in range(20):
                st2 = client.get(f"/api/pcap/status/{job2}").json()
                if st2["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.1)
            assert st2["status"] == "completed"
            assert st2["extracted_flows"] == 0
            assert st2["predictions_allowed"] is False


def test_replay_lifecycle() -> None:
    with TestClient(app) as client:
        st = client.post(
            "/api/replay/start",
            json={"speed_flows_per_sec": 50, "batch_size": 10, "max_flows": 30},
        )
        assert st.status_code == 200
        time.sleep(0.4)
        cur = client.get("/api/replay/status").json()
        assert cur["processed_count"] > 0
        assert cur["mode"] == "SIMULATION / DATASET REPLAY"

        p = client.post("/api/replay/pause").json()
        assert p["status"] in {"paused", "completed"}
        s = client.post("/api/replay/stop").json()
        assert s["status"] in {"stopped", "completed"}
