# CEP — Network Intrusion Detection & Explainability Dashboard

An interactive, full-stack Cybersecurity Event Prediction (CEP) dashboard demonstrating an optimized **Top-10 Random Forest** model trained on **CIC-DDoS2019** for detecting Distributed Denial of Service (DDoS) attacks, featuring genuine **SHAP TreeExplainer** global/local explainability, CSV batch inference, Scapy-based PCAP/PCAPNG flow extraction with compatibility validation, and a progressive dataset replay simulator.

> **Scope Note:** This application is a research and portfolio demonstration. PCAP Analyzer processes uploaded capture files offline, and Traffic Replay streams recorded CIC-DDoS2019 test flows—neither monitors live network interfaces.

## Live Deployment (Render)

- **Dashboard:** https://cep-nids-dashboard.onrender.com
- **Backend API Docs:** https://cep-nids-api.onrender.com/docs
- **Blueprint:** [render.yaml](render.yaml) (Note: Render free-tier services may take ~30–60s to wake from idle cold start.)

---

## Architecture

```
CEP-RF-/
├── backend/                     # FastAPI REST API
│   ├── config.py                # Env-based paths, limits, CORS
│   ├── main.py                  # App entrypoint & lifespan model/SHAP loading
│   ├── schemas.py               # Pydantic request/response contracts
│   ├── routers/                 # Modular API endpoints (health, model, dataset, predict, explain, pcap, replay)
│   └── services/
│       ├── model_service.py     # Frozen Top-10 RF loader & Phase 3 training-median preprocessing
│       ├── reports_service.py   # Reads verified JSON/CSV artifacts from reports/
│       ├── shap_service.py      # Genuine SHAP TreeExplainer (global & local waterfall/narrative)
│       ├── pcap_service.py      # Scapy PCAP/PCAPNG parser, 5-tuple flows, compatibility gate
│       └── replay_service.py    # Progressive replay over data/processed/phase3/test.parquet
├── frontend/                    # React + Vite + Tailwind CSS + Recharts + Lucide + Axios
│   └── src/
│       ├── api/client.js        # Centralized Axios API client
│       ├── components/          # Layout, StatCard, Loading/Error/Empty state views
│       └── pages/               # Overview, Traffic Analysis, PCAP Analyzer, SHAP, Dataset & Model, Traffic Replay
├── models/
│   └── rf_final_top_10.joblib   # Primary frozen Top-10 Random Forest model
├── reports/                     # Verified Phase 2/3/4 audit, preprocessing, tuning & evaluation reports
├── data/                        # Raw & Phase 3 processed CIC-DDoS2019 Parquet splits
├── src/                         # Original ML training, feature selection, tuning & evaluation scripts
└── tests/                       # Preprocessing & FastAPI backend integration tests
```

---

## Model Details (`models/rf_final_top_10.joblib`)

- **Algorithm:** `RandomForestClassifier` (Scikit-learn)
- **Dataset:** CIC-DDoS2019 (`125,170` training flows; `306,201` held-out test flows)
- **Class Mapping:** `0 = Benign`, `1 = Malicious (DDoS)`
- **Selected Top-10 Features (exact training order):**
  1. `URG Flag Count`
  2. `Bwd Packets/s`
  3. `Packet Length Min`
  4. `Bwd Packet Length Max`
  5. `Bwd Packet Length Mean`
  6. `Avg Bwd Segment Size`
  7. `Bwd Packets Length Total`
  8. `Init Bwd Win Bytes`
  9. `Fwd Packet Length Min`
  10. `Subflow Bwd Bytes`
- **Final Hyperparameters:** `n_estimators=300`, `max_depth=40`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features='sqrt'`, `criterion='gini'`, `bootstrap=False`, `random_state=42`
- **Untouched Test Set Performance (`reports/final_evaluation/final_post_ht_top_10_results.json`):**
  - **Accuracy:** `97.70%`
  - **Precision:** `99.97%` (`84` false positives)
  - **Recall:** `97.27%` (`247,853` true positives)
  - **F1-Score:** `98.60%`
  - **ROC-AUC:** `99.52%`
  - **Timing & Throughput:** `0.6333s` (`predict`), `0.6275s` (`predict_proba`), `1.2608s` (combined), `~483,536 flows/sec` (`2.07 µs/flow`), `2.67s` training fit time

---

## Dashboard Features

1. **Overview:** Historical test-set KPIs, prediction vs. ground-truth distribution, three-way model comparison (`Baseline-65` vs `Top-10` vs `Random_12_07`), Gini feature importance, and confusion matrix heatmap.
2. **Traffic Analysis:** Drag-and-drop CSV upload, strict column validation, preview table, training-median imputation for `±Inf`/`NaN`, prediction summary & distribution chart, searchable/sortable table, optional ground-truth evaluation (when `Label` is present), and CSV export. Includes a 40-flow sample CSV download.
3. **PCAP Analyzer:** Offline `.pcap` / `.pcapng` upload (25 MB / 50,000 packet safeguard), background Scapy parsing, bidirectional 5-tuple flow grouping (with 120s timeout and TCP FIN/RST termination), feature preview, and CSV export. Model predictions are disabled for raw PCAPs pending exact CICFlowMeter feature parity validation.
4. **SHAP Explainability:** Genuine `shap.TreeExplainer` global feature importance (`Mean |SHAP|`), beeswarm/impact summary plot, and interactive per-flow local waterfall + plain-language narrative explanations.
5. **Dataset & Model:** CIC-DDoS2019 dataset audit summary, class & attack-category charts, feature reduction curve (`65 → 50 → 40 → 30 → 20 → 10`), 7-stage ML pipeline diagram, and final hyperparameter cards.
6. **Traffic Replay:** Explicitly labeled **SIMULATION / DATASET REPLAY** mode with Start, Pause, Resume, Stop, adjustable speed (`5–100 flows/s`), live cumulative chart, and scrolling prediction feed.

---

## Setup & Running Locally

### Prerequisites

- Python 3.10+ (tested on Python 3.14)
- Node.js 18+ and npm

### 1. Backend (FastAPI)

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8008 --reload
```

API documentation is available at `http://127.0.0.1:8008/docs`.

### 2. Frontend (React + Vite)

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser (Vite proxies `/api/*` requests to `http://127.0.0.1:8008`, or override via `VITE_API_TARGET`).

### 3. Running Tests

```bash
python -m pytest tests/ -v
```

---

## CSV Input Requirements

Uploaded CSVs must include the **exact 10 Top-10 feature column names** listed above. Missing columns are reported explicitly and predictions are blocked (no silent feature substitution). Non-finite values (`+Inf`, `-Inf`, `NaN`) are imputed using the **saved training-set medians** from `reports/preprocessing/preprocessing_metadata.json`—statistics are never computed from uploaded test data. If `Label` or `Label_binary` is included, a separate optional evaluation view is shown without mixing ground truth with model predictions.

## PCAP Processing Limitations

- The original CIC-DDoS2019 training tables were generated with **CICFlowMeter** (which reflects OS/NIC LRO/TSO coalescing up to 37,960 bytes and CICFlowMeter's exact state machine).
- The built-in Scapy extractor groups IPv4 TCP/UDP packets into bidirectional 5-tuple flows (120s timeout, TCP FIN/RST termination) and computes IP-derived L4 payload lengths and packet-level URG counts.
- Because matching column names do not guarantee identical calculations, **model predictions from Scapy-extracted PCAP features are disabled** until exact CICFlowMeter parity is validated. Parsing, flow extraction, feature previews, and CSV export remain fully functional; for model inference, use CSV uploads in **Traffic Analysis**.

## Future Scope

- Optional integration with a native CICFlowMeter service for bit-exact PCAP parity.
- Multi-class attack-family classification (`DrDoS_DNS`, `DrDoS_NTP`, `TFTP`, `Syn`, `UDP`, etc.) alongside binary detection.
- Docker Compose packaging for one-command deployment.
