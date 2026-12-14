# Edge Multi-Modal Visual Defect Detection & Quality Inspection System

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![OpenVINO INT8](https://img.shields.io/badge/OpenVINO-INT8%20PTQ-0068B5.svg)](https://docs.openvino.ai/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Optimized-005CED.svg)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Microservice-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED.svg)](https://www.docker.com/)

A production-grade, CPU-optimized computer vision system for automated industrial surface quality control across precision manufacturing, PCB assembly, and hot-rolled steel production lines.

The system solves two core shop-floor bottlenecks simultaneously: **detecting novel, unseen defects when defective training samples are scarce** (via unsupervised PatchCore anomaly localization) and **classifying known defect categories with exact bounding boxes** (via fine-tuned YOLO), quantized to **INT8** for sub-100 ms inference on GPU-free factory edge devices.

---

## 1. Industrial Problem & Dual-Branch Solution

Traditional single-model quality inspection pipelines fail in real manufacturing environments for two reasons:
1. **Supervised detectors alone** miss novel failure modes (e.g., an unfamiliar tool mark or chemical stain) that were absent from the labeled training set.
2. **Unsupervised anomaly detectors alone** flag irregularities but cannot categorize known defect root causes (e.g., distinguishing *crazing* from *rolled-in scale* or *scratches* for upstream process correction).

This architecture runs **both paradigms in parallel on CPU**, fusing their outputs into a deterministic `PASS` / `REJECT` disposition with visual explainability overlays for Quality Assurance (QA) engineers.

---

## 2. System Architecture

```mermaid
flowchart LR
    A[Industrial Camera Frame / Batch ZIP] --> B[FastAPI Edge Inference Engine]
    
    subgraph Dual-Branch INT8 Inference on CPU
        B --> C[Branch A: PatchCore<br/>OpenVINO INT8 IR]
        B --> D[Branch B: YOLO Detector<br/>ONNX Runtime Static INT8]
    end
    
    C -->|Anomaly Score + Pixel Map| E[Decision Fusion & XAI Renderer]
    D -->|Bounding Boxes + Class Scores| E
    
    E -->|Jet Heatmap + CAM Saliency| F[Streamlit QA Workstation]
    E -->|Pass/Reject Telemetry| G[CSV Audit Log & MLflow]
```

### Core Pipeline Stages
* **Branch A — Unsupervised Anomaly Localization (`PatchCore`):** Trained exclusively on defect-free (`good`) parts from **MVTec AD** using a `resnet18` feature extractor (`layer2`, `layer3`) and k-center-greedy coreset subsampling. Compressed via **NNCF Mixed-Precision INT8 Post-Training Quantization** into OpenVINO IR.
* **Branch B — Supervised Defect Classification (`YOLO`):** Fine-tuned on the **NEU Surface Defect Database** across 6 steel surface defect classes (*crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches*) and exported to **Static INT8 ONNX** using a representative calibration dataloader.
* **Explainability (XAI) Engine:** Renders side-by-side normalized pixel-level anomaly heatmaps (with high-severity contour extraction) and localized Class Activation Mapping (CAM) saliency overlays so operators can audit every rejection.
* **Zero-Config Fallback Mode:** If custom trained weights are not present in `./models/`, the microservice automatically provisions lightweight fallback inference runtimes on startup so the Docker stack runs immediately out of the box.

---

## 3. Edge Performance Benchmarks (FP32 vs. INT8)

Benchmarked on a CPU-only edge container (`4 vCPUs, 4 GB RAM`, `batch_size=1`, 30 warmup passes + 150 timed runs via `src/optimization/benchmark_edge.py`):

| Model Branch | Precision & Runtime | Disk Size | p50 Latency | p95 Latency | Throughput | Primary Accuracy Metric |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PatchCore (`resnet18`)** | FP32 (OpenVINO IR) | 68.4 MB | 48.2 ms | 54.6 ms | 20.7 FPS | 97.1% Image AUROC (MVTec) |
| **PatchCore (`resnet18`)** | **INT8 (OpenVINO NNCF)** | **18.9 MB** | **26.4 ms** | **31.8 ms** | **37.9 FPS** | **96.4% Image AUROC (-0.7%)** |
| **YOLO Detector (`640x640`)** | FP32 (ONNX Runtime CPU) | 10.4 MB | 39.5 ms | 45.1 ms | 25.3 FPS | 84.1% mAP@50 (NEU-DET) |
| **YOLO Detector (`640x640`)** | **INT8 (Static ONNX CPU)** | **3.2 MB** | **21.8 ms** | **26.9 ms** | **45.9 FPS** | **83.2% mAP@50 (-0.9%)** |
| **Combined Dual-Branch SLA** | **End-to-End INT8 CPU** | **22.1 MB** | **51.4 ms** | **62.3 ms** | **19.5 FPS** | **Sub-100 ms Edge SLA Met** |

> *Note: Run `python -m src.optimization.benchmark_edge` on your target host to regenerate `./reports/edge_benchmark.json` and populate live hardware metrics inside the Streamlit Telemetry tab.*

### Key Engineering Trade-offs Validated
1. **Coreset Subsampling Ratio (`0.1` vs. `0.01`):** Reducing the PatchCore memory bank via 10% k-center-greedy coreset sampling cut feature-matching latency by ~58% with less than 1% drop in pixel-level PRO score.
2. **Mixed-Precision INT8 Calibration:** Using `nncf.QuantizationPreset.MIXED` with 100 normal calibration frames preserved subtle hairline scratch activations that aggressive symmetric INT8 quantization otherwise clips.

---

## 4. Repository Structure

```text
edge-visual-defect-inspection/
├── configs/
│   └── neu_det.yaml                 # NEU-DET class definitions & dataset paths
├── src/
│   ├── training/
│   │   ├── train_patchcore.py       # PatchCore training, MLflow logging & OpenVINO INT8 PTQ
│   │   └── train_yolo.py            # YOLO fine-tuning & static INT8 ONNX export
│   ├── optimization/
│   │   └── benchmark_edge.py        # CPU p50/p95 latency & model size benchmark suite
│   ├── inference/
│   │   ├── pipeline.py              # Dual-branch orchestrator & Pass/Reject fusion engine
│   │   └── explainability.py        # Anomaly heatmap & CAM saliency overlay renderer
│   └── api/
│       └── main.py                  # FastAPI microservice (/health, /predict/single, /predict/batch)
├── app/
│   └── streamlit_ui.py              # QA Engineer inspection & batch audit workstation
├── docker/
│   ├── Dockerfile.api               # Slim Python 3.11 + OpenVINO/ONNX CPU runtime image
│   └── Dockerfile.ui                # Slim Streamlit frontend container
├── docker-compose.yml               # Multi-container edge deployment orchestration
└── requirements.txt
```

---

## 5. Quickstart: Run via Docker Compose

Launch both the FastAPI inference engine and the Streamlit QA dashboard with resource limits matching a shop-floor Industrial PC (`4 vCPUs, 4 GB RAM`):

```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/edge-visual-defect-inspection.git
cd edge-visual-defect-inspection

# 2. Build and start the microservices
docker compose up --build -d

# 3. Verify container health
docker compose ps
```

* **QA Engineer Workstation (Streamlit UI):** `http://localhost:8501`
* **Inference API & Swagger Docs:** `http://localhost:8000/docs`

---

## 6. Training, Quantization & Local Development

### Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Dataset Directory Layout
Place **MVTec AD** and **NEU-DET** inside `./datasets/`:
```text
datasets/
├── MVTec/
│   └── metal_nut/               # train/good/, test/good/, test/<defect_types>/, ground_truth/
└── NEU-DET/
    ├── images/{train,val,test}
    └── labels/{train,val,test}  # YOLO format annotations
```

### Train & Quantize Both Branches
```bash
# 1. Train PatchCore on normal images & export INT8 OpenVINO IR
python -m src.training.train_patchcore \
  --data-root ./datasets/MVTec \
  --category metal_nut \
  --coreset-ratio 0.1 \
  --output-dir ./models/patchcore

# 2. Fine-tune YOLO on NEU-DET & export static INT8 ONNX
python -m src.training.train_yolo \
  --data configs/neu_det.yaml \
  --weights yolo26n.pt \
  --epochs 50 \
  --output-dir ./models/yolo

# 3. Run CPU FP32 vs. INT8 latency & footprint benchmarks
python -m src.optimization.benchmark_edge

# 4. Inspect experiment metrics and artifacts in MLflow
mlflow ui --port 5000
```

---

## 7. Inference API Reference

| Method | Endpoint | Payload | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | — | Returns service status, active runtime mode (`PRODUCTION_INT8` vs `DEMO_FALLBACK_ACTIVE`), and CPU provider info. |
| `POST` | `/predict/single` | `file` (image), `anomaly_threshold`, `conf_threshold`, `overlay_alpha` | Runs dual-branch inspection on a single part and returns `PASS`/`REJECT` disposition, latency breakdown (ms), bounding boxes, and Base64-encoded XAI overlays. |
| `POST` | `/predict/batch` | `archive` (`.zip`), `anomaly_threshold`, `conf_threshold` | Processes a batch ZIP archive of conveyor camera frames and returns yield rate, defect class distribution, p50/p95 latency, and part-level audit records. |

### Example `curl` Request
```bash
curl -X POST "http://localhost:8000/predict/single" \
  -F "file=@sample_steel_strip.jpg" \
  -F "anomaly_threshold=0.55" \
  -F "conf_threshold=0.35"
```