import base64
import io
import json
import os
from pathlib import Path
import pandas as pd
from PIL import Image
import requests
import streamlit as st

API_URL = os.getenv("INFERENCE_API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="EdgeVision QA | Industrial Defect Inspection",
    layout="wide",
    initial_sidebar_state="expanded",
)


def b64_to_pil(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


# --- Sidebar Controls ---
st.sidebar.title("EdgeVision QA Controls")
try:
    health = requests.get(f"{API_URL}/health", timeout=2).json()
    st.sidebar.success(f"API Online | {health.get('runtime_mode')}")
except Exception:
    st.sidebar.error("API Offline — Start FastAPI backend")

anomaly_thresh = st.sidebar.slider("Anomaly Sensitivity Threshold", 0.10, 0.95, 0.55, 0.05)
conf_thresh = st.sidebar.slider("Defect Detection Confidence", 0.10, 0.95, 0.35, 0.05)
overlay_alpha = st.sidebar.slider("XAI Heatmap Opacity", 0.10, 0.85, 0.45, 0.05)

st.title("Industrial Surface Quality Inspection System")
st.caption("Dual-Branch Edge Inference: Unsupervised PatchCore (OpenVINO INT8) + Supervised Defect Detector (ONNX INT8)")

tab_live, tab_batch, tab_telemetry = st.tabs([
    "Live Single-Part Inspection",
    "Conveyor Batch Audit (ZIP)",
    "Edge Hardware & Quantization Telemetry",
])

# --- TAB 1: Live Single Inspection ---
with tab_live:
    uploaded_img = st.file_uploader(
        "Upload surface inspection image (steel strip, PCB, precision metal component)",
        type=["jpg", "jpeg", "png", "bmp"],
    )

    if uploaded_img is not None:
        with st.spinner("Running INT8 dual-branch edge inference..."):
            resp = requests.post(
                f"{API_URL}/predict/single",
                files={"file": (uploaded_img.name, uploaded_img.getvalue(), uploaded_img.type)},
                data={
                    "anomaly_threshold": anomaly_thresh,
                    "conf_threshold": conf_thresh,
                    "overlay_alpha": overlay_alpha,
                },
                timeout=30,
            )

        if resp.status_code == 200:
            data = resp.json()
            status = data["status"]

            if status == "REJECT":
                st.error(f"DISPOSITION: REJECT — {data['disposition_reason']}")
            else:
                st.success(f"DISPOSITION: PASS — {data['disposition_reason']}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Anomaly Score", f"{data['anomaly_score']:.3f}", f"Thresh: {anomaly_thresh:.2f}")
            m2.metric("Known Defects Found", data["defect_count"])
            m3.metric("Total Edge Latency", f"{data['latency_ms']['total_ms']} ms", "SLA: <100 ms")
            m4.metric("Branch Breakdown", f"{data['latency_ms']['patchcore_ms']} / {data['latency_ms']['yolo_ms']} ms", "PatchCore / YOLO")

            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(b64_to_pil(data["visuals_b64"]["original"]), caption="1. Raw Camera Frame", use_container_width=True)
            with c2:
                st.image(b64_to_pil(data["visuals_b64"]["anomaly_heatmap"]), caption="2. PatchCore Pixel Anomaly Heatmap", use_container_width=True)
            with c3:
                st.image(b64_to_pil(data["visuals_b64"]["cam_overlay"]), caption="3. Defect Bounding Box & CAM Saliency", use_container_width=True)

            if data["detections"]:
                st.subheader("Localized Defect Detections")
                st.dataframe(pd.DataFrame(data["detections"]), use_container_width=True)
        else:
            st.error(f"Inference error: {resp.text}")

# --- TAB 2: Batch ZIP Audit ---
with tab_batch:
    uploaded_zip = st.file_uploader("Upload ZIP archive of batch inspection frames", type=["zip"])
    if uploaded_zip is not None and st.button("Run Batch QA Audit", type="primary"):
        with st.spinner("Processing conveyor batch archive..."):
            resp = requests.post(
                f"{API_URL}/predict/batch",
                files={"archive": (uploaded_zip.name, uploaded_zip.getvalue(), "application/zip")},
                data={"anomaly_threshold": anomaly_thresh, "conf_threshold": conf_thresh},
                timeout=120,
            )

        if resp.status_code == 200:
            batch_data = resp.json()
            summary = batch_data["summary"]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Parts Inspected", summary["total_inspected"])
            k2.metric("Pass Yield Rate", f"{summary['yield_rate_pct']}%", f"{summary['passed']} Passed")
            k3.metric("Rejected Parts", summary["rejected"])
            k4.metric("p95 Edge Latency", f"{summary['p95_latency_ms']} ms")

            if summary["defect_class_distribution"]:
                st.subheader("Defect Category Distribution")
                dist_df = pd.DataFrame(
                    list(summary["defect_class_distribution"].items()),
                    columns=["Defect Class", "Count"],
                ).set_index("Defect Class")
                st.bar_chart(dist_df)

            audit_df = pd.DataFrame(batch_data["records"])
            st.subheader("Part-Level QA Disposition Log")
            st.dataframe(audit_df, use_container_width=True)

            csv_bytes = audit_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download QA Audit Report (CSV)",
                data=csv_bytes,
                file_name="qa_batch_inspection_audit.csv",
                mime="text/csv",
            )
        else:
            st.error(f"Batch processing failed: {resp.text}")

# --- TAB 3: Edge Telemetry ---
with tab_telemetry:
    st.subheader("FP32 vs. INT8 Edge Quantization Benchmarks")
    bench_file = Path("./reports/edge_benchmark.json")
    if bench_file.exists():
        bench_data = json.loads(bench_file.read_text())
        st.dataframe(pd.DataFrame(bench_data).T, use_container_width=True)
    else:
        st.info("Run `python -m src.optimization.benchmark_edge` to populate live FP32 vs. INT8 CPU benchmarks.")
