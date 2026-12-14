import io
import zipfile
from contextlib import asynccontextmanager
import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
import numpy as np

from src.inference.pipeline import EdgeInspectionPipeline

pipeline_instance: EdgeInspectionPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline_instance
    pipeline_instance = EdgeInspectionPipeline()
    yield
    pipeline_instance = None


app = FastAPI(
    title="Edge Visual Defect Inspection Microservice",
    description="Sub-second dual-branch industrial surface QC API (PatchCore INT8 + YOLO INT8)",
    version="1.0.0",
    lifespan=lifespan,
)


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid or corrupted image file.")
    return img


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "healthy",
        "runtime_mode": pipeline_instance.runtime_mode if pipeline_instance else "initializing",
        "execution_provider": "CPUExecutionProvider / OpenVINO CPU",
    }


@app.post("/predict/single")
async def predict_single(
    file: UploadFile = File(...),
    anomaly_threshold: float = Form(0.55),
    conf_threshold: float = Form(0.35),
    overlay_alpha: float = Form(0.45),
) -> dict:
    try:
        raw_bytes = await file.read()
        image_bgr = decode_image_bytes(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    result = pipeline_instance.inspect(
        image_bgr=image_bgr,
        anomaly_threshold=anomaly_threshold,
        conf_threshold=conf_threshold,
        overlay_alpha=overlay_alpha,
        include_images=True,
    )
    result["filename"] = file.filename
    return result


@app.post("/predict/batch")
async def predict_batch(
    archive: UploadFile = File(...),
    anomaly_threshold: float = Form(0.55),
    conf_threshold: float = Form(0.35),
) -> dict:
    raw_zip = await archive.read()
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    records = []
    latencies = []
    class_counts: dict[str, int] = {}

    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            for member in zf.namelist():
                if member.startswith("__MACOSX") or not any(member.lower().endswith(ext) for ext in valid_exts):
                    continue
                img_bytes = zf.read(member)
                try:
                    image_bgr = decode_image_bytes(img_bytes)
                except ValueError:
                    continue

                res = pipeline_instance.inspect(
                    image_bgr=image_bgr,
                    anomaly_threshold=anomaly_threshold,
                    conf_threshold=conf_threshold,
                    include_images=False,
                )
                latencies.append(res["latency_ms"]["total_ms"])
                detected_labels = [d["class_name"] for d in res["detections"]]
                for lbl in detected_labels:
                    class_counts[lbl] = class_counts.get(lbl, 0) + 1

                records.append({
                    "filename": member.split("/")[-1],
                    "status": res["status"],
                    "disposition_reason": res["disposition_reason"],
                    "anomaly_score": res["anomaly_score"],
                    "defect_count": res["defect_count"],
                    "detected_classes": ", ".join(detected_labels) if detected_labels else "none",
                    "total_latency_ms": res["latency_ms"]["total_ms"],
                })
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid ZIP archive.")

    if not records:
        raise HTTPException(status_code=400, detail="No valid images found inside ZIP archive.")

    total_inspected = len(records)
    rejected = sum(1 for r in records if r["status"] == "REJECT")
    passed = total_inspected - rejected

    return {
        "summary": {
            "total_inspected": total_inspected,
            "passed": passed,
            "rejected": rejected,
            "yield_rate_pct": round((passed / total_inspected) * 100.0, 2),
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            "defect_class_distribution": class_counts,
        },
        "records": records,
    }
