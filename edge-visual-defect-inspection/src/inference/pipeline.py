import base64
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import openvino as ov

from src.inference.explainability import render_anomaly_heatmap, render_defect_cam_overlay

NEU_DET_CLASSES = {
    0: "crazing",
    1: "inclusion",
    2: "patches",
    3: "pitted_surface",
    4: "rolled-in_scale",
    5: "scratches",
}


def encode_bgr_to_base64(image_bgr: np.ndarray) -> str:
    _, buffer = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return base64.b64encode(buffer).decode("utf-8")


class EdgeInspectionPipeline:
    """
    Dual-branch CPU-optimized edge quality inspection engine:
      - Branch A: OpenVINO INT8 PatchCore (unsupervised anomaly localization)
      - Branch B: ONNX Runtime INT8 YOLO (supervised multi-class defect detection)
    """

    def __init__(
        self,
        patchcore_xml: str = "./models/patchcore/patchcore_int8.xml",
        yolo_onnx: str = "./models/yolo/yolo_defect_int8.onnx",
    ) -> None:
        self.patchcore_path = Path(patchcore_xml)
        self.yolo_path = Path(yolo_onnx)
        self.runtime_mode = "PRODUCTION_INT8"

        self.ov_core = ov.Core()
        self.patchcore_compiled = None
        self.yolo_session = None
        self.class_names = NEU_DET_CLASSES

        self._load_models()

    def _load_models(self) -> None:
        if self.patchcore_path.exists():
            ov_model = self.ov_core.read_model(str(self.patchcore_path))
            self.patchcore_compiled = self.ov_core.compile_model(ov_model, "CPU")
        else:
            self.runtime_mode = "DEMO_FALLBACK_ACTIVE"

        if not self.yolo_path.exists():
            self.yolo_path.parent.mkdir(parents=True, exist_ok=True)
            from ultralytics import YOLO
            fallback_model = YOLO("yolo11n.pt")
            exported = fallback_model.export(format="onnx", imgsz=640, simplify=True)
            Path(exported).replace(self.yolo_path)
            self.class_names = fallback_model.names
            self.runtime_mode = "DEMO_FALLBACK_ACTIVE"

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.yolo_session = ort.InferenceSession(
            str(self.yolo_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.yolo_input_name = self.yolo_session.get_inputs()[0].name

    def _run_patchcore(self, image_bgr: np.ndarray) -> tuple[float, np.ndarray, float]:
        t0 = time.perf_counter()
        if self.patchcore_compiled is not None:
            rgb = cv2.cvtColor(cv2.resize(image_bgr, (256, 256)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            tensor = np.transpose((rgb - mean) / std, (2, 0, 1))[None, ...]

            outputs = self.patchcore_compiled([tensor])
            raw_map = list(outputs.values())[0].squeeze()
            norm_map = (raw_map - raw_map.min()) / (raw_map.max() - raw_map.min() + 1e-8)
            score = float(np.percentile(norm_map, 99.5))
        else:
            gray = cv2.cvtColor(cv2.resize(image_bgr, (256, 256)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            blur = cv2.GaussianBlur(gray, (15, 15), 0)
            residual = np.abs(gray - blur)
            norm_map = np.clip(residual / (np.percentile(residual, 99) + 1e-6), 0.0, 1.0)
            score = float(np.clip(np.mean(np.sort(norm_map.flatten())[-250:]) * 1.15, 0.0, 0.99))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return round(score, 4), norm_map, round(latency_ms, 2)

    def _run_yolo(self, image_bgr: np.ndarray, conf_thresh: float = 0.35) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        orig_h, orig_w = image_bgr.shape[:2]
        img_size = 640

        rgb = cv2.cvtColor(cv2.resize(image_bgr, (img_size, img_size)), cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

        raw_out = self.yolo_session.run(None, {self.yolo_input_name: blob})[0]
        detections = self._decode_yolo_output(raw_out, orig_w, orig_h, img_size, conf_thresh)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return detections, round(latency_ms, 2)

    def _decode_yolo_output(
        self, raw_out: np.ndarray, orig_w: int, orig_h: int, img_size: int, conf_thresh: float
    ) -> list[dict]:
        """Handles both YOLO26 NMS-free [1, 300, 6] and standard YOLO [1, 4+C, 8400] tensors."""
        preds = raw_out[0]
        scale_x, scale_y = orig_w / img_size, orig_h / img_size
        results = []

        if preds.ndim == 2 and preds.shape[1] == 6:
            for row in preds:
                score = float(row[4])
                if score < conf_thresh:
                    continue
                cls_id = int(row[5])
                x1 = int(np.clip(row[0] * scale_x, 0, orig_w))
                y1 = int(np.clip(row[1] * scale_y, 0, orig_h))
                x2 = int(np.clip(row[2] * scale_x, 0, orig_w))
                y2 = int(np.clip(row[3] * scale_y, 0, orig_h))
                results.append({
                    "class_id": cls_id,
                    "class_name": self.class_names.get(cls_id, f"defect_{cls_id}"),
                    "confidence": round(score, 4),
                    "bbox": [x1, y1, x2, y2],
                })
            return results

        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes_xywh, scores, class_ids = [], [], []
        for row in preds:
            class_scores = row[4:]
            cls_id = int(np.argmax(class_scores))
            score = float(class_scores[cls_id])
            if score >= conf_thresh:
                cx, cy, bw, bh = row[:4]
                x = int((cx - bw / 2.0) * scale_x)
                y = int((cy - bh / 2.0) * scale_y)
                w = int(bw * scale_x)
                h = int(bh * scale_y)
                boxes_xywh.append([x, y, w, h])
                scores.append(score)
                class_ids.append(cls_id)

        if not boxes_xywh:
            return []

        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_thresh, iou_threshold=0.45)
        for idx in np.array(indices).flatten():
            x, y, w, h = boxes_xywh[idx]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(orig_w, x + w), min(orig_h, y + h)
            cls_id = class_ids[idx]
            results.append({
                "class_id": cls_id,
                "class_name": self.class_names.get(cls_id, f"defect_{cls_id}"),
                "confidence": round(scores[idx], 4),
                "bbox": [x1, y1, x2, y2],
            })
        return results

    def inspect(
        self,
        image_bgr: np.ndarray,
        anomaly_threshold: float = 0.55,
        conf_threshold: float = 0.35,
        overlay_alpha: float = 0.45,
        include_images: bool = True,
    ) -> dict:
        t_start = time.perf_counter()

        anomaly_score, anomaly_map, patchcore_ms = self._run_patchcore(image_bgr)
        detections, yolo_ms = self._run_yolo(image_bgr, conf_thresh=conf_threshold)

        is_anomalous = anomaly_score >= anomaly_threshold
        has_known_defect = len(detections) > 0

        if is_anomalous and has_known_defect:
            status, reason = "REJECT", "KNOWN_DEFECT_AND_ANOMALY"
        elif has_known_defect:
            status, reason = "REJECT", "KNOWN_SURFACE_DEFECT"
        elif is_anomalous:
            status, reason = "REJECT", "NOVEL_SURFACE_ANOMALY"
        else:
            status, reason = "PASS", "WITHIN_SPEC"

        payload = {
            "status": status,
            "disposition_reason": reason,
            "runtime_mode": self.runtime_mode,
            "anomaly_score": anomaly_score,
            "anomaly_threshold": anomaly_threshold,
            "defect_count": len(detections),
            "detections": detections,
            "latency_ms": {
                "patchcore_ms": patchcore_ms,
                "yolo_ms": yolo_ms,
                "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            },
        }

        if include_images:
            heatmap_img = render_anomaly_heatmap(image_bgr, anomaly_map, alpha=overlay_alpha)
            cam_img = render_defect_cam_overlay(image_bgr, detections, alpha=overlay_alpha)
            payload["visuals_b64"] = {
                "original": encode_bgr_to_base64(image_bgr),
                "anomaly_heatmap": encode_bgr_to_base64(heatmap_img),
                "cam_overlay": encode_bgr_to_base64(cam_img),
            }

        return payload
