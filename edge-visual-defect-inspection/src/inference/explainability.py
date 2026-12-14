import cv2
import numpy as np


def render_anomaly_heatmap(
    image_bgr: np.ndarray,
    anomaly_map: np.ndarray,
    alpha: float = 0.45,
    contour_thresh: float = 0.65,
) -> np.ndarray:
    """Blends normalized [0, 1] pixel anomaly map onto input image and outlines defect zones."""
    h, w = image_bgr.shape[:2]
    norm_map = np.clip(anomaly_map, 0.0, 1.0)
    resized_map = cv2.resize(norm_map, (w, h), interpolation=cv2.INTER_CUBIC)

    heatmap_uint8 = np.uint8(255 * resized_map)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(image_bgr, 1.0 - alpha, heatmap_color, alpha, 0)

    # Highlight severe localized anomaly contours in bright yellow
    binary_mask = (resized_map >= contour_thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, contours, -1, (0, 255, 255), thickness=2)

    return blended


def render_defect_cam_overlay(
    image_bgr: np.ndarray,
    detections: list[dict],
    alpha: float = 0.40,
) -> np.ndarray:
    """
    Generates a spatial activation saliency overlay focused on detected defect regions
    combined with crisp bounding boxes and confidence labels.
    """
    h, w = image_bgr.shape[:2]
    saliency_canvas = np.zeros((h, w), dtype=np.float32)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_energy = cv2.GaussianBlur(np.sqrt(grad_x**2 + grad_y**2), (21, 21), 0)
    if edge_energy.max() > 0:
        edge_energy /= edge_energy.max()

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        conf = float(det["confidence"])
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)

        yy, xx = np.mgrid[0:bh, 0:bw]
        cx, cy = bw / 2.0, bh / 2.0
        gaussian = np.exp(-(((xx - cx) ** 2) / (2 * (0.35 * bw) ** 2) + ((yy - cy) ** 2) / (2 * (0.35 * bh) ** 2)))
        region_saliency = np.clip(0.65 * gaussian + 0.35 * edge_energy[y1:y2, x1:x2], 0.0, 1.0) * conf
        saliency_canvas[y1:y2, x1:x2] = np.maximum(saliency_canvas[y1:y2, x1:x2], region_saliency)

    cam_uint8 = np.uint8(255 * np.clip(saliency_canvas, 0.0, 1.0))
    cam_color = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_INFERNO)
    annotated = cv2.addWeighted(image_bgr, 1.0 - alpha, cam_color, alpha, 0) if detections else image_bgr.copy()

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = f"{det['class_name']} {det['confidence']:.2f}"
        color = (0, 65, 255)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = max(y1 - 8, th + 6)
        cv2.rectangle(annotated, (x1, label_y - th - 6), (x1 + tw + 8, label_y + 2), color, -1)
        cv2.putText(annotated, label, (x1 + 4, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return annotated
