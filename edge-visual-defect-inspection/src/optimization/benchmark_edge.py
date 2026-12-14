import json
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import openvino as ov


def benchmark_onnx_cpu(model_path: str, input_shape: tuple = (1, 3, 640, 640), warmup: int = 30, runs: int = 150) -> dict:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 4
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    dummy_input = np.random.randn(*input_shape).astype(np.float32)

    for _ in range(warmup):
        session.run(None, {input_name: dummy_input})

    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.array(latencies_ms)
    size_mb = path.stat().st_size / (1024 * 1024)

    return {
        "model": path.name,
        "runtime": "ONNX Runtime CPU",
        "size_mb": round(size_mb, 2),
        "mean_ms": round(float(np.mean(lat_arr)), 2),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "throughput_fps": round(1000.0 / float(np.mean(lat_arr)), 1),
    }


def benchmark_openvino_cpu(xml_path: str, input_shape: tuple = (1, 3, 256, 256), warmup: int = 30, runs: int = 150) -> dict:
    path = Path(xml_path)
    if not path.exists():
        raise FileNotFoundError(f"OpenVINO XML not found: {xml_path}")

    core = ov.Core()
    compiled = core.compile_model(core.read_model(str(path)), "CPU")
    dummy_input = np.random.randn(*input_shape).astype(np.float32)

    for _ in range(warmup):
        compiled([dummy_input])

    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        compiled([dummy_input])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.array(latencies_ms)
    bin_path = path.with_suffix(".bin")
    size_mb = (path.stat().st_size + (bin_path.stat().st_size if bin_path.exists() else 0)) / (1024 * 1024)

    return {
        "model": path.name,
        "runtime": "OpenVINO CPU",
        "size_mb": round(size_mb, 2),
        "mean_ms": round(float(np.mean(lat_arr)), 2),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "throughput_fps": round(1000.0 / float(np.mean(lat_arr)), 1),
    }


def run_benchmark_suite(output_json: str = "./reports/edge_benchmark.json") -> dict:
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    report = {}

    for label, path in [
        ("patchcore_int8", "./models/patchcore/patchcore_int8.xml"),
    ]:
        if Path(path).exists():
            report[label] = benchmark_openvino_cpu(path)
            print(f"[{label}] {report[label]}")

    for label, path in [
        ("yolo_fp32", "./models/yolo/yolo_defect_fp32.onnx"),
        ("yolo_int8", "./models/yolo/yolo_defect_int8.onnx"),
    ]:
        if Path(path).exists():
            report[label] = benchmark_onnx_cpu(path)
            print(f"[{label}] {report[label]}")

    with open(output_json, "w") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    run_benchmark_suite()
