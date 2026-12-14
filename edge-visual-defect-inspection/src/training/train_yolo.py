import argparse
import shutil
from pathlib import Path
import mlflow
from ultralytics import YOLO


def train_and_export_yolo(
    data_yaml: str = "configs/neu_det.yaml",
    base_weights: str = "yolo26n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    output_dir: str = "./models/yolo",
) -> None:
    mlflow.set_experiment("tata-edge-defect-detection")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Fallback gracefully to yolo11n.pt if yolo26n checkpoint is unavailable
    try:
        model = YOLO(base_weights)
    except Exception:
        print(f"[INFO] {base_weights} not found locally, falling back to yolo11n.pt")
        model = YOLO("yolo11n.pt")

    with mlflow.start_run(run_name="yolo_surface_defect_detector"):
        mlflow.log_params({
            "base_weights": base_weights,
            "epochs": epochs,
            "imgsz": imgsz,
            "dataset": data_yaml,
        })

        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=16,
            project=output_dir,
            name="train_run",
            exist_ok=True,
            hsv_h=0.01,
            hsv_s=0.2,
            hsv_v=0.3,
            fliplr=0.5,
            flipud=0.5,
            mosaic=0.8,
        )

        best_pt = Path(output_dir) / "train_run" / "weights" / "best.pt"
        best_model = YOLO(str(best_pt))

        # Export FP32 ONNX for benchmarking
        fp32_onnx = best_model.export(format="onnx", imgsz=imgsz, simplify=True)
        shutil.copy(fp32_onnx, Path(output_dir) / "yolo_defect_fp32.onnx")

        # Export Static INT8 ONNX using calibration dataset
        int8_onnx = best_model.export(
            format="onnx",
            imgsz=imgsz,
            int8=True,
            data=data_yaml,
            simplify=True,
        )
        final_int8_path = Path(output_dir) / "yolo_defect_int8.onnx"
        shutil.copy(int8_onnx, final_int8_path)

        if hasattr(results, "results_dict"):
            for k, v in results.results_dict.items():
                clean_key = k.replace("(", "").replace(")", "").replace("/", "_")
                mlflow.log_metric(clean_key, float(v))

        print(f"[SUCCESS] Quantized INT8 ONNX model exported to {final_int8_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="configs/neu_det.yaml")
    parser.add_argument("--weights", type=str, default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--output-dir", type=str, default="./models/yolo")
    args = parser.parse_args()
    train_and_export_yolo(args.data, args.weights, args.epochs, output_dir=args.output_dir)
