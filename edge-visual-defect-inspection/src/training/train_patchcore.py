import argparse
from pathlib import Path
import mlflow
import nncf
import openvino as ov
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from anomalib.data import MVTec
from anomalib.deploy import ExportType
from anomalib.engine import Engine
from anomalib.models import Patchcore


def build_calibration_loader(data_root: str, category: str, image_size: int = 256) -> DataLoader:
    """Builds a representative dataloader of normal images for INT8 PTQ calibration."""
    train_good_dir = Path(data_root) / category / "train" / "good"
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(root=str(train_good_dir.parent), transform=transform)
    return DataLoader(dataset, batch_size=1, shuffle=False)


def train_and_quantize_patchcore(
    data_root: str = "./datasets/MVTec",
    category: str = "metal_nut",
    coreset_ratio: float = 0.1,
    output_dir: str = "./models/patchcore",
) -> None:
    mlflow.set_experiment("tata-edge-defect-detection")

    with mlflow.start_run(run_name=f"patchcore_{category}_coreset_{coreset_ratio}"):
        mlflow.log_params({
            "model": "PatchCore",
            "backbone": "resnet18",
            "category": category,
            "coreset_sampling_ratio": coreset_ratio,
            "image_size": 256,
        })

        datamodule = MVTec(
            root=data_root,
            category=category,
            image_size=(256, 256),
            train_batch_size=32,
            eval_batch_size=32,
            num_workers=4,
        )

        model = Patchcore(
            backbone="resnet18",
            layers=["layer2", "layer3"],
            coreset_sampling_ratio=coreset_ratio,
            num_neighbors=9,
        )

        engine = Engine(
            default_root_dir=output_dir,
            accelerator="auto",
            devices=1,
        )

        engine.fit(model=model, datamodule=datamodule)
        test_results = engine.test(model=model, datamodule=datamodule)

        if test_results:
            for k, v in test_results[0].items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k.replace("/", "_"), float(v))

        # 1. Export FP32 OpenVINO IR
        export_path = Path(output_dir) / "exported"
        engine.export(
            model=model,
            export_type=ExportType.OPENVINO,
            export_root=str(export_path),
        )

        fp32_xml = next(export_path.rglob("*.xml"))
        core = ov.Core()
        ov_model = core.read_model(str(fp32_xml))

        # 2. Apply NNCF INT8 Post-Training Quantization
        calib_loader = build_calibration_loader(data_root, category, image_size=256)
        calibration_dataset = nncf.Dataset(
            calib_loader, transform_func=lambda batch: batch[0].numpy()
        )
        quantized_ov_model = nncf.quantize(
            ov_model,
            calibration_dataset,
            preset=nncf.QuantizationPreset.MIXED,
            subset_size=100,
        )

        int8_xml_path = Path(output_dir) / "patchcore_int8.xml"
        ov.save_model(quantized_ov_model, str(int8_xml_path))

        fp32_size_mb = fp32_xml.with_suffix(".bin").stat().st_size / (1024 * 1024)
        int8_size_mb = int8_xml_path.with_suffix(".bin").stat().st_size / (1024 * 1024)
        mlflow.log_metrics({
            "fp32_weights_mb": round(fp32_size_mb, 2),
            "int8_weights_mb": round(int8_size_mb, 2),
        })
        print(f"[SUCCESS] PatchCore INT8 saved to {int8_xml_path} ({fp32_size_mb:.1f}MB -> {int8_size_mb:.1f}MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./datasets/MVTec")
    parser.add_argument("--category", type=str, default="metal_nut")
    parser.add_argument("--coreset-ratio", type=float, default=0.1)
    parser.add_argument("--output-dir", type=str, default="./models/patchcore")
    args = parser.parse_args()
    train_and_quantize_patchcore(args.data_root, args.category, args.coreset_ratio, args.output_dir)
