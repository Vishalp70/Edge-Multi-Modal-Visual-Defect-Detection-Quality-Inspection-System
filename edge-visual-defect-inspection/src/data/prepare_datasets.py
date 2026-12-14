import argparse
import random
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
import cv2
import numpy as np

NEU_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def convert_voc_xml_to_yolo(xml_path: Path, class_map: dict[str, int]) -> list[str]:
    """Converts Pascal VOC XML bounding box annotations (NEU-DET) to normalized YOLO format."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    w = float(size.find("width").text)
    h = float(size.find("height").text)

    yolo_lines = []
    for obj in root.findall("object"):
        cls_name = obj.find("name").text.strip()
        if cls_name not in class_map:
            continue
        cls_id = class_map[cls_name]
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        cx = ((xmin + xmax) / 2.0) / w
        cy = ((ymin + ymax) / 2.0) / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    return yolo_lines


def prepare_neu_det_splits(raw_dir: str, output_dir: str = "./datasets/NEU-DET", seed: int = 42) -> None:
    """Organizes raw NEU-DET IMAGES/ and ANNOTATIONS/ into 80/10/10 YOLO train/val/test splits."""
    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    img_dir = raw_path / "IMAGES"
    ann_dir = raw_path / "ANNOTATIONS"

    if not img_dir.exists() or not ann_dir.exists():
        raise FileNotFoundError(f"Expected IMAGES/ and ANNOTATIONS/ inside {raw_path}")

    class_map = {name: idx for idx, name in enumerate(NEU_CLASSES)}
    all_images = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])

    random.seed(seed)
    random.shuffle(all_images)

    n = len(all_images)
    splits = {
        "train": all_images[: int(0.8 * n)],
        "val": all_images[int(0.8 * n) : int(0.9 * n)],
        "test": all_images[int(0.9 * n) :],
    }

    for split_name, files in splits.items():
        (out_path / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_path / "labels" / split_name).mkdir(parents=True, exist_ok=True)

        for img_file in files:
            xml_file = ann_dir / f"{img_file.stem}.xml"
            if not xml_file.exists():
                continue
            yolo_labels = convert_voc_xml_to_yolo(xml_file, class_map)
            shutil.copy2(img_file, out_path / "images" / split_name / img_file.name)
            (out_path / "labels" / split_name / f"{img_file.stem}.txt").write_text("\n".join(yolo_labels))

    print(f"[SUCCESS] NEU-DET formatted into YOLO splits at {out_path} ({n} total images).")


def generate_synthetic_inspection_samples(sample_dir: str = "./datasets/samples") -> None:
    """Generates synthetic metallic surface images (clean & scratched/pitted) + batch ZIP for immediate UI testing."""
    out_dir = Path(sample_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    generated_files = []

    for i in range(6):
        # Create brushed metallic texture background
        base = rng.normal(145, 8, (512, 512)).astype(np.float32)
        base = cv2.GaussianBlur(base, (15, 1), 0)
        img = np.clip(np.stack([base, base, base], axis=-1), 0, 255).astype(np.uint8)

        if i % 2 == 0:
            name = f"steel_strip_clean_{i+1}.jpg"
        else:
            name = f"steel_strip_defect_{i+1}.jpg"
            # Draw simulated hairline scratch & surface pit anomaly
            cv2.line(img, (90 + i * 20, 110), (390, 340 - i * 15), (45, 45, 50), thickness=3)
            cv2.circle(img, (260, 220), 18, (60, 55, 55), thickness=-1)

        file_path = out_dir / name
        cv2.imwrite(str(file_path), img)
        generated_files.append(file_path)

    zip_path = out_dir / "sample_batch_inspection.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in generated_files:
            zf.write(fp, arcname=fp.name)

    print(f"[SUCCESS] Generated {len(generated_files)} test frames and {zip_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-neu-dir", type=str, default=None, help="Path to raw NEU-DET directory")
    parser.add_argument("--generate-samples", action="store_true", help="Generate synthetic test images & ZIP")
    args = parser.parse_args()

    if args.raw_neu_dir:
        prepare_neu_det_splits(args.raw_neu_dir)
    if args.generate_samples or not args.raw_neu_dir:
        generate_synthetic_inspection_samples()
