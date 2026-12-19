"""
Preflight environment check and YOLOv8 dataset structure validator.
Covers CSC 126 Rubric Instruction #4 (Dataset Download & Structure Exploration).
"""

from pathlib import Path
import importlib
import sys

from config import DATA_YAML, DATASET_DIR, PROJECT_META


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def check_dependencies() -> bool:
    """Verify required packages and report GPU/CPU device status."""
    required = ["ultralytics", "torch", "cv2", "yaml"]
    all_ok = True
    print("=== 1. Environment & Dependency Check ===")
    print(f"Python: {sys.version.split()[0]}")
    for pkg in required:
        try:
            importlib.import_module(pkg)
            print(f"  [OK] {pkg}")
        except ImportError:
            print(f"  [MISSING] {pkg}  -> run: pip install -r requirements.txt")
            all_ok = False

    try:
        import torch

        if torch.cuda.is_available():
            print(f"  [GPU] {torch.cuda.get_device_name(0)}")
        else:
            print("  [CPU] No CUDA GPU detected (use Google Colab T4 GPU for faster training)")
    except ImportError:
        pass
    return all_ok


def count_split(split_dir: Path) -> tuple[int, int, int]:
    """Return (image_count, label_count, empty_label_count) for a YOLOv8 split folder."""
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    if not images_dir.exists():
        return 0, 0, 0

    images = [p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    labels = list(labels_dir.glob("*.txt")) if labels_dir.exists() else []
    empty_labels = sum(1 for lbl in labels if lbl.stat().st_size == 0)
    return len(images), len(labels), empty_labels


def validate_dataset(data_yaml_path: Path = DATA_YAML) -> bool:
    """Validate YOLOv8 data.yaml, class names, and train/valid/test folder integrity."""
    print("\n=== 2. YOLOv8 Dataset Structure Validation ===")
    print(f"Project: {PROJECT_META['dataset_name']} ({PROJECT_META['dataset_license']})")

    if not data_yaml_path.exists():
        print(f"  [WAITING] data.yaml not found at: {data_yaml_path}")
        print("  -> Export your forked Roboflow dataset in YOLOv8 format into ./dataset/")
        return False

    try:
        import yaml
    except ImportError:
        print("  [MISSING] pyyaml is required to parse data.yaml -> run: pip install -r requirements.txt")
        return False

    with data_yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = cfg.get("names", [])
    nc = cfg.get("nc", len(names))
    print(f"  [OK] data.yaml loaded | Classes (nc={nc}): {names}")

    total_images = 0
    for split_key, folder_name in [("train", "train"), ("val", "valid"), ("test", "test")]:
        split_path = DATASET_DIR / folder_name
        if not split_path.exists() and split_key in cfg:
            candidate = (data_yaml_path.parent / str(cfg[split_key])).resolve()
            split_path = candidate.parent if candidate.name == "images" else candidate

        imgs, lbls, empty = count_split(split_path)
        total_images += imgs
        status = "OK" if imgs > 0 and imgs == lbls else "CHECK"
        print(f"  [{status}] {folder_name:<5} -> images: {imgs:>4}, labels: {lbls:>4}, empty_labels: {empty}")

    print(f"  Total images found: {total_images}")
    return total_images > 0


if __name__ == "__main__":
    deps_ok = check_dependencies()
    data_ok = validate_dataset()
    if deps_ok and data_ok:
        print("\nPreflight passed! Ready to run: python train_model.py")
    else:
        print("\nPreflight incomplete. Resolve the [MISSING] or [WAITING] items above.")
