"""
YOLOv8 Training & Validation Script for Plant Disease Detection.
Covers CSC 126 Rubric Instructions #5 & #6 (Model Training & Metrics).

Model Justification:
    YOLOv8s (Small) balances detection accuracy on small leaf lesions/spots
    with real-time inference speed suitable for Google Colab T4 GPUs.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

from config import BATCH_SIZE, DATA_YAML, EPOCHS, IMAGE_SIZE, MODEL_VARIANT, PATIENCE, RUNS_DIR


def train_and_evaluate(
    data_yaml: Path = DATA_YAML,
    model_variant: str = MODEL_VARIANT,
    epochs: int = EPOCHS,
    imgsz: int = IMAGE_SIZE,
    batch: int = BATCH_SIZE,
) -> Path:
    """Train YOLOv8 on the dataset and validate best.pt metrics."""
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset config not found at {data_yaml}. Run preflight.py first."
        )

    print(f"Loading base weights: {model_variant}")
    model = YOLO(model_variant)

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=PATIENCE,
        project=str(RUNS_DIR / "detect"),
        name="plant_disease_yolov8s",
        exist_ok=True,
        plots=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights saved to: {best_weights}")

    # Validate using final best.pt weights (Rubric Instruction #6)
    best_model = YOLO(str(best_weights))
    metrics = best_model.val(data=str(data_yaml), imgsz=imgsz)

    print("\n=== Validation Metrics Summary (best.pt) ===")
    print(f"  Precision (P) : {metrics.box.mp:.4f}")
    print(f"  Recall    (R) : {metrics.box.mr:.4f}")
    print(f"  mAP50         : {metrics.box.map50:.4f}")
    print(f"  mAP50-95      : {metrics.box.map:.4f}")
    print(f"  Inference Spd : {metrics.speed.get('inference', 0.0):.2f} ms/image")
    return best_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and validate YOLOv8 plant disease model.")
    parser.add_argument("--data", type=Path, default=DATA_YAML, help="Path to data.yaml")
    parser.add_argument("--model", type=str, default=MODEL_VARIANT, help="YOLOv8 variant (n, s, m, l, x)")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Training epochs (20-50 recommended)")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE, help="Input image size")
    parser.add_argument("--batch", type=int, default=BATCH_SIZE, help="Batch size")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(
        data_yaml=args.data,
        model_variant=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
