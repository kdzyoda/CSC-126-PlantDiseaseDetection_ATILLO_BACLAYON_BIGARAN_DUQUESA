"""
Inference & Error-Analysis Script for Student-Captured Images and Videos.
Covers CSC 126 Rubric Instruction #7 (Testing the Trained Model on New Data).
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

from config import CONF_THRESHOLD, IMAGE_SIZE, RUNS_DIR, TEST_MEDIA_DIR

DEFAULT_WEIGHTS = RUNS_DIR / "detect" / "train" / "weights" / "best.pt"


def run_inference(
    weights_path: Path = DEFAULT_WEIGHTS,
    source_path: Path = TEST_MEDIA_DIR,
    conf: float = CONF_THRESHOLD,
    imgsz: int = IMAGE_SIZE,
) -> Path:
    """Run best.pt on unseen student-captured media and log predictions to CSV."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained weights not found at: {weights_path}")
    if not source_path.exists():
        raise FileNotFoundError(
            f"Test media path not found at: {source_path}. Place captured photos/videos there."
        )

    model = YOLO(str(weights_path))
    output_dir = RUNS_DIR / "predict"
    results = model.predict(
        source=str(source_path),
        conf=conf,
        imgsz=imgsz,
        save=True,
        save_conf=True,
        project=str(output_dir),
        name="student_test",
        exist_ok=True,
    )

    csv_path = output_dir / "student_test_results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
    except PermissionError:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = output_dir / f"student_test_results_{stamp}.csv"
        print(f"Warning: default CSV is locked (close Excel). Writing to {csv_path.name} instead.")
        csv_file = csv_path.open("w", newline="", encoding="utf-8")

    with csv_file as f:
        writer = csv.writer(f)
        writer.writerow(["source_file", "class_name", "confidence", "x1", "y1", "x2", "y2", "status"])

        for res in results:
            file_name = Path(res.path).name
            if res.boxes is None or len(res.boxes) == 0:
                writer.writerow([file_name, "NONE", "0.0000", "", "", "", "", "NO_DETECTION"])
                continue

            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                cls_name = res.names.get(cls_id, str(cls_id))
                score = float(box.conf[0].item())
                x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                writer.writerow([file_name, cls_name, f"{score:.4f}", x1, y1, x2, y2, "DETECTED"])

    print(f"Annotated outputs saved under: {output_dir / 'student_test'}")
    print(f"Structured confidence/error log saved to: {csv_path}")
    return csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on student-captured test data.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to best.pt")
    parser.add_argument("--source", type=Path, default=TEST_MEDIA_DIR, help="Image, video, or folder")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE, help="Inference image size")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(
        weights_path=args.weights,
        source_path=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
    )
