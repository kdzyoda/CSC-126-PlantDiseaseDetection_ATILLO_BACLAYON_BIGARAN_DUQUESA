"""
CSC 126 - Graphics and Visual Computing (1st Semester, 2026-2027)
Central Configuration & Dataset Attribution

Group Members: ATILLO, BACLAYON, BIGARAN, DUQUESA
"""

from pathlib import Path

PROJECT_META = {
    "course": "CSC 126 - Graphics and Visual Computing",
    "institution": "Caraga State University (CSU-Main Campus)",
    "group_members": ["ATILLO", "BACLAYON", "BIGARAN", "DUQUESA"],
    "dataset_name": "Plant Disease Detection Image Dataset (v2)",
    "dataset_url": "https://universe.roboflow.com/classification-ptfwn/plant_disease_detection-6woyn/dataset/2",
    "dataset_license": "CC BY 4.0",
}

# Directory layout (relative to project root)
ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"
TEST_MEDIA_DIR = ROOT_DIR / "student_test_media"
RUNS_DIR = ROOT_DIR / "runs"

# Model & training defaults (Rubric Instruction #5: 20-50 epochs)
MODEL_VARIANT = "yolov8s.pt"  # Small variant: stronger on small leaf lesions than yolov8n
EPOCHS = 40
IMAGE_SIZE = 640
BATCH_SIZE = 16
CONF_THRESHOLD = 0.25
PATIENCE = 15
