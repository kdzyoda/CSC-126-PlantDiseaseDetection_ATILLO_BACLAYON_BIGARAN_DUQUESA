# Plant Disease Detection Using YOLOv8s

**CSC 126 - Graphics and Visual Computing (Section HXIJ1)**  
Final Project | 1st Semester, SY. 2026 - 2027  
Caraga State University - College of Computing and Information Sciences  

**Group Members:**
- **ATILLO, Sheina Mae P.**
- **BACLAYON, Rubie Jane H.**
- **BIGARAN, Queenith Jean G.**
- **DUQUESA, Khizha Rhizhane C.**

**Instructor:** ALA-AN, Princess Beverly R.

---

## Project Overview
This project develops, trains, and evaluates a **YOLOv8s** object detection model to detect and classify **27 plant leaf and disease classes**. Beyond standard benchmark validation on Google Colab, the trained `best.pt` weights were evaluated on **26 unseen student-captured rural field files** (23 `.jpg` photos and 3 `.mp4` videos) to document authentic deployment behavior, hardware speed differences, and real-world limitations.

---

## Dataset
- **Source:** [Plant Disease Detection Image Dataset (v2)](https://universe.roboflow.com/classification-ptfwn/plant_disease_detection-6woyn/dataset/2) (1,394 images, **CC BY 4.0**)
- **Forked Version:** `v1-csc126-augmented` (YOLOv8 format)
- **Preprocessing:** Auto-Orient, Resize (Stretch to `640x640`)
- **Augmentations (3x):** Horizontal Flip, Vertical Flip, 90° Rotate (Clockwise & Counter-Clockwise), Brightness (`±15%`)
- **Split (3,345 Total Images, 27 Classes):**
  - `train`: 2,927 images (88%)
  - `valid`: 279 images (8%)
  - `test`: 139 images (4%)

---

## Model Training & Validation (Google Colab Tesla T4)
- **Architecture:** `YOLOv8s` (`129` layers, `11,146,049` parameters, `28.7 GFLOPs` → fused `72` layers, `28.5 GFLOPs`, `best.pt` = `22.5 MB` / `21.49 MiB`)
- **Configuration:** `epochs=40`, `batch=16`, `imgsz=640`, `AdamW(lr=0.000323, momentum=0.9)`, `patience=15`, `close_mosaic=10`, `AMP` enabled (`0.479` hours)
- **Standalone Validation (`best.pt` on 279 images, 891 instances):**
  - **Precision (P):** `0.8900`
  - **Recall (R):** `0.7786`
  - **mAP50:** `0.8275`
  - **mAP50-95:** `0.644`
  - **Inference Speed:** `9.72 ms/image` (NVIDIA Tesla T4 GPU)

---

## Student-Captured Rural Field Testing & Findings
- **Test Set:** `26` unseen local media files (`23` `.jpg` + `3` `.mp4`) in `student_test_media/`
- **Local CPU Speed:** `55.0 ms/image` (~18 FPS on 26-item run)
- **Detection Log:** `runs/predict/student_test_results.csv` (`12,749` rows)
- **Key Authentic Observations:**
  1. **Species-Level Domain Shift:** Temperate PlantDoc classes (`Cherry leaf`, `Blueberry leaf`, `Apple leaf`, `grape leaf black rot`) triggered on local tropical/rural leaves (e.g., cassava) absent from the 27 training classes.
  2. **Orientation & Background Sensitivity:** Dried leaves on white paper (`101145.jpg`) yielded `NO_DETECTION`, whereas reframing the same specimen (`101136.jpg`) produced `Apple Scab Leaf` (`0.92`, `0.83`).
  3. **Missed Non-Training Pathologies:** Severe insect chewing holes (`100745.jpg`), central chlorosis (`100628.jpg`), and dark necrotic rot (`100843.jpg`, `103238.jpg`, `103424.jpg`) were missed or labeled healthy.
  4. **Per-Class NMS Overlap (`agnostic_nms=False`):** Mutually exclusive species boxes overlapped on single leaves (`100603.jpg`, `101233.jpg`).
  5. **Video Temporal Flicker:** Frame-by-frame inference caused class switching across all 3 `.mp4` videos.

---

## Repository Structure
- `config.py`, `preflight.py`, `train_model.py`, `infer_test.py` — End-to-end YOLOv8 training, validation, and field inference scripts
- `CSC126_Final_Project_Documentation.docx` / `.pdf` — Final Project Documentation
- `CSC126_YouTube_Video_Script.pdf` — Presentation & Observation Script
- `runs/detect/train/` — Training plots (`results_chart.png`, `labels.jpg`, `val_batch0_pred.jpg`) & `weights/best.pt`
- `runs/predict/student_test/` & `runs/predict/student_test_results.csv` — Annotated field predictions & structured CSV log
- `student_test_media/` — Unseen student-captured rural photos and videos
