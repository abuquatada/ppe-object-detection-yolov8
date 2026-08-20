<div align="center">

# 🦺 PPE & Safety Helmet Object Detection (YOLOv8)

### An Experimental Computer Vision Study on Personal Protective Equipment Detection & Industrial Compliance

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FF5722.svg?style=flat&logo=yolo&logoColor=white)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

<p align="center">
  <b>A research and exploratory side-project investigating transfer learning with YOLOv8s for detecting safety hardhats, high-visibility vests, and compliance infractions in industrial imagery.</b>
</p>

</div>

---

## 📌 Project Overview

This repository documents an end-to-end computer vision workflow for detecting Personal Protective Equipment (PPE) in construction and industrial settings. Using **YOLOv8s** and a multi-class Roboflow dataset, the objective was to explore how effectively single-stage object detectors identify safety gear compliance and infractions under real-world visual variations.

> ⚠️ **Technical Disclaimer:**  
> This is an **exploratory research side-project** and should **not** be deployed as a life-safety or certified industrial compliance system. As detailed in the [Limitations & Error Analysis](#-limitations--error-analysis) section, performance varies across classes due to data distribution constraints.

---

## 🏷️ Dataset & Target Classes

The dataset encompasses industrial and construction scenes annotated for standard safety gear and safety infractions:

| Class | Type | Expected Behavior |
| :--- | :--- | :--- |
| `Hardhat` | PPE | Worker wearing protective hardhat |
| `NO-Hardhat` | Infraction | Worker head exposed without hardhat |
| `Safety Vest` | PPE | High-visibility vest or jacket |
| `NO-Safety Vest` | Infraction | Worker torso without high-visibility gear |
| `Person` | Base Object | Worker bounding box |
| `Safety Cone` | Environment | Safety demarcation cones |

---

## 📊 Training Setup & Diagnostics

### Model Configuration:
- **Architecture:** YOLOv8s (Small) pretrained on COCO
- **Input Resolution:** `640 x 640`
- **Training Duration:** 50 epochs
- **Framework:** Ultralytics YOLOv8 / PyTorch

### Confusion Matrix & Validation Predictions:
The training pipeline outputs diagnostic artifacts to evaluate classification accuracy and confusion patterns:

<div align="center">
  <img src="results/confusion_matrix.png" alt="Confusion Matrix" width="600"/>
  <p><i>Figure 1: Confusion Matrix generated during model validation.</i></p>
</div>

<div align="center">
  <img src="results/val_batch0_pred.jpg" alt="Validation Batch Predictions" width="700"/>
  <p><i>Figure 2: Validation batch ground-truth annotations vs model predictions.</i></p>
</div>

---

## 🔍 Limitations & Error Analysis

Documenting model failure modes and dataset constraints is critical for practical ML engineering:

1. **Severe Class Imbalance:**
   - Dominant classes (`Hardhat`, `Person`, `Safety Vest`) achieve strong recall and localization.
   - Rare classes (such as infraction categories with very few validation instances) yield high metric volatility. Aggregate mAP numbers can be misleading when support for certain classes is under 10 samples.
2. **Scale & Occlusion Challenges:**
   - Small or distant heads (< 25px in height) experience higher false-negative rates for hardhat classification.
   - Severe occlusions (e.g. workers behind scaffolding or machinery) can cause missed detections or fragmented bounding boxes.
3. **Color & Context False Positives:**
   - Brightly colored non-safety clothing (e.g. yellow t-shirts) can occasionally be misclassified as `Safety Vest`.
   - Low-light or backlit outdoor scenes reduce distinction between dark hair and dark hardhats.

---

## 📁 Repository Structure

```
yolov/
│
├── README.md                           # Project documentation & error analysis
│
├── notebooks/
│   └── ppe_object_detection.ipynb      # Main pipeline notebook (setup, training, eval, inference)
│
├── results/
│   ├── confusion_matrix.png            # Model confusion matrix
│   ├── val_batch0_pred.jpg             # Validation batch predictions preview
│   └── sample_predictions/             # Qualitative sample prediction gallery
│
├── src/
│   └── predict.py                      # Standalone CLI inference script
│
├── requirements.txt                    # Project dependencies
├── .gitignore                          # Excludes heavy weights, runs/, and caches
└── LICENSE                             # MIT Open Source License
```

---

## 🚀 Getting Started

### 1. Installation

Clone the repository and install required packages:

```bash
git clone https://github.com/your-username/yolov.git
cd yolov

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Running Inference via CLI

Use `src/predict.py` to run predictions on individual images, folders, or video files:

```bash
# Run prediction on a single image
python src/predict.py --weights runs/detect/train/weights/best.pt --source path/to/image.jpg --conf 0.30

# Run prediction on a video file
python src/predict.py --weights runs/detect/train/weights/best.pt --source path/to/video.mp4 --conf 0.35 --save
```

### 3. Running the Notebook

To replicate the training and diagnostic pipeline:

```bash
jupyter notebook notebooks/ppe_object_detection.ipynb
```

> **Security Note:** Never commit personal API tokens to version control. Pass credentials via environment variables:
> ```bash
> export ROBOFLOW_API_KEY="your_api_key_here"
> ```

---

## 💡 Key Engineering Takeaways

- **Data Quality over Model Tuning:** In multi-class industrial safety detection, balanced dataset curation and negative mining provide greater accuracy gains than hyperparameter tuning alone.
- **Metric Criticality:** Always examine per-class support and confusion matrices rather than relying exclusively on aggregate mAP50.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
