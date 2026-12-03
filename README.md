# RoadVision AI
### Intelligent Road Damage Detection and Inspection Using Deep Learning

RoadVision AI is a computer vision research prototype that detects and localizes road surface damage in images and video footage using YOLO11 and SAHI (Sliced Aided Hyper Inference).

## Key Features

- **Multi-class detection:** Identifies four road damage categories.
- **Video inspection:** Processes video frame by frame.
- **Sliced inference:** Uses overlapping image tiles to help detect small road defects.
- **Visual comparison:** Generates side-by-side original and AI-annotated videos.
- **Detection reporting:** Provides frame-level detection summaries and CSV reports.

## Detected Damage Categories

1. Longitudinal Crack
2. Transverse Crack
3. Alligator Crack
4. Pothole

## Model Architecture

| Component | Configuration |
|---|---|
| Detection model | YOLO11n |
| Parameters | 2.59 million |
| Computational complexity | 6.5 GFLOPs |
| Training epochs | 20 |
| Input image size | 640 × 640 |
| Dataset | RDD2022 |

## Baseline Validation Results

| Metric | Score |
|---|---:|
| Precision | 47.06% |
| Recall | 28.11% |
| mAP@50 | 25.60% |
| mAP@50–95 | 14.43% |

These are preliminary validation results. The model still has missed detections and false positives, particularly for small or visually complex defects. SAHI-based inference is used to explore improved detection of smaller road damage regions.

## Technology Stack

- Python
- PyTorch
- Ultralytics YOLO11
- OpenCV
- SAHI
- NumPy
- Pandas
- Matplotlib
- Google Colab

## Project Workflow

1. Dataset preparation and annotation conversion.
2. YOLO11n model training.
3. Model validation and performance evaluation.
4. Image-based road damage detection.
5. Frame-by-frame video inference.
6. SAHI-based sliced detection.
7. Annotated video generation and detection reporting.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/RoadVision-AI-Intelligent-Road-Inspection.git
cd RoadVision-AI-Intelligent-Road-Inspection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Open the notebook

Open `RoadVision_AI.ipynb` using Google Colab or Jupyter Notebook.

**Note:** The dataset and trained model weights must be configured separately. They are not included in this repository.

## Limitations

- Detection performance depends on image quality, lighting, road conditions and training data.
- Some cracks may be missed, and false-positive detections may occur.
- The model has not been validated for production road inspection.
- SAHI increases the number of candidate detections but does not guarantee higher detection accuracy.

## Future Improvements

- Expand and improve road damage annotations.
- Improve recall and reduce false positives.
- Evaluate higher-resolution and tiled inference configurations.
- Integrate GPS-based localization and GIS visualization.
- Explore real-world road inspection applications.

## Project Status

**Research Prototype — Ongoing Development**

This project is intended for research and demonstration purposes, not as a replacement for professional pavement assessment.

## Author

**Md. Jisan Mashrafi**

Research interests: Computer Vision, Deep Learning, Efficient AI and Intelligent Infrastructure.
