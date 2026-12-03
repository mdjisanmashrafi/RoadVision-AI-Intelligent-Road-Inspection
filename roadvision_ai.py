# =============================================================================
# ROADVISION AI — Intelligent Road Damage Detection
# =============================================================================
# Research prototype for detecting four pavement distress classes:
#   0: longitudinal_crack
#   1: transverse_crack
#   2: alligator_crack
#   3: pothole
#
# Model: YOLO11n (Ultralytics), trained on a subset of RDD2022.
# Video inference: SAHI (Slicing Aided Hyper Inference) for small-object recall.
#
# EXECUTION ORDER (Google Colab):
#   Section 1  -> Environment & dependency installation
#   Section 2  -> Global configuration
#   Section 3  -> Dataset acquisition & integrity checks
#   Section 4  -> Dataset visualisation
#   Section 5  -> Model training
#   Section 6  -> Model evaluation
#   Section 7  -> Single-image inference
#   Section 8  -> Video inference (frame-by-frame)
#   Section 9  -> Professional SAHI-annotated demo video
#   Section 10 -> Result export
#
# NOTES:
#   - All hard-coded Colab paths are centralised in `RoadVisionConfig`.
#   - No performance numbers are fabricated; all metrics come from
#     `model.val()` on the configured validation split.
#   - Streamlit/deployment code has been intentionally removed.
# =============================================================================


# =============================================================================
# SECTION 1 — ENVIRONMENT SETUP
# =============================================================================
# Installs every third-party library required by the pipeline and reports
# GPU availability. Running this cell once per Colab session is sufficient.
# =============================================================================

!pip install -q ultralytics huggingface_hub sahi

import importlib
import sys
import torch


def verify_environment() -> None:
    """Report Python, PyTorch and GPU availability for reproducibility."""
    print("=" * 60)
    print("ROADVISION AI — ENVIRONMENT REPORT")
    print("=" * 60)
    print(f"Python:        {sys.version.split()[0]}")
    print(f"PyTorch:       {torch.__version__}")
    print(f"CUDA build:    {torch.version.cuda}")
    print(f"GPU available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU device:    {torch.cuda.get_device_name(0)}")
        print(
            f"GPU memory:    "
            f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        )
    else:
        print("WARNING: No GPU detected.")
        print(
            "Enable Runtime -> Change runtime type -> GPU for reasonable "
            "training speed."
        )

    for module_name in ("ultralytics", "sahi", "huggingface_hub"):
        try:
            module = importlib.import_module(module_name)
            print(
                f"{module_name:15s} "
                f"{getattr(module, '__version__', 'unknown')}"
            )
        except ImportError as exc:
            print(f"ERROR importing {module_name}: {exc}")
            raise

    print("=" * 60)


verify_environment()


# =============================================================================
# SECTION 2 — GLOBAL CONFIGURATION
# =============================================================================
# Every path, hyperparameter and inference setting is declared once here.
# Adjust this block to relocate datasets, models or outputs without touching
# downstream code.
# =============================================================================

import os
import shutil
import random
import time
import subprocess
import zipfile
import socket
from pathlib import Path
from dataclasses import dataclass, field
from typing import List
from collections import Counter


@dataclass(frozen=True)
class RoadVisionConfig:
    """Immutable configuration for the entire RoadVision AI pipeline."""

    # ---- Dataset source (Hugging Face mirror of RDD2022) -------------------
    hf_repo_id: str = "ilyes2027/RDD2022"
    hf_repo_type: str = "dataset"
    hf_local_dir: str = "/content/RDD2022"
    # Only download shard_000 to keep Colab runtime manageable.
    hf_allow_patterns: tuple = (
        "data/data.yaml",
        "data/images/train/shard_000/*",
        "data/labels/train/shard_000/*",
        "data/images/valid/shard_000/*",
        "data/labels/valid/shard_000/*",
    )

    # ---- Persistent storage (Google Drive) --------------------------------
    drive_mount_point: str = "/content/drive"
    project_root: str = "/content/drive/MyDrive/RoadVision_AI"
    data_root: str = "/content/drive/MyDrive/RoadVision_AI/data"
    runs_root: str = "/content/drive/MyDrive/RoadVision_AI/runs"
    yaml_path: str = "/content/drive/MyDrive/RoadVision_AI/roadvision.yaml"

    # ---- Class definitions ------------------------------------------------
    class_names: List[str] = field(
        default_factory=lambda: [
            "longitudinal_crack",
            "transverse_crack",
            "alligator_crack",
            "pothole",
        ]
    )

    # ---- Training hyperparameters ----------------------------------------
    base_weights: str = "yolo11n.pt"
    epochs: int = 20
    image_size: int = 640
    batch_size: int = 8
    patience: int = 5
    num_workers: int = 2
    run_name: str = "road_damage_detection"

    # ---- Inference defaults ----------------------------------------------
    image_conf: float = 0.25            # Standard image inference
    video_conf: float = 0.08            # Lower for video (more candidate recall)
    iou_threshold: float = 0.45         # NMS IoU for video pipeline
    max_detections: int = 100           # Cap per-frame detections

    # ---- SAHI sliced inference parameters --------------------------------
    # Smaller slices increase recall on small defects but cost runtime.
    slice_height: int = 320
    slice_width: int = 320
    overlap_ratio: float = 0.25
    postprocess_match_threshold: float = 0.45

    # ---- Video rendering settings ----------------------------------------
    slow_factor: float = 0.5            # 0.5 => half-speed playback
    panel_width: int = 960
    panel_height: int = 540
    header_height: int = 85

    # ---- Derived properties ----------------------------------------------
    @property
    def best_model_path(self) -> Path:
        """Absolute path to the trained YOLO11 best checkpoint."""
        return Path(self.runs_root) / self.run_name / "weights" / "best.pt"

    @property
    def results_dir(self) -> Path:
        """Directory containing evaluation plots for the trained run."""
        return Path(self.runs_root) / self.run_name


# Instantiate a single shared configuration object.
CONFIG = RoadVisionConfig()

# Bounding-box colours for the four classes (OpenCV BGR format).
CLASS_COLORS = {
    "longitudinal_crack": (57, 255, 20),   # Neon green
    "transverse_crack": (255, 255, 0),     # Neon cyan
    "alligator_crack": (255, 0, 255),      # Neon magenta
    "pothole": (0, 165, 255),              # Neon orange
}

print("Configuration loaded.")
print(f"  Project root:  {CONFIG.project_root}")
print(f"  Best model:    {CONFIG.best_model_path}")


# =============================================================================
# SECTION 3 — DATASET ACQUISITION & INTEGRITY CHECKS
# =============================================================================
# Downloads the dataset subset from Hugging Face, mirrors it to Google Drive
# for persistence, and verifies that every image has a corresponding label.
# =============================================================================

from huggingface_hub import snapshot_download
from google.colab import drive


def mount_drive() -> None:
    """Mount Google Drive (idempotent — safe to re-run)."""
    if not Path(CONFIG.drive_mount_point).exists():
        drive.mount(CONFIG.drive_mount_point)
    else:
        print(f"Drive already mounted at {CONFIG.drive_mount_point}")


def download_dataset() -> Path:
    """Download the RDD2022 subset shard from Hugging Face."""
    print(f"Downloading dataset from {CONFIG.hf_repo_id} ...")
    path = snapshot_download(
        repo_id=CONFIG.hf_repo_id,
        repo_type=CONFIG.hf_repo_type,
        local_dir=CONFIG.hf_local_dir,
        allow_patterns=list(CONFIG.hf_allow_patterns),
    )
    print(f"Dataset downloaded to: {path}")
    return Path(path)


def mirror_to_drive(source: Path) -> None:
    """Copy the downloaded dataset to Google Drive for persistence."""
    destination = Path(CONFIG.data_root)
    if not source.exists():
        raise FileNotFoundError(f"Source dataset not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, dirs_exist_ok=True)
    print(f"Dataset mirrored to Drive: {destination}")


def verify_dataset_structure() -> None:
    """Verify that train/valid image and label counts match and report gaps."""
    base = Path(CONFIG.data_root)

    for split in ("train", "valid"):
        image_dir = base / "images" / split
        label_dir = base / "labels" / split

        if not image_dir.exists() or not label_dir.exists():
            print(f"MISSING split directories for '{split}'")
            continue

        images = {
            p.stem for p in image_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
        labels = {p.stem for p in label_dir.rglob("*.txt")}

        print(f"\n{split.upper()}")
        print(f"  Images:                {len(images)}")
        print(f"  Labels:                {len(labels)}")
        print(f"  Images without labels: {len(images - labels)}")
        print(f"  Labels without images: {len(labels - images)}")
        missing = list(images - labels)[:5]
        if missing:
            print(f"  Example unlabeled images: {missing}")


def write_training_yaml() -> Path:
    """Write the Ultralytics dataset YAML used for training and validation."""
    yaml_path = Path(CONFIG.yaml_path)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    names_block = "\n".join(
        f"  {i}: {name}" for i, name in enumerate(CONFIG.class_names)
    )
    content = (
        f"path: {CONFIG.data_root}\n"
        f"train: images/train\n"
        f"val: images/valid\n\n"
        f"nc: {len(CONFIG.class_names)}\n"
        f"names:\n{names_block}\n"
    )
    yaml_path.write_text(content)
    print(f"YAML written to: {yaml_path}")
    return yaml_path


def report_class_distribution() -> None:
    """Count annotation occurrences per class in the training split."""
    label_dir = Path(CONFIG.data_root) / "labels" / "train"
    if not label_dir.exists():
        print("Training labels directory missing; skipping distribution report.")
        return

    counts = Counter()
    for label_file in label_dir.rglob("*.txt"):
        for line in label_file.read_text().splitlines():
            tokens = line.split()
            if tokens:
                counts[int(float(tokens[0]))] += 1

    print("\nTraining annotation distribution:")
    for idx, name in enumerate(CONFIG.class_names):
        print(f"  {name:20s} {counts.get(idx, 0)}")


# ---- Execute the dataset pipeline -------------------------------------------
mount_drive()
download_dataset()
mirror_to_drive(Path(CONFIG.hf_local_dir) / "data")
verify_dataset_structure()
write_training_yaml()
report_class_distribution()


# =============================================================================
# SECTION 4 — DATASET VISUALISATION
# =============================================================================
# Displays four random training images to sanity-check that data was mirrored
# correctly and looks as expected.
# =============================================================================

import matplotlib.pyplot as plt
from PIL import Image


def preview_training_images(sample_count: int = 4) -> None:
    """Render a grid of random training images for a visual sanity check."""
    image_dir = Path(CONFIG.data_root) / "images" / "train"
    images = list(image_dir.rglob("*.jpg"))
    if not images:
        print("No training images found; skipping preview.")
        return

    samples = random.sample(images, min(sample_count, len(images)))
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for ax, img_path in zip(axes.flat, samples):
        ax.imshow(Image.open(img_path))
        ax.set_title(img_path.name, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


preview_training_images()


# =============================================================================
# SECTION 5 — MODEL TRAINING
# =============================================================================
# Fine-tunes YOLO11n on the RDD2022 subset. Results (weights, curves, logs)
# are written to Google Drive so training survives Colab restarts.
#
# HYPERPARAMETER NOTES
#   epochs      : 20 is a short baseline; production training uses 50-150.
#   imgsz=640   : Standard YOLO resolution; balances accuracy and speed.
#   batch=8     : Fits comfortably in a free-tier Colab T4 GPU.
#   patience=5  : Early stopping if validation mAP does not improve.
# =============================================================================

from ultralytics import YOLO


def train_model() -> YOLO:
    """Train YOLO11n on the configured dataset and return the trained model."""
    if not Path(CONFIG.yaml_path).exists():
        raise FileNotFoundError(
            f"Dataset YAML missing: {CONFIG.yaml_path}. Run Section 3 first."
        )

    model = YOLO(CONFIG.base_weights)
    model.train(
        data=CONFIG.yaml_path,
        epochs=CONFIG.epochs,
        imgsz=CONFIG.image_size,
        batch=CONFIG.batch_size,
        patience=CONFIG.patience,
        device=0,
        workers=CONFIG.num_workers,
        project=CONFIG.runs_root,
        name=CONFIG.run_name,
        exist_ok=True,
    )
    print("\nTraining completed.")
    print(f"Best weights expected at: {CONFIG.best_model_path}")
    return model


train_model()


# =============================================================================
# SECTION 6 — MODEL EVALUATION
# =============================================================================
# Evaluates the trained checkpoint on the validation split using Ultralytics
# `model.val()`. Metrics are derived exclusively from real evaluation — nothing
# is hard-coded or fabricated.
#
# METRIC DEFINITIONS
#   Precision : TP / (TP + FP)   — how many detections are correct.
#   Recall    : TP / (TP + FN)   — how many true defects are caught.
#   mAP@50    : Mean average precision at IoU = 0.50.
#   mAP@50-95 : Mean AP averaged across IoU 0.50-0.95 (COCO convention).
# =============================================================================

import numpy as np
from IPython.display import display, Image as IPyImage


def evaluate_model() -> object:
    """Run validation and print overall, per-class and confusion metrics."""
    if not CONFIG.best_model_path.exists():
        raise FileNotFoundError(
            f"Trained weights not found: {CONFIG.best_model_path}. "
            "Run Section 5 first."
        )

    model = YOLO(str(CONFIG.best_model_path))
    metrics = model.val(
        data=CONFIG.yaml_path,
        plots=True,
        device=0,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("ROADVISION AI — VALIDATION RESULTS")
    print("=" * 60)
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")
    print(f"mAP@50    : {metrics.box.map50:.4f}")
    print(f"mAP@50-95 : {metrics.box.map:.4f}")

    print("\nPer-class results (precision, recall, mAP50, mAP50-95):")
    for row in metrics.box.class_result:
        print(f"  {row}")

    print("\nConfusion matrix:")
    print(
        np.array2string(
            metrics.confusion_matrix.matrix, precision=4, suppress_small=True
        )
    )
    print(f"Labels: {metrics.confusion_matrix.names}")
    print(f"\nArtifacts saved to: {metrics.save_dir}")
    return metrics


def display_evaluation_plots() -> None:
    """Display standard Ultralytics evaluation plots if available."""
    plot_dir = Path(CONFIG.results_dir)
    for filename in (
        "results.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "PR_curve.png",
        "F1_curve.png",
        "P_curve.png",
        "R_curve.png",
    ):
        path = plot_dir / filename
        if path.exists():
            print(f"\n{filename}")
            display(IPyImage(filename=str(path)))


evaluate_model()
display_evaluation_plots()


# =============================================================================
# SECTION 7 — SINGLE-IMAGE INFERENCE
# =============================================================================
# Runs the trained model on five random validation images and displays the
# annotated results. Useful for qualitative sanity checks.
#
# CONFIDENCE THRESHOLD (0.05 here) is deliberately permissive to expose low-
# confidence candidates. Production systems typically use 0.25-0.50.
# =============================================================================

def infer_on_random_validation_images(count: int = 5) -> None:
    """Run inference on random validation images and display annotations."""
    val_dir = Path(CONFIG.data_root) / "images" / "valid"
    image_files = list(val_dir.rglob("*.jpg"))
    if not image_files:
        print("No validation images found; skipping inference preview.")
        return

    model = YOLO(str(CONFIG.best_model_path))
    for image_path in random.sample(image_files, min(count, len(image_files))):
        result = model.predict(
            source=str(image_path),
            conf=0.05,
            verbose=False,
        )[0]

        print(
            f"\nImage: {image_path.name}  —  "
            f"Detections: {len(result.boxes)}"
        )
        display(IPyImage(data=result.plot()[:, :, ::-1]))


infer_on_random_validation_images()


# =============================================================================
# SECTION 8 — VIDEO INFERENCE (FRAME-BY-FRAME)
# =============================================================================
# Processes an uploaded/recorded road video one frame at a time, producing a
# side-by-side (original | annotated) video plus a CSV frame-level report.
#
# CONFIGURATION
#   CONFIDENCE  0.05  — permissive so low-confidence candidates are visible.
#   IoU 0.50          — NMS overlap threshold; reduces duplicate boxes.
#   imgsz 640         — Inference resolution; larger improves small defects
#                       but scales runtime quadratically.
#
# NOTE ON DUPLICATE DETECTIONS
#   Counting detections per frame double-counts a physical defect that appears
#   across multiple frames. Use CSV timestamps + spatial tracking for true
#   unique-defect counts.
# =============================================================================

import cv2
import pandas as pd
from IPython.display import Video


def render_frame_by_frame_video(
    input_video: str,
    output_raw: str = "/content/RoadVision_FrameByFrame.mp4",
    output_final: str = "/content/RoadVision_FrameByFrame_H264.mp4",
) -> pd.DataFrame:
    """Annotate each frame with YOLO detections and write a side-by-side video."""
    if not Path(input_video).exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")
    if not CONFIG.best_model_path.exists():
        raise FileNotFoundError(
            f"Trained weights not found: {CONFIG.best_model_path}"
        )

    model = YOLO(str(CONFIG.best_model_path))
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Downscale consistently so panels fit in the writer canvas.
    scale = min(1.0, CONFIG.image_size / width)
    out_w = int(width * scale) // 2 * 2
    out_h = int(height * scale) // 2 * 2

    writer = cv2.VideoWriter(
        output_raw,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w * 2, out_h),
    )

    records: list = []
    counts = Counter()
    detections_per_frame: list = []

    print(f"Processing {total_frames} frames ...")
    for frame_no in range(total_frames):
        ok, frame = cap.read()
        if not ok:
            break

        original = cv2.resize(frame, (out_w, out_h))
        result = model.predict(
            original,
            conf=CONFIG.video_conf,
            iou=CONFIG.iou_threshold,
            max_det=CONFIG.max_detections,
            imgsz=CONFIG.image_size,
            verbose=False,
        )[0]

        annotated = cv2.resize(result.plot(), (out_w, out_h))
        n_dets = len(result.boxes)
        detections_per_frame.append(n_dets)

        for box in result.boxes:
            class_id = int(box.cls[0].item())
            class_name = model.names[class_id]
            score = float(box.conf[0].item())
            counts[class_name] += 1
            records.append({
                "Frame": frame_no + 1,
                "Timestamp": round(frame_no / fps, 2),
                "Damage": class_name,
                "Confidence": round(score, 4),
            })

        combined = cv2.hconcat([original, annotated])
        cv2.rectangle(combined, (0, 0), (out_w * 2, 42), (25, 25, 25), -1)
        cv2.putText(
            combined,
            f"ORIGINAL | FRAME {frame_no + 1}/{total_frames}",
            (10, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            combined,
            f"ROADVISION AI | DETECTIONS: {n_dets}",
            (out_w + 10, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        writer.write(combined)

        if (frame_no + 1) % 25 == 0:
            print(
                f"  Frame {frame_no + 1}/{total_frames} | "
                f"detections: {n_dets}"
            )

    cap.release()
    writer.release()

    # Re-encode to H.264 so browsers/Colab can render the result.
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", output_raw,
            "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "fast", "-crf", "23",
            "-movflags", "+faststart", "-an", output_final,
        ],
        check=True,
    )

    df = pd.DataFrame(records)
    print("\n========== ROADVISION AI VIDEO RESULTS ==========")
    print(f"Frames processed:        {len(detections_per_frame)}")
    print(f"Total detections:        {len(records)}")
    print(
        f"Frames with detections:  "
        f"{sum(x > 0 for x in detections_per_frame)}"
    )
    print(
        f"Avg detections/frame:    "
        f"{sum(detections_per_frame) / max(len(detections_per_frame), 1):.2f}"
    )
    print(f"Category counts:         {dict(counts)}")

    df.to_csv("/content/RoadVision_Frame_Report.csv", index=False)
    display(Video(output_final, embed=True, width=1100))
    return df


# ---- Run frame-by-frame video inference ------------------------------------
# Set VIDEO_INPUT_PATH to any road video file present in the runtime.
VIDEO_INPUT_PATH = "/content/road_sample.mp4"

if Path(VIDEO_INPUT_PATH).exists():
    frame_report = render_frame_by_frame_video(VIDEO_INPUT_PATH)
else:
    print(
        f"Video not found at {VIDEO_INPUT_PATH}. "
        "Upload a road video and update VIDEO_INPUT_PATH, "
        "then re-run this cell."
    )


# =============================================================================
# SECTION 9 — PROFESSIONAL SAHI-ANNOTATED DEMO VIDEO
# =============================================================================
# Uses SAHI (Slicing Aided Hyper Inference) to split each frame into overlapping
# tiles, run YOLO on each tile, then merge predictions. This substantially
# improves recall for small defects (cracks) that a single full-frame pass
# would miss.
#
# WHY SAHI?
#   Full-frame YOLO inference at 640 px downsamples a 1080p frame ~2x,
#   shrinking thin cracks below detectable scale. Tiled inference preserves
#   native pixel resolution within each tile.
#
# DUPLICATE HANDLING
#   SAHI's NMS post-processing (`postprocess_type="NMS"`) removes duplicate
#   boxes between overlapping tiles using IoU matching. Increasing the IoU
#   threshold (e.g. 0.6) suppresses more duplicates but may merge adjacent
#   defects; 0.45 is a reasonable baseline.
# =============================================================================

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction


def _draw_detections(frame: np.ndarray, predictions: list) -> np.ndarray:
    """Draw neon bounding boxes with class/confidence labels on a frame."""
    annotated = frame.copy()
    glow_layer = frame.copy()
    h, w = annotated.shape[:2]

    for pred in predictions:
        x1, y1, x2, y2 = map(int, pred.bbox.to_xyxy())
        class_name = pred.category.name.lower()
        confidence = pred.score.value
        color = CLASS_COLORS.get(class_name, (57, 255, 20))

        # Clamp to frame bounds to avoid OpenCV errors on edge boxes.
        x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
        y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))
        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(glow_layer, (x1, y1), (x2, y2), color, 10)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

        label = f"{class_name.replace('_', ' ').upper()} {confidence:.2f}"
        font, scale, thick = cv2.FONT_HERSHEY_DUPLEX, 0.65, 2
        (tw, th), baseline = cv2.getTextSize(label, font, scale, thick)

        lx, ly = x1, y1 - 10
        if ly - th - 12 < 0:                       # No room above box
            ly = min(h - 5, y1 + th + 15)

        cv2.rectangle(
            annotated,
            (lx, max(0, ly - th - 12)),
            (min(w - 1, lx + tw + 12), min(h - 1, ly + baseline + 5)),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (lx + 6, ly),
            font,
            scale,
            (10, 10, 10),
            thick,
            cv2.LINE_AA,
        )

    # Blend glow + crisp image for a subtle neon effect.
    return cv2.addWeighted(glow_layer, 0.25, annotated, 0.75, 0)


def _make_header(
    frame_number: int, total_frames: int, detections: int
) -> np.ndarray:
    """Build a consistent dashboard-style header strip."""
    width = CONFIG.panel_width * 2
    header = np.full(
        (CONFIG.header_height, width, 3), (18, 18, 28), dtype=np.uint8
    )

    cv2.putText(
        header,
        "ROADVISION AI",
        (25, 36),
        cv2.FONT_HERSHEY_DUPLEX,
        1.0,
        (57, 255, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        header,
        "INTELLIGENT ROAD DAMAGE INSPECTION",
        (25, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    right = (
        f"FRAME {frame_number}/{total_frames}  |  "
        f"DETECTIONS: {detections}  |  "
        f"{int(1 / CONFIG.slow_factor)}x SPEED"
    )
    cv2.putText(
        header,
        right,
        (1050, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return header


def render_professional_demo(
    input_video: str,
    output_raw: str = "/content/RoadVision_AI_Professional_Raw.mp4",
    output_final: str = "/content/RoadVision_AI_Professional_Demo.mp4",
) -> None:
    """Render the full side-by-side SAHI-annotated demo video."""
    if not Path(input_video).exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")
    if not CONFIG.best_model_path.exists():
        raise FileNotFoundError(
            f"Trained weights not found: {CONFIG.best_model_path}"
        )

    print("Loading model for SAHI inference ...")
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(CONFIG.best_model_path),
        confidence_threshold=CONFIG.video_conf,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
    )

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_video}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    output_fps = max(8, source_fps * CONFIG.slow_factor)
    output_size = (
        CONFIG.panel_width * 2,
        CONFIG.panel_height + CONFIG.header_height,
    )

    writer = cv2.VideoWriter(
        output_raw,
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        output_size,
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create output video writer.")

    frame_number, total_detections = 0, 0
    print("Rendering professional demo video ...")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_number += 1

        result = get_sliced_prediction(
            frame,
            detection_model,
            slice_height=CONFIG.slice_height,
            slice_width=CONFIG.slice_width,
            overlap_height_ratio=CONFIG.overlap_ratio,
            overlap_width_ratio=CONFIG.overlap_ratio,
            postprocess_type="NMS",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=CONFIG.postprocess_match_threshold,
            verbose=0,
        )

        preds = result.object_prediction_list
        total_detections += len(preds)
        annotated = _draw_detections(frame, preds)

        panel_l = cv2.resize(
            frame, (CONFIG.panel_width, CONFIG.panel_height)
        )
        panel_r = cv2.resize(
            annotated, (CONFIG.panel_width, CONFIG.panel_height)
        )
        comparison = cv2.hconcat([panel_l, panel_r])
        header = _make_header(frame_number, total_frames, len(preds))
        final_frame = cv2.vconcat([header, comparison])

        cv2.putText(
            final_frame,
            "ORIGINAL FOOTAGE",
            (25, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            final_frame,
            "AI DETECTION",
            (CONFIG.panel_width + 25, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (57, 255, 20),
            2,
        )

        writer.write(final_frame)
        if frame_number % 25 == 0:
            print(
                f"  Frame {frame_number}/{total_frames} | "
                f"detections this frame: {len(preds)} | "
                f"total: {total_detections}"
            )

    cap.release()
    writer.release()

    print("\nEncoding final video (H.264) ...")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", output_raw,
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            output_final,
        ],
        check=True,
    )
    print(f"Final video ready: {output_final}")
    print(
        f"Size: {os.path.getsize(output_final) / (1024 * 1024):.2f} MB"
    )


# ---- Run professional SAHI demo --------------------------------------------
if Path(VIDEO_INPUT_PATH).exists():
    render_professional_demo(VIDEO_INPUT_PATH)
else:
    print(
        f"Video not found at {VIDEO_INPUT_PATH}. "
        "Upload a road video and update VIDEO_INPUT_PATH, "
        "then re-run this cell."
    )


# =============================================================================
# SECTION 10 — RESULT EXPORT
# =============================================================================
# Convenience helpers to download artefacts to the local machine from Colab.
# Safe to run in non-Colab environments — helpers no-op gracefully.
# =============================================================================

from google.colab import files as colab_files


def download_file(path: str) -> None:
    """Trigger a Colab download prompt for a single file."""
    if not Path(path).exists():
        print(f"Skipping download — file not found: {path}")
        return
    try:
        colab_files.download(path)
    except Exception as exc:  # noqa: BLE001
        print(f"Download unavailable ({exc}). File remains at: {path}")


def download_sample_validation_images(count: int = 5) -> None:
    """Bundle random validation images into a zip and prompt download."""
    val_dir = Path(CONFIG.data_root) / "images" / "valid"
    images = [
        p for p in val_dir.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ]
    if not images:
        print(f"No validation images found in {val_dir}.")
        return

    selected = random.sample(images, min(count, len(images)))
    zip_path = "/content/RoadVision_sample_images.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for image in selected:
            archive.write(image, arcname=image.name)

    print("Selected validation images:")
    for image in selected:
        print(f"  {image.name}")
    download_file(zip_path)


def download_training_artifacts() -> None:
    """Download the trained weights and key evaluation plots."""
    artifacts = [
        str(CONFIG.best_model_path),
        str(CONFIG.results_dir / "results.png"),
        str(CONFIG.results_dir / "confusion_matrix.png"),
        str(CONFIG.results_dir / "PR_curve.png"),
    ]
    for artifact in artifacts:
        download_file(artifact)


# ---- Example exports (uncomment as needed) --------------------------------
# download_file("/content/RoadVision_FrameByFrame_H264.mp4")
# download_file("/content/RoadVision_AI_Professional_Demo.mp4")
# download_file("/content/RoadVision_Frame_Report.csv")
# download_sample_validation_images(count=5)
# download_training_artifacts()

print("\nRoadVision AI pipeline complete.")
print("Review generated videos and CSV reports in /content/.")
print(f"Trained model: {CONFIG.best_model_path}")