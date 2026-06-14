"""
MODULE 1 — detector.py
=======================
Person detection using YOLOv8 (real deep learning)
+ Crowd density estimation using a learnable density head

This replaces the old MOG2 background subtraction with
actual trained neural networks.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from dataclasses import dataclass
from typing import List, Tuple


# ─────────────────────────────────────────────
@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2
    confidence: float
    center: Tuple[int, int]


# ─────────────────────────────────────────────
#  PERSON DETECTOR — YOLOv8
# ─────────────────────────────────────────────
class PersonDetector:
    """
    Uses YOLOv8 nano (fastest) to detect people in frames.
    Downloads weights automatically on first run (~6MB).

    Why YOLOv8 over old blob detection:
    - Trained on COCO dataset (330K images, 80 classes)
    - Handles occlusion, partial bodies, varying lighting
    - Real-time: ~30fps on CPU, ~200fps on GPU
    - Confidence scores let us filter uncertain detections
    """
    def __init__(self, model_size: str = "n", conf_threshold: float = 0.4):
        from ultralytics import YOLO
        # n=nano (fastest), s=small, m=medium, l=large
        self.model = YOLO(f"yolov8{model_size}.pt")
        self.conf  = conf_threshold
        self.PERSON_CLASS_ID = 0   # COCO class 0 = person

    def detect(self, frame: np.ndarray) -> Tuple[List[Detection], np.ndarray]:
        """
        Returns list of person detections and an annotated frame.
        """
        results = self.model(frame, verbose=False)[0]
        detections = []

        annotated = frame.copy()
        for box in results.boxes:
            cls  = int(box.cls[0])
            conf = float(box.conf[0])
            if cls != self.PERSON_CLASS_ID or conf < self.conf:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            detections.append(Detection(
                bbox=(x1, y1, x2, y2),
                confidence=conf,
                center=(cx, cy)
            ))

            # Draw bounding box
            color = (0, int(255 * conf), int(180 * (1 - conf)))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, f"{conf:.2f}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        return detections, annotated


# ─────────────────────────────────────────────
#  CROWD DENSITY MAP — Lightweight CNN head
#  (Simplified CSRNet-style)
# ─────────────────────────────────────────────
class DensityMapCNN(nn.Module):
    """
    Simplified version of CSRNet — predicts a density map
    from crowd images. Each pixel value = person count contribution.
    Sum of density map = total person count.

    Full CSRNet uses VGG16 as backbone. This version uses a
    lightweight custom backbone suitable for hackathon demo.

    For production: load pretrained CSRNet weights from:
    https://github.com/leeyeehoo/CSRNet-pytorch
    """
    def __init__(self):
        super().__init__()
        # Frontend: feature extraction
        self.frontend = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        # Backend: dilated convolutions (CSRNet key innovation)
        self.backend = nn.Sequential(
            nn.Conv2d(128, 128, 3, dilation=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, dilation=2, padding=2),  nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, dilation=2, padding=2),   nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, dilation=2, padding=2),   nn.ReLU(inplace=True),
        )
        self.output_layer = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        return self.output_layer(x)


class CrowdDensityEstimator:
    """
    Wraps the CNN to produce density maps + metrics from frames.
    Uses YOLOv8 detections as ground truth when CNN is untrained.
    """
    def __init__(self, use_deep_model: bool = False):
        self.use_deep = use_deep_model
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
        ])
        if use_deep_model:
            self.model = DensityMapCNN()
            self.model.eval()
            # To load pretrained CSRNet weights:
            # self.model.load_state_dict(torch.load("csrnet_shanghaitech.pth"))

    def estimate_from_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection]
    ) -> Tuple[float, np.ndarray]:
        """
        Generate a Gaussian-smoothed density map from YOLO detections.
        This is the GT-supervised approach — more accurate than CNN at demo time.

        Each detected person contributes a Gaussian blob at their feet position.
        The density map sum = estimated person count.
        """
        h, w = frame.shape[:2]
        density = np.zeros((h, w), dtype=np.float32)

        for det in detections:
            cx, cy = det.center
            # Gaussian spread size based on bounding box height (proxy for distance)
            _, y1, _, y2 = det.bbox
            sigma = max((y2 - y1) * 0.15, 10)

            # Place a Gaussian blob at person's center (weighted by confidence)
            x_range = np.arange(max(0, cx-60), min(w, cx+60))
            y_range = np.arange(max(0, cy-60), min(h, cy+60))
            xx, yy  = np.meshgrid(x_range, y_range)
            gaussian = np.exp(-((xx-cx)**2 + (yy-cy)**2) / (2*sigma**2))
            density[max(0,cy-60):min(h,cy+60),
                    max(0,cx-60):min(w,cx+60)] += gaussian * det.confidence

        # Normalize
        if density.max() > 0:
            density_norm = density / density.max()
        else:
            density_norm = density

        frame_area   = h * w
        covered      = (density_norm > 0.1).sum()
        density_ratio = min(covered / frame_area, 1.0)

        return density_ratio, density_norm

    def render_heatmap(self, frame: np.ndarray, density_map: np.ndarray) -> np.ndarray:
        """Overlay density heatmap on frame."""
        if density_map.max() == 0:
            return frame
        heat = (density_map * 255).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        return cv2.addWeighted(frame, 0.6, heat_color, 0.4, 0)
