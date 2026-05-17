"""Shared dataclasses for detections, tracks, and evaluation results."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Category = Literal["face", "text", "logo"]


@dataclass
class Detection:
    """A single detected region in one frame."""
    xyxy: tuple[float, float, float, float]   # x1, y1, x2, y2 in pixel coords
    score: float
    category: Category
    # Optional per-category metadata
    text: str | None = None                   # OCR'd string, only for text dets
    label: str | None = None                  # e.g. "logo" / "watermark" for logos
    mask: np.ndarray | None = None            # binary mask, only when SAM-refined

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class Track:
    """A tracked object across frames; carries the most recent detection."""
    track_id: int
    category: Category
    xyxy: tuple[float, float, float, float]
    score: float
    age: int = 0
    hits: int = 0
    text: str | None = None
    label: str | None = None
    mask: np.ndarray | None = None


@dataclass
class EvalResult:
    """Per-clip evaluation result."""
    clip_name: str
    face_recall: float = 0.0
    face_precision: float = 0.0
    text_recall: float = 0.0
    text_precision: float = 0.0
    logo_recall: float = 0.0
    logo_precision: float = 0.0
    reid_rate: float = 0.0
    temporal_consistency: float = 0.0
    ssim: float = 0.0
    fps: float = 0.0
    fp_rate: float = 0.0
    per_category: dict = field(default_factory=dict)
