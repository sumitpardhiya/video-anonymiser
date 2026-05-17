"""
Evaluation metrics.

We compute:
    * Per-category recall / precision / F1 / FP-rate against frame-level GT.
    * Re-identification rate: percentage of redacted faces whose embedding
      matches the un-redacted reference within `reid_similarity_threshold`.
    * SSIM between the redacted output and the original, computed only over
      *non-redacted regions* (we want unmodified pixels to stay intact).
    * Temporal consistency: mean IoU between consecutive-frame masks for the
      same track, averaged over all tracks.
    * Throughput: frames / wall-clock-second from Pipeline.run() stats.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Iterable

import numpy as np

from src.utils.geometry import iou_xyxy
from src.utils.types import Detection, Track

log = logging.getLogger(__name__)

try:
    from skimage.metrics import structural_similarity as _ssim
except ImportError:  # pragma: no cover
    _ssim = None


# ---------------------------------------------------------------------
def detection_metrics(
    pred_boxes: list[tuple],
    gt_boxes: list[tuple],
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    """Single-frame, single-category detection metrics.

    Returns recall, precision, F1, TP, FP, FN.
    """
    matched_gt: set[int] = set()
    tp, fp = 0, 0
    for pb in pred_boxes:
        best_iou, best_j = 0.0, -1
        for j, gb in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            i = iou_xyxy(pb, gb)
            if i > best_iou:
                best_iou, best_j = i, j
        if best_iou >= iou_thresh:
            tp += 1
            matched_gt.add(best_j)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "recall": recall, "precision": precision, "f1": f1,
    }


# ---------------------------------------------------------------------
def aggregate_metrics(per_frame: list[dict]) -> dict[str, float]:
    """Aggregate per-frame TP/FP/FN counts into clip-level rates."""
    tp = sum(m["tp"] for m in per_frame)
    fp = sum(m["fp"] for m in per_frame)
    fn = sum(m["fn"] for m in per_frame)
    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "recall": recall, "precision": precision, "f1": f1,
    }


# ---------------------------------------------------------------------
def reid_rate(
    original_faces: list[np.ndarray],
    redacted_faces: list[np.ndarray],
    embedder,
    sim_threshold: float = 0.45,
) -> float:
    """Fraction of redacted face crops that still match their original embedding.

    Lower is better. <2% passes the bar; <1% earns distinction.

    `embedder.get_embedding(image_bgr) -> np.ndarray` is the contract.
    """
    if not original_faces or len(original_faces) != len(redacted_faces):
        return 0.0
    matches = 0
    total = 0
    for orig, red in zip(original_faces, redacted_faces):
        try:
            e_orig = embedder.get_embedding(orig)
            e_red = embedder.get_embedding(red)
        except Exception:
            continue
        total += 1
        sim = float(np.dot(e_orig, e_red) / (np.linalg.norm(e_orig) * np.linalg.norm(e_red) + 1e-9))
        if sim >= sim_threshold:
            matches += 1
    return matches / max(1, total)


# ---------------------------------------------------------------------
def ssim_outside_masks(
    original_frames: Iterable[np.ndarray],
    redacted_frames: Iterable[np.ndarray],
    masks: Iterable[np.ndarray],
    window: int = 11,
) -> float:
    """Mean SSIM between original and redacted frames, *masking out* redacted regions.

    A high score (≥0.85) means the pipeline left non-redacted regions intact.
    """
    if _ssim is None:
        log.warning("scikit-image not installed; returning 0 SSIM")
        return 0.0

    scores: list[float] = []
    for o, r, m in zip(original_frames, redacted_frames, masks):
        # Apply mask: zero out redacted pixels in both images so they don't influence SSIM
        keep = (m == 0).astype(np.uint8)[..., None]
        o2 = (o * keep).astype(np.uint8)
        r2 = (r * keep).astype(np.uint8)
        try:
            s = _ssim(o2, r2, channel_axis=2, win_size=window, data_range=255)
            scores.append(float(s))
        except Exception:
            continue
    return float(np.mean(scores)) if scores else 0.0


# ---------------------------------------------------------------------
def temporal_consistency(
    tracks_by_frame: list[list[Track]],
) -> float:
    """Mean IoU between same-track boxes in consecutive frames.

    Measures whether redaction masks are stable (no flicker).  98%+ is the
    distinction-tier bar.
    """
    if len(tracks_by_frame) < 2:
        return 1.0

    by_id: dict[int, list[tuple]] = defaultdict(list)
    for frame_tracks in tracks_by_frame:
        for t in frame_tracks:
            by_id[t.track_id].append(t.xyxy)

    ious: list[float] = []
    for boxes in by_id.values():
        for i in range(1, len(boxes)):
            ious.append(iou_xyxy(boxes[i - 1], boxes[i]))
    return float(np.mean(ious)) if ious else 1.0


# ---------------------------------------------------------------------
def false_positive_rate(per_frame: list[dict], total_predictions: int) -> float:
    fp = sum(m["fp"] for m in per_frame)
    return fp / max(1, total_predictions)
