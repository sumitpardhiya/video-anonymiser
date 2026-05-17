"""Geometry helpers — IOU, NMS, padding, clipping."""
from __future__ import annotations

import numpy as np


def iou_xyxy(a: tuple, b: tuple) -> float:
    """Intersection over union for two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: list, scores: list, iou_thresh: float = 0.5) -> list[int]:
    """Simple greedy NMS; returns kept indices."""
    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if iou_xyxy(boxes[i], boxes[j]) < iou_thresh]
    return keep


def pad_box(box: tuple, ratio: float, w: int, h: int) -> tuple[float, float, float, float]:
    """Expand `box` by `ratio` on each side, clipped to image."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    dx, dy = bw * ratio, bh * ratio
    return (
        max(0.0, x1 - dx),
        max(0.0, y1 - dy),
        min(float(w), x2 + dx),
        min(float(h), y2 + dy),
    )


def clip_box(box: tuple, w: int, h: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return (
        max(0.0, min(float(w), x1)),
        max(0.0, min(float(h), y1)),
        max(0.0, min(float(w), x2)),
        max(0.0, min(float(h), y2)),
    )
