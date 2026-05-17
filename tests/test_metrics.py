"""Unit tests for evaluation metrics."""
import numpy as np
import pytest

from src.evaluation.metrics import (
    aggregate_metrics,
    detection_metrics,
    temporal_consistency,
)
from src.utils.types import Track


def test_perfect_recall_precision():
    gt = [(0, 0, 10, 10), (20, 20, 30, 30)]
    pred = [(0, 0, 10, 10), (20, 20, 30, 30)]
    m = detection_metrics(pred, gt)
    assert m["recall"] == 1.0
    assert m["precision"] == 1.0
    assert m["tp"] == 2
    assert m["fp"] == 0
    assert m["fn"] == 0


def test_missed_detection_drops_recall():
    gt = [(0, 0, 10, 10), (20, 20, 30, 30)]
    pred = [(0, 0, 10, 10)]
    m = detection_metrics(pred, gt)
    assert m["recall"] == 0.5
    assert m["precision"] == 1.0


def test_false_positive_drops_precision():
    gt = [(0, 0, 10, 10)]
    pred = [(0, 0, 10, 10), (40, 40, 50, 50)]
    m = detection_metrics(pred, gt)
    assert m["precision"] == 0.5
    assert m["recall"] == 1.0


def test_aggregate_metrics_combines_counts():
    per_frame = [
        {"tp": 5, "fp": 1, "fn": 0, "recall": 1.0, "precision": 5 / 6, "f1": 0.0},
        {"tp": 3, "fp": 0, "fn": 2, "recall": 0.6, "precision": 1.0, "f1": 0.0},
    ]
    agg = aggregate_metrics(per_frame)
    assert agg["tp"] == 8
    assert agg["fp"] == 1
    assert agg["fn"] == 2
    assert agg["recall"] == pytest.approx(8 / 10)
    assert agg["precision"] == pytest.approx(8 / 9)


def test_temporal_consistency_perfect():
    # Same box across two frames => IoU = 1
    box = (0, 0, 10, 10)
    tracks = [
        [Track(track_id=1, category="face", xyxy=box, score=0.9)],
        [Track(track_id=1, category="face", xyxy=box, score=0.9)],
    ]
    assert temporal_consistency(tracks) == 1.0


def test_temporal_consistency_drops_with_jitter():
    tracks = [
        [Track(track_id=1, category="face", xyxy=(0, 0, 10, 10), score=0.9)],
        [Track(track_id=1, category="face", xyxy=(50, 50, 60, 60), score=0.9)],
    ]
    assert temporal_consistency(tracks) < 0.1
