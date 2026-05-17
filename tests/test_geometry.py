"""Unit tests for geometry helpers."""
import pytest

from src.utils.geometry import clip_box, iou_xyxy, nms, pad_box


def test_iou_identical():
    a = (0.0, 0.0, 10.0, 10.0)
    assert iou_xyxy(a, a) == pytest.approx(1.0)


def test_iou_disjoint():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (20.0, 20.0, 30.0, 30.0)
    assert iou_xyxy(a, b) == 0.0


def test_iou_partial():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (5.0, 5.0, 15.0, 15.0)
    # intersection 5x5 = 25, union = 100 + 100 - 25 = 175
    assert iou_xyxy(a, b) == pytest.approx(25 / 175)


def test_nms_keeps_high_score():
    boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)]
    scores = [0.9, 0.8, 0.7]
    keep = nms(boxes, scores, iou_thresh=0.5)
    assert 0 in keep
    assert 2 in keep
    assert 1 not in keep  # too overlapping with 0


def test_pad_box_clips_to_image():
    box = (5.0, 5.0, 15.0, 15.0)
    padded = pad_box(box, 1.0, w=20, h=20)
    assert padded[0] >= 0 and padded[1] >= 0
    assert padded[2] <= 20 and padded[3] <= 20


def test_clip_box_to_image_bounds():
    assert clip_box((-5, -5, 25, 25), 20, 20) == (0.0, 0.0, 20.0, 20.0)
