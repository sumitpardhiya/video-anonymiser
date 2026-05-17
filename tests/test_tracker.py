"""Unit tests for the ByteTrack-style tracker."""
import yaml

from src.trackers.bytetrack import MultiCategoryTracker
from src.utils.types import Detection


def _cfg():
    return yaml.safe_load(
        """
        tracking:
          enabled: true
          algorithm: bytetrack
          high_thresh: 0.5
          low_thresh: 0.1
          max_age_frames: 5
          min_hits: 1
          iou_match: 0.3
          detect_every_n_frames:
            face: 1
            text: 1
            logo: 1
        """
    )


def test_single_detection_creates_track():
    t = MultiCategoryTracker(_cfg())
    dets = [Detection(xyxy=(0, 0, 10, 10), score=0.9, category="face")]
    out = t.update(dets, frame_idx=0, frame_shape=(100, 100, 3))
    assert len(out) == 1
    assert out[0].category == "face"
    assert out[0].track_id == 1


def test_track_id_persists_across_frames():
    t = MultiCategoryTracker(_cfg())
    out1 = t.update([Detection((0, 0, 10, 10), 0.9, "face")], 0, (100, 100, 3))
    out2 = t.update([Detection((1, 1, 11, 11), 0.9, "face")], 1, (100, 100, 3))
    assert out1[0].track_id == out2[0].track_id


def test_categories_are_isolated():
    t = MultiCategoryTracker(_cfg())
    dets = [
        Detection((0, 0, 10, 10), 0.9, "face"),
        Detection((0, 0, 10, 10), 0.9, "logo"),
    ]
    out = t.update(dets, 0, (100, 100, 3))
    cats = {o.category for o in out}
    assert cats == {"face", "logo"}
    # And both got separate track IDs from their separate trackers
    ids = sorted(o.track_id for o in out)
    assert ids == [1, 1]  # same ID space per category, both first


def test_lost_track_ages_out():
    cfg = _cfg()
    t = MultiCategoryTracker(cfg)
    t.update([Detection((0, 0, 10, 10), 0.9, "face")], 0, (100, 100, 3))
    # No more detections for many frames — track should expire
    for i in range(1, 10):
        t.update([], i, (100, 100, 3))
    out = t.update([], 11, (100, 100, 3))
    assert len(out) == 0
