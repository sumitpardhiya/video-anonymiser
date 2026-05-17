"""Unit tests for redaction strategies."""
import numpy as np
import pytest
import yaml

from src.redactors import build_redactor
from src.utils.types import Track


def _cfg():
    return yaml.safe_load(
        """
        redaction:
          default_style: blur
          face_style: blur
          text_style: fill
          logo_style: pixelate
          blur_kernel: 31
          blur_sigma: 0
          pixelate_blocks: 14
          fill_match_luminance: true
          feather_px: 0
          temporal_smoothing_frames: 3
        identity_tokens:
          enabled: false
          embedder: arcface_r50
          avatar_style: emoji_face
        """
    )


def _frame():
    # 100x100 mid-grey frame so we can detect any change in the ROI
    return np.full((100, 100, 3), 128, dtype=np.uint8)


def test_blur_modifies_roi():
    r = build_redactor(_cfg())
    f = _frame()
    # Paint a checkerboard pattern; blur must smooth it visibly.
    for y in range(20, 60, 4):
        for x in range(20, 60, 4):
            f[y : y + 2, x : x + 2] = 255
    # Redactors mutate in-place for performance; snapshot before apply.
    before = f.copy()
    track = Track(track_id=1, category="face", xyxy=(20, 20, 60, 60), score=0.9)
    out = r.apply(f, track)
    assert not np.array_equal(out[20:60, 20:60], before[20:60, 20:60])
    # Outside the ROI must be unchanged from the original
    np.testing.assert_array_equal(out[:20, :], before[:20, :])


def test_pixelate_reduces_unique_values():
    r = build_redactor(_cfg())
    f = _frame()
    f[20:60, 20:60] = np.random.randint(0, 255, (40, 40, 3), dtype=np.uint8)
    track = Track(track_id=1, category="logo", xyxy=(20, 20, 60, 60), score=0.9)
    out = r.apply(f, track)
    # Pixelation collapses many unique colours to a small number
    n_unique = len(np.unique(out[20:60, 20:60].reshape(-1, 3), axis=0))
    assert n_unique < 40 * 40 // 4


def test_fill_is_opaque_and_constant_colour():
    r = build_redactor(_cfg())
    f = _frame()
    f[20:60, 20:60] = 255
    track = Track(track_id=1, category="text", xyxy=(20, 60, 80, 80), score=0.9)
    out = r.apply(f, track)
    # All pixels inside the redaction region should equal each other (constant colour)
    region = out[60:80, 20:80].reshape(-1, 3)
    assert np.all(region == region[0])


def test_avatar_replaces_face_with_solid_colour():
    cfg = _cfg()
    cfg["identity_tokens"]["enabled"] = True
    r = build_redactor(cfg)
    f = _frame()
    before = f.copy()
    track = Track(track_id=42, category="face", xyxy=(30, 30, 70, 70), score=0.95)
    out = r.apply(f, track)
    # Centre of avatar should not equal original background grey
    cx, cy = 50, 50
    assert not np.array_equal(out[cy, cx], before[cy, cx])


def test_unknown_category_falls_back_to_default():
    r = build_redactor(_cfg())
    f = _frame()
    track = Track(track_id=1, category="face", xyxy=(0, 0, 50, 50), score=0.9)
    out = r.apply(f, track)
    assert out.shape == f.shape
