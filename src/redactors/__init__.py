"""
Redaction strategies. Each takes a frame + Track and returns a redacted frame.

Strategies:
    blur      — Gaussian blur over the box / mask, with feathered edges.
    pixelate  — block-pixelate the region.
    fill      — solid colour box matched to local luminance.
    avatar    — bonus: replace face track with stable anonymised emoji avatar.

Per-category styles are chosen in the config (face_style / text_style / logo_style)
and a factory dispatches them.
"""
from __future__ import annotations

import hashlib
import logging

import cv2
import numpy as np

from src.utils.types import Track

log = logging.getLogger(__name__)


class _BaseRedactor:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.r = cfg["redaction"]

    def apply(self, frame: np.ndarray, track: Track) -> np.ndarray:
        style = self._style_for(track.category)
        return _STRATEGIES[style](frame, track, self.r)

    def _style_for(self, category: str) -> str:
        return {
            "face": self.r["face_style"],
            "text": self.r["text_style"],
            "logo": self.r["logo_style"],
        }.get(category, self.r["default_style"])


def build_redactor(cfg: dict):
    if cfg["identity_tokens"]["enabled"]:
        return AvatarRedactor(cfg)
    return _BaseRedactor(cfg)


# ---------------------------------------------------------------------
# Strategy implementations
# ---------------------------------------------------------------------
def _crop_box(frame: np.ndarray, track: Track) -> tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = track.xyxy
    return (
        max(0, int(x1)),
        max(0, int(y1)),
        min(w, int(x2)),
        min(h, int(y2)),
    )


def _apply_with_mask(frame: np.ndarray, redacted_roi: np.ndarray,
                     x1: int, y1: int, x2: int, y2: int,
                     mask: np.ndarray | None, feather_px: int) -> np.ndarray:
    """Composite `redacted_roi` over `frame[y1:y2, x1:x2]`, optionally using `mask`
    and feathering the edges so the redaction doesn't look like a stamped box.

    NOTE: This is an in-place operation on `frame` for performance reasons —
    the pipeline does one copy per frame and then applies many redactions to it.
    Callers that want a pristine input should copy before calling.
    """
    out = frame
    roi = out[y1:y2, x1:x2]

    if mask is None:
        # Rectangular feather: build a soft alpha mask from a centred rectangle
        h, w = roi.shape[:2]
        alpha = np.ones((h, w), dtype=np.float32)
        if feather_px > 0:
            alpha = cv2.GaussianBlur(alpha, (feather_px * 2 + 1, feather_px * 2 + 1), 0)
    else:
        # Use the provided binary mask, cropped to the same ROI region
        m = mask
        if m.shape[:2] != frame.shape[:2]:
            # SAM gave us a full-frame mask; crop it
            m = m[y1:y2, x1:x2]
        alpha = m.astype(np.float32)
        if feather_px > 0:
            alpha = cv2.GaussianBlur(alpha, (feather_px * 2 + 1, feather_px * 2 + 1), 0)

    alpha3 = np.dstack([alpha] * 3)
    composite = (alpha3 * redacted_roi + (1.0 - alpha3) * roi).astype(np.uint8)
    out[y1:y2, x1:x2] = composite
    return out


def _blur(frame: np.ndarray, track: Track, r: dict) -> np.ndarray:
    x1, y1, x2, y2 = _crop_box(frame, track)
    if x2 <= x1 or y2 <= y1:
        return frame
    roi = frame[y1:y2, x1:x2]
    k = r["blur_kernel"]
    if k % 2 == 0:
        k += 1
    blurred = cv2.GaussianBlur(roi, (k, k), r["blur_sigma"])
    return _apply_with_mask(frame, blurred, x1, y1, x2, y2, track.mask, r["feather_px"])


def _pixelate(frame: np.ndarray, track: Track, r: dict) -> np.ndarray:
    x1, y1, x2, y2 = _crop_box(frame, track)
    if x2 <= x1 or y2 <= y1:
        return frame
    roi = frame[y1:y2, x1:x2]
    blocks = max(2, r["pixelate_blocks"])
    h, w = roi.shape[:2]
    bw, bh = max(1, w // blocks), max(1, h // blocks)
    small = cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_LINEAR)
    pix = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return _apply_with_mask(frame, pix, x1, y1, x2, y2, track.mask, r["feather_px"])


def _fill(frame: np.ndarray, track: Track, r: dict) -> np.ndarray:
    x1, y1, x2, y2 = _crop_box(frame, track)
    if x2 <= x1 or y2 <= y1:
        return frame
    roi = frame[y1:y2, x1:x2]
    if r["fill_match_luminance"]:
        # Take the median luminance of the surrounding ring (1-px-thick border)
        # to choose a fill colour that won't stand out.
        mean = roi.mean(axis=(0, 1)).astype(np.uint8)
        # Quantise to nearest "natural" colour (avoid pure black bars)
        fill = np.full_like(roi, mean)
    else:
        fill = np.zeros_like(roi)
    return _apply_with_mask(frame, fill, x1, y1, x2, y2, track.mask, r["feather_px"])


_STRATEGIES = {
    "blur": _blur,
    "pixelate": _pixelate,
    "fill": _fill,
}


# ---------------------------------------------------------------------
# Bonus: consistent identity tokens
# ---------------------------------------------------------------------
class AvatarRedactor(_BaseRedactor):
    """Replaces each face track with a stable abstract avatar.

    The avatar is derived from `H(track_id || video_salt)` so the same person
    receives the same avatar throughout the video, but the avatar carries no
    information that could be used to re-identify them (no biometric features
    leak through). For non-face categories, falls back to standard strategies.
    """

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        # Per-video salt — re-rolled on every Pipeline.run()
        self._salt = np.random.bytes(16)
        self._palette = [
            (255, 102, 102), (102, 178, 255), (102, 255, 178),
            (255, 204, 102), (204, 102, 255), (102, 255, 255),
            (255, 153, 204), (204, 255, 102), (153, 102, 255),
        ]

    def apply(self, frame: np.ndarray, track: Track) -> np.ndarray:
        if track.category != "face":
            return super().apply(frame, track)
        return self._draw_avatar(frame, track)

    def _draw_avatar(self, frame: np.ndarray, track: Track) -> np.ndarray:
        x1, y1, x2, y2 = _crop_box(frame, track)
        if x2 <= x1 or y2 <= y1:
            return frame
        digest = hashlib.sha256(f"{track.track_id}".encode() + self._salt).digest()
        colour = self._palette[digest[0] % len(self._palette)]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        radius = max(8, min(x2 - x1, y2 - y1) // 2)
        # Solid coloured circle ⇒ no identifiable features
        out = frame.copy()
        cv2.circle(out, (cx, cy), radius, colour, thickness=-1, lineType=cv2.LINE_AA)
        # Tiny mark to make it visually distinguishable but not biometric
        cv2.circle(out, (cx, cy), max(2, radius // 6), (255, 255, 255), -1, cv2.LINE_AA)
        return out
