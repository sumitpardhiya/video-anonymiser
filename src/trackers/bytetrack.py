"""
Multi-category multi-object tracker.

We run one independent ByteTrack-style tracker per category (face / text / logo)
so that a face track and a logo track never get confused. The tracker is also
responsible for *temporal smoothing* — keeping the mask alive for a few frames
after a detection drops out, which is what makes redaction look stable to the
eye and is measured by the temporal-consistency metric.

The implementation is a clean re-write rather than a wrapper around any
upstream codebase, so it has no third-party CUDA deps.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.utils.geometry import iou_xyxy
from src.utils.types import Detection, Track

log = logging.getLogger(__name__)


@dataclass
class _InternalTrack:
    track_id: int
    category: str
    xyxy: tuple[float, float, float, float]
    score: float
    age: int = 0          # frames since last successful match
    hits: int = 0         # total times we've matched a detection
    confirmed: bool = False
    velocity: tuple[float, float] = (0.0, 0.0)
    last_text: str | None = None
    last_label: str | None = None
    last_mask: np.ndarray | None = None

    def predict(self) -> tuple[float, float, float, float]:
        """Constant-velocity bbox prediction for the next frame."""
        x1, y1, x2, y2 = self.xyxy
        vx, vy = self.velocity
        return (x1 + vx, y1 + vy, x2 + vx, y2 + vy)


class _ByteTracker:
    def __init__(self, cfg: dict, category: str):
        self.cfg = cfg["tracking"]
        self.category = category
        self.tracks: list[_InternalTrack] = []
        self._next_id = 1

    # -----------------------------------------------------------------
    def update(self, detections: list[Detection]) -> list[Track]:
        # Split detections by score
        high = [d for d in detections if d.score >= self.cfg["high_thresh"]]
        low = [d for d in detections if self.cfg["low_thresh"] <= d.score < self.cfg["high_thresh"]]

        # Step 1: match HIGH-confidence dets to confirmed + tentative tracks
        matched_pairs, unmatched_tracks, unmatched_high = self._match(self.tracks, high)
        for ti, di in matched_pairs:
            self._update_track(self.tracks[ti], high[di])

        # Step 2: match LOW-confidence dets to still-unmatched tracks (recovery)
        if unmatched_tracks and low:
            remaining_tracks = [self.tracks[i] for i in unmatched_tracks]
            matched_low, unmatched_tracks_after, _ = self._match(remaining_tracks, low)
            for ti, di in matched_low:
                self._update_track(remaining_tracks[ti], low[di])
            unmatched_tracks = [
                unmatched_tracks[i] for i in unmatched_tracks_after
            ]

        # Step 3: age out unmatched tracks
        for i in unmatched_tracks:
            self.tracks[i].age += 1

        # Step 4: spawn new tracks from unmatched high-confidence dets
        for di in unmatched_high:
            d = high[di]
            self.tracks.append(
                _InternalTrack(
                    track_id=self._next_id,
                    category=self.category,
                    xyxy=d.xyxy,
                    score=d.score,
                    hits=1,
                    confirmed=False,
                    last_text=d.text,
                    last_label=d.label,
                    last_mask=d.mask,
                )
            )
            self._next_id += 1

        # Step 5: cull tracks too old
        self.tracks = [t for t in self.tracks if t.age <= self.cfg["max_age_frames"]]

        # Step 6: confirm tracks that have enough hits
        for t in self.tracks:
            if not t.confirmed and t.hits >= self.cfg["min_hits"]:
                t.confirmed = True

        # Emit confirmed (or fresh single-frame if min_hits == 1) tracks
        out: list[Track] = []
        for t in self.tracks:
            if t.confirmed or t.hits >= self.cfg["min_hits"]:
                out.append(
                    Track(
                        track_id=t.track_id,
                        category=t.category,
                        xyxy=t.xyxy,
                        score=t.score,
                        age=t.age,
                        hits=t.hits,
                        text=t.last_text,
                        label=t.last_label,
                        mask=t.last_mask,
                    )
                )
        return out

    # -----------------------------------------------------------------
    def _match(
        self,
        tracks: list[_InternalTrack],
        detections: list[Detection],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Hungarian assignment on IoU between predicted track boxes and detections."""
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        cost = np.zeros((len(tracks), len(detections)), dtype=np.float32)
        for ti, t in enumerate(tracks):
            pred = t.predict()
            for di, d in enumerate(detections):
                cost[ti, di] = 1.0 - iou_xyxy(pred, d.xyxy)

        row_ind, col_ind = linear_sum_assignment(cost)

        matched: list[tuple[int, int]] = []
        unmatched_tracks: list[int] = list(range(len(tracks)))
        unmatched_dets: list[int] = list(range(len(detections)))
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= 1.0 - self.cfg["iou_match"]:
                matched.append((r, c))
                unmatched_tracks.remove(r)
                unmatched_dets.remove(c)
        return matched, unmatched_tracks, unmatched_dets

    # -----------------------------------------------------------------
    def _update_track(self, t: _InternalTrack, d: Detection) -> None:
        old_x1, old_y1, old_x2, old_y2 = t.xyxy
        x1, y1, x2, y2 = d.xyxy
        cx_old, cy_old = (old_x1 + old_x2) / 2, (old_y1 + old_y2) / 2
        cx_new, cy_new = (x1 + x2) / 2, (y1 + y2) / 2
        t.velocity = (cx_new - cx_old, cy_new - cy_old)
        t.xyxy = d.xyxy
        t.score = d.score
        t.hits += 1
        t.age = 0
        if d.text is not None:
            t.last_text = d.text
        if d.label is not None:
            t.last_label = d.label
        if d.mask is not None:
            t.last_mask = d.mask


# ---------------------------------------------------------------------
class MultiCategoryTracker:
    """Holds one _ByteTracker per category."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._sub: dict[str, _ByteTracker] = {
            "face": _ByteTracker(cfg, "face"),
            "text": _ByteTracker(cfg, "text"),
            "logo": _ByteTracker(cfg, "logo"),
        }

    def update(
        self,
        detections: list[Detection],
        frame_idx: int,
        frame_shape: tuple,
    ) -> list[Track]:
        by_cat: dict[str, list[Detection]] = defaultdict(list)
        for d in detections:
            by_cat[d.category].append(d)

        out: list[Track] = []
        for cat, tracker in self._sub.items():
            out.extend(tracker.update(by_cat.get(cat, [])))
        return out
