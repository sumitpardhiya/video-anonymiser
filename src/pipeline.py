"""
src/pipeline.py — orchestrates Detection -> Tracking -> Redaction across video frames.

Stage budget (target on T4 / 720p):
    Decode             ~3 ms / frame
    Face detect        ~12 ms / frame (YOLOv8n) + 4 ms RetinaFace tile when triggered
    Text detect (OCR)  ~25 ms / frame  -- but run every 5 frames, amortised ~5 ms
    Logo detect        ~40 ms / frame  -- run every 5 frames, amortised ~8 ms
    Tracking           ~2 ms / frame
    Redaction          ~6 ms / frame
    Encode             ~5 ms / frame
                       -------------
    Total              ~41 ms / frame  =>  ~24 FPS at 720p
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.detectors.face import FaceDetector
from src.detectors.logo import LogoDetector
from src.detectors.text import TextDetector
from src.redactors import build_redactor
from src.trackers.bytetrack import MultiCategoryTracker
from src.utils.video import VideoReader, VideoWriter
from src.utils.types import Detection, Track

log = logging.getLogger(__name__)


class AnonymisationPipeline:
    """End-to-end pipeline. Stateless w.r.t. the input video so it can be reused."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.face_det = FaceDetector(cfg) if cfg["face"]["enabled"] else None
        self.text_det = TextDetector(cfg) if cfg["text"]["enabled"] else None
        self.logo_det = LogoDetector(cfg) if cfg["logo"]["enabled"] else None
        self.tracker = MultiCategoryTracker(cfg)
        self.redactor = build_redactor(cfg)

        self.cadence = cfg["tracking"]["detect_every_n_frames"]
        log.info(
            "Pipeline built: faces=%s text=%s logos=%s tracking=%s",
            bool(self.face_det),
            bool(self.text_det),
            bool(self.logo_det),
            cfg["tracking"]["enabled"],
        )

    # -----------------------------------------------------------------
    def run(self, in_path: Path, out_path: Path) -> dict[str, Any]:
        reader = VideoReader(in_path)
        writer = VideoWriter(
            out_path,
            fps=reader.fps,
            width=reader.width,
            height=reader.height,
            codec=self.cfg["io"]["output_codec"],
            crf=self.cfg["io"]["output_crf"],
            preserve_audio_from=in_path if self.cfg["io"]["preserve_audio"] else None,
        )

        stats: dict[str, Any] = {
            "frames": 0,
            "face_redactions": 0,
            "text_redactions": 0,
            "logo_redactions": 0,
            "stage_ms": defaultdict(float),
        }
        t_start = time.time()

        for frame_idx, frame in reader:
            stats["frames"] += 1

            detections = self._detect(frame, frame_idx, stats)
            tracks = self._track(detections, frame.shape, frame_idx, stats)
            out_frame = self._redact(frame, tracks, stats)

            writer.write(out_frame)

            if frame_idx % 250 == 0:
                fps_so_far = stats["frames"] / max(time.time() - t_start, 1e-6)
                log.info("  frame %d (%.1f FPS running avg)", frame_idx, fps_so_far)

        reader.close()
        writer.close()

        elapsed = time.time() - t_start
        stats["elapsed_s"] = elapsed
        stats["fps"] = stats["frames"] / max(elapsed, 1e-6)
        stats["stage_ms"] = dict(stats["stage_ms"])
        return stats

    # -----------------------------------------------------------------
    def _detect(self, frame: np.ndarray, frame_idx: int, stats: dict) -> list[Detection]:
        """Run each detector at its configured cadence."""
        dets: list[Detection] = []

        if self.face_det and frame_idx % self.cadence["face"] == 0:
            t = time.perf_counter()
            dets.extend(self.face_det.detect(frame))
            stats["stage_ms"]["face_detect"] += (time.perf_counter() - t) * 1000

        if self.text_det and frame_idx % self.cadence["text"] == 0:
            t = time.perf_counter()
            dets.extend(self.text_det.detect(frame))
            stats["stage_ms"]["text_detect"] += (time.perf_counter() - t) * 1000

        if self.logo_det and frame_idx % self.cadence["logo"] == 0:
            t = time.perf_counter()
            dets.extend(self.logo_det.detect(frame))
            stats["stage_ms"]["logo_detect"] += (time.perf_counter() - t) * 1000

        return dets

    # -----------------------------------------------------------------
    def _track(
        self,
        detections: list[Detection],
        frame_shape: tuple,
        frame_idx: int,
        stats: dict,
    ) -> list[Track]:
        t = time.perf_counter()
        tracks = self.tracker.update(detections, frame_idx, frame_shape)
        stats["stage_ms"]["track"] += (time.perf_counter() - t) * 1000
        return tracks

    # -----------------------------------------------------------------
    def _redact(self, frame: np.ndarray, tracks: list[Track], stats: dict) -> np.ndarray:
        t = time.perf_counter()
        out = frame.copy()
        for tr in tracks:
            out = self.redactor.apply(out, tr)
            if tr.category == "face":
                stats["face_redactions"] += 1
            elif tr.category == "text":
                stats["text_redactions"] += 1
            elif tr.category == "logo":
                stats["logo_redactions"] += 1
        stats["stage_ms"]["redact"] += (time.perf_counter() - t) * 1000
        return out
