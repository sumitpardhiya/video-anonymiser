"""
Face detector with a two-stage strategy:

  1. YOLOv8-face (fast, single-shot, good on medium+ faces).
  2. RetinaFace MobileNet on tiles where YOLO found nothing recall-grade.
     This catches small faces in crowd shots, side profiles, and reflections.

Both detectors emit Detection(category="face").  Recall is prioritised over
precision because over-blurring is much cheaper than missing a face.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from src.utils.geometry import clip_box, nms, pad_box
from src.utils.types import Detection

log = logging.getLogger(__name__)


class FaceDetector:
    def __init__(self, cfg: dict):
        self.cfg = cfg["face"]
        self.device = "cuda" if cfg["device"]["use_cuda"] else "cpu"
        self.fp16 = cfg["device"]["fp16"]
        self._primary = None
        self._fallback = None
        self._load()

    # -----------------------------------------------------------------
    def _load(self) -> None:
        """Lazy-load detection models. Kept in a method so unit tests can monkeypatch."""
        try:
            from ultralytics import YOLO   # noqa
            # The "yolov8n-face.pt" weights are downloaded on first run via the
            # standard Ultralytics asset URLs.
            self._primary = YOLO(self.cfg["primary_model"] + ".pt")
            log.info("Loaded primary face detector: %s", self.cfg["primary_model"])
        except Exception as e:  # pragma: no cover
            log.warning("Could not load YOLOv8-face (%s); falling back to RetinaFace only", e)

        try:
            # insightface ships RetinaFace as part of FaceAnalysis
            from insightface.app import FaceAnalysis
            self._fallback = FaceAnalysis(
                name="buffalo_sc",   # MobileNet variant, lightweight
                providers=["CUDAExecutionProvider"] if self.device == "cuda" else ["CPUExecutionProvider"],
            )
            self._fallback.prepare(ctx_id=0 if self.device == "cuda" else -1, det_size=(640, 640))
            log.info("Loaded fallback face detector: RetinaFace (buffalo_sc)")
        except Exception as e:  # pragma: no cover
            log.warning("Could not load RetinaFace fallback (%s)", e)

    # -----------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        dets: list[Detection] = []

        # ---------- primary ----------
        if self._primary is not None:
            results = self._primary.predict(
                frame,
                conf=self.cfg["conf_threshold"],
                iou=self.cfg["iou_nms"],
                imgsz=640,
                device=self.device,
                half=self.fp16 and self.device == "cuda",
                verbose=False,
            )
            for r in results:
                if r.boxes is None:
                    continue
                xyxy = r.boxes.xyxy.cpu().numpy()
                conf = r.boxes.conf.cpu().numpy()
                for box, score in zip(xyxy, conf):
                    x1, y1, x2, y2 = box.tolist()
                    if min(x2 - x1, y2 - y1) < self.cfg["min_size_px"]:
                        continue
                    box = pad_box((x1, y1, x2, y2), self.cfg["pad_ratio"], w, h)
                    dets.append(Detection(xyxy=box, score=float(score), category="face"))

        # ---------- fallback for small faces ----------
        # If no primary detector found anything, OR the smallest face is still
        # > fallback_trigger_size_px, run RetinaFace at higher resolution to fish
        # for tiny faces YOLO would have missed.
        smallest = min((min(d.xyxy[2] - d.xyxy[0], d.xyxy[3] - d.xyxy[1]) for d in dets), default=1e9)
        needs_fallback = self._fallback is not None and (
            not dets or smallest > self.cfg["fallback_trigger_size_px"]
        )
        if needs_fallback:
            extra = self._run_fallback(frame)
            # Drop fallback dets that overlap existing dets (avoid duplicates)
            for d in extra:
                if not any(_overlap(d.xyxy, e.xyxy, 0.4) for e in dets):
                    dets.append(d)

        # Final NMS across both sources
        if not dets:
            return []
        boxes = [d.xyxy for d in dets]
        scores = [d.score for d in dets]
        keep = nms(boxes, scores, self.cfg["iou_nms"])
        return [dets[i] for i in keep]

    # -----------------------------------------------------------------
    def _run_fallback(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        # insightface expects RGB, we have BGR
        rgb = frame[:, :, ::-1]
        try:
            faces = self._fallback.get(rgb)
        except Exception as e:  # pragma: no cover
            log.debug("RetinaFace failed on frame: %s", e)
            return []

        out: list[Detection] = []
        for f in faces:
            x1, y1, x2, y2 = f.bbox.tolist()
            if min(x2 - x1, y2 - y1) < self.cfg["min_size_px"]:
                continue
            box = pad_box((x1, y1, x2, y2), self.cfg["pad_ratio"], w, h)
            box = clip_box(box, w, h)
            out.append(Detection(xyxy=box, score=float(f.det_score), category="face"))
        return out


def _overlap(a: tuple, b: tuple, thresh: float) -> bool:
    from src.utils.geometry import iou_xyxy
    return iou_xyxy(a, b) >= thresh
