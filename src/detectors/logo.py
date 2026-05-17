"""
Open-vocabulary logo detection via GroundingDINO + SAM mask refinement.

GroundingDINO accepts a text prompt and returns boxes for any objects matching
the prompt — so we don't need a fixed list of logos.  We then optionally pass
each box to SAM to convert it into a tight polygonal mask, which makes the
redaction look much cleaner around irregular logo shapes.
"""
from __future__ import annotations

import logging

import numpy as np

from src.utils.geometry import clip_box
from src.utils.types import Detection

log = logging.getLogger(__name__)


class LogoDetector:
    def __init__(self, cfg: dict):
        self.cfg = cfg["logo"]
        self.device = "cuda" if cfg["device"]["use_cuda"] else "cpu"
        self._gdino = None
        self._sam = None
        self._load()

    # -----------------------------------------------------------------
    def _load(self) -> None:
        try:
            # We use the HuggingFace port for easier weight management.
            from transformers import (
                AutoProcessor,
                AutoModelForZeroShotObjectDetection,
            )
            self._gdino_processor = AutoProcessor.from_pretrained(
                "IDEA-Research/grounding-dino-tiny"
            )
            self._gdino = AutoModelForZeroShotObjectDetection.from_pretrained(
                "IDEA-Research/grounding-dino-tiny"
            ).to(self.device)
            self._gdino.eval()
            log.info("Loaded GroundingDINO (tiny)")
        except Exception as e:  # pragma: no cover
            log.warning("GroundingDINO unavailable (%s); logo detector disabled", e)
            return

        if self.cfg["refine_with_sam"]:
            try:
                from segment_anything import SamPredictor, sam_model_registry
                # User must place sam_vit_b weights at models/sam_vit_b.pth
                sam = sam_model_registry["vit_b"](checkpoint="models/sam_vit_b.pth")
                sam.to(self.device)
                self._sam = SamPredictor(sam)
                log.info("Loaded SAM ViT-B for logo mask refinement")
            except Exception as e:  # pragma: no cover
                log.warning("SAM unavailable (%s); using raw GroundingDINO boxes", e)

    # -----------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._gdino is None:
            return []

        h, w = frame.shape[:2]

        # GroundingDINO HF wants RGB PIL or numpy
        import torch
        from PIL import Image
        pil = Image.fromarray(frame[:, :, ::-1])

        prompt = self.cfg["prompt"]
        # GroundingDINO HF expects prompts as a single lower-case string with
        # period-separated classes.
        inputs = self._gdino_processor(
            images=pil, text=prompt.lower(), return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self._gdino(**inputs)

        results = self._gdino_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.cfg["box_threshold"],
            text_threshold=self.cfg["text_threshold"],
            target_sizes=[pil.size[::-1]],
        )

        dets: list[Detection] = []
        if not results:
            return dets

        r = results[0]
        for box, score, label in zip(r["boxes"], r["scores"], r["labels"]):
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            x1, y1, x2, y2 = clip_box((x1, y1, x2, y2), w, h)
            if (x2 - x1) * (y2 - y1) < self.cfg["min_area_px"]:
                continue
            mask = None
            if self._sam is not None:
                mask = self._refine_mask(frame, (x1, y1, x2, y2))
            dets.append(
                Detection(
                    xyxy=(x1, y1, x2, y2),
                    score=float(score),
                    category="logo",
                    label=str(label),
                    mask=mask,
                )
            )
        return dets

    # -----------------------------------------------------------------
    def _refine_mask(self, frame: np.ndarray, box: tuple) -> np.ndarray | None:
        try:
            import torch
            self._sam.set_image(frame[:, :, ::-1])
            input_box = np.array(box, dtype=np.float32)
            masks, scores, _ = self._sam.predict(
                box=input_box, multimask_output=False
            )
            return masks[0].astype(np.uint8)
        except Exception as e:  # pragma: no cover
            log.debug("SAM refinement failed: %s", e)
            return None
