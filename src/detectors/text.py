"""
Text detector targeted at *brand / company* text:

  - PaddleOCR PP-OCRv4 multilingual model produces boxes + transcriptions.
  - Tokens are filtered through a three-signal brand classifier:
        (a) spaCy NER tag ORG / PRODUCT / WORK_OF_ART
        (b) lexicon match against a ~12k-entry brand list
        (c) ALLCAPS + camelCase + trademark-symbol heuristics
  - Region heuristics also force-redact obvious overlay zones:
        * lower-third strip on news content
        * 4 corner watermark ROIs

The brief defines the scope as *company name text* not all on-screen text, so
the brand filter is on by default.  Setting `brand_signals.redact_all_overlays`
disables filtering and redacts every detected text box (max recall mode).
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.utils.types import Detection

log = logging.getLogger(__name__)


class TextDetector:
    def __init__(self, cfg: dict):
        self.cfg = cfg["text"]
        self.device = "cuda" if cfg["device"]["use_cuda"] else "cpu"
        self._ocr = None
        self._ner = None
        self._lexicon: set[str] = set()
        self._load()

    # -----------------------------------------------------------------
    def _load(self) -> None:
        try:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(
                lang=self.cfg.get("ocr_lang", "en"),
            )
            log.info("Loaded PaddleOCR (lang=%s)", self.cfg.get("ocr_lang", "en"))
        except Exception as e:  # pragma: no cover
            log.warning("PaddleOCR unavailable (%s)", e)

        sig = self.cfg["brand_signals"]
        if sig["use_ner"]:
            try:
                import spacy
                # en_core_web_trf is best; en_core_web_sm is a smaller fallback
                try:
                    self._ner = spacy.load("en_core_web_trf")
                except OSError:
                    self._ner = spacy.load("en_core_web_sm")
                log.info("Loaded spaCy NER: %s", self._ner.meta.get("name"))
            except Exception as e:  # pragma: no cover
                log.warning("spaCy NER unavailable (%s)", e)

        if sig["use_lexicon"]:
            lex_path = Path(__file__).parent.parent.parent / "docs" / "brand_lexicon.txt"
            if lex_path.exists():
                self._lexicon = {
                    line.strip().lower()
                    for line in lex_path.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")
                }
                log.info("Loaded brand lexicon: %d entries", len(self._lexicon))

    # -----------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._ocr is None:
            return self._region_only(frame)

        h, w = frame.shape[:2]
        try:
            ocr_out = self._ocr.predict(frame)
        except Exception as e:  # pragma: no cover
            log.debug("OCR failed: %s", e)
            ocr_out = []

        dets: list[Detection] = []
        # PaddleOCR 3.x returns a list of result dicts, one per image
        if not ocr_out:
            dets.extend(self._region_only(frame))
            return dets

        result = ocr_out[0] if isinstance(ocr_out, list) else ocr_out
        polys = result.get("rec_polys", []) or result.get("dt_polys", [])
        txts = result.get("rec_texts", [])
        scores = result.get("rec_scores", [])

        for poly, txt, conf in zip(polys, txts, scores):
            if conf < self.cfg["ocr_rec_threshold"]:
                continue
            poly = np.asarray(poly)
            x1 = float(poly[:, 0].min())
            y1 = float(poly[:, 1].min())
            x2 = float(poly[:, 0].max())
            y2 = float(poly[:, 1].max())
            if (x2 - x1) * (y2 - y1) < self.cfg["min_box_area_px"]:
                continue

            if self._is_brandy(txt, (x1, y1, x2, y2), w, h):
                dets.append(
                    Detection(
                        xyxy=(float(x1), float(y1), float(x2), float(y2)),
                        score=float(conf),
                        category="text",
                        text=txt,
                    )
                )

        dets.extend(self._region_only(frame))
        return dets

    # -----------------------------------------------------------------
    def _is_brandy(self, txt: str, box: tuple, w: int, h: int) -> bool:
        sig = self.cfg["brand_signals"]
        if sig["redact_all_overlays"]:
            return True

        t = txt.strip()
        if not t:
            return False

        # Heuristic 1: lexicon
        if sig["use_lexicon"] and t.lower() in self._lexicon:
            return True

        # Heuristic 2: NER ORG / PRODUCT
        if sig["use_ner"] and self._ner is not None:
            doc = self._ner(t)
            for ent in doc.ents:
                if ent.label_ in {"ORG", "PRODUCT", "WORK_OF_ART"}:
                    return True

        # Heuristic 3: capitalisation / TM markers
        if sig["use_capitalisation_heuristic"]:
            if any(mark in t for mark in ("™", "®", "©")):
                return True
            if re.fullmatch(r"[A-Z][A-Za-z0-9&\.\- ]{1,30}", t) and len(t) <= 25:
                # Looks like a proper-noun brand-shaped token
                return True
            if re.fullmatch(r"[A-Z]{2,}", t):    # ACME, BBC, CNN
                return True

        return False

    # -----------------------------------------------------------------
    def _region_only(self, frame: np.ndarray) -> list[Detection]:
        """Fallback / supplement: force-redact known overlay regions even if
        OCR misses them (e.g. heavily stylised lower-thirds with logos)."""
        h, w = frame.shape[:2]
        regions = self.cfg["region_heuristics"]
        dets: list[Detection] = []

        if regions["redact_lower_third_band"]:
            y1 = int(h * 0.82)
            dets.append(
                Detection(
                    xyxy=(0.0, float(y1), float(w), float(h)),
                    score=0.5,
                    category="text",
                    text="<lower-third-band>",
                )
            )
        if regions["redact_corner_watermarks"]:
            cw, ch = int(w * 0.18), int(h * 0.12)
            corners = [
                (0, 0, cw, ch),
                (w - cw, 0, w, ch),
                (0, h - ch, cw, h),
                (w - cw, h - ch, w, h),
            ]
            for c in corners:
                dets.append(
                    Detection(
                        xyxy=tuple(float(v) for v in c),
                        score=0.4,
                        category="text",
                        text="<corner-watermark>",
                    )
                )
        return dets


@lru_cache(maxsize=1)
def _common_words() -> set[str]:
    return {
        "the", "and", "is", "of", "to", "in", "for", "on", "at", "with",
        "yes", "no", "ok", "okay", "live", "breaking", "news",
    }
