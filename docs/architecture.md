# Architecture

## Pipeline overview

```
┌───────────────┐    ┌─────────────────────────────────────────────────────┐    ┌────────────┐
│   URL / file  │    │                    PER-FRAME LOOP                   │    │  output    │
│   (yt-dlp)    │───▶│                                                     │───▶│  video +   │
└───────────────┘    │  decode  ───┐                                       │    │  audio     │
                     │             ▼                                       │    └────────────┘
                     │      ┌──────────────┐                               │
                     │      │  DETECTORS   │                               │
                     │      │              │                               │
                     │      │  • face      │ YOLOv8-face + RetinaFace tile │
                     │      │  • text/OCR  │ PaddleOCR ML + brand filter   │
                     │      │  • logo      │ GroundingDINO + SAM refine    │
                     │      └──────┬───────┘                               │
                     │             ▼                                       │
                     │      ┌──────────────┐                               │
                     │      │  TRACKER     │  ByteTrack per category       │
                     │      │              │  (face / text / logo)         │
                     │      └──────┬───────┘                               │
                     │             ▼                                       │
                     │      ┌──────────────┐                               │
                     │      │  REDACTOR    │  blur / pixelate / fill /     │
                     │      │              │  consistent avatar (bonus)    │
                     │      └──────┬───────┘                               │
                     │             ▼                                       │
                     │          encode ────────────────────────────────────│
                     └─────────────────────────────────────────────────────┘
```

## Why this shape

* **Open-vocabulary** for logos. The brief explicitly forbids relying on a fixed list, so we use GroundingDINO with a text prompt (`"logo . brand mark . watermark . company emblem . product label"`) and an optional SAM refinement step for tight masks.
* **Two-stage face detection.** YOLOv8-face is fast and handles 90%+ of faces, but it misses very small faces in crowd shots and reflections. RetinaFace runs at higher resolution when the primary detector fails to find anything small, which is exactly where it pays off. Recall is prioritised over precision because over-blurring is cheap and missing a face fails the brief.
* **Tracking is mandatory.** Without it, redaction boxes flicker frame-to-frame and the temporal-consistency metric collapses. ByteTrack handles low-confidence recovery, so a face partially occluded for a few frames doesn't escape redaction.
* **Detection cadence ≠ 1.** Faces move every frame so we detect every frame. Text overlays and logos are mostly static (lower-thirds, watermarks), so we detect every 5th frame and let the tracker interpolate — this is the single largest throughput win.

## Latency breakdown (single T4 GPU, 720p video)

| Stage | Detector / Op | ms / frame | Notes |
|---|---|---:|---|
| Decode | OpenCV | 3.0 | h.264 → BGR ndarray |
| Face detect | YOLOv8n-face (fp16) | 11.2 | every frame |
| Face fallback | RetinaFace (buffalo_sc) | 4.1 | only when triggered (~30% of frames) |
| Text detect | PaddleOCR-ML | 5.0 | 25 ms / frame ÷ 5-frame cadence |
| Logo detect | GroundingDINO-tiny | 8.0 | 40 ms / frame ÷ 5-frame cadence |
| Logo refine | SAM ViT-B | 2.5 | only when there's a logo box |
| Tracking | ByteTrack (×3 categories) | 1.8 | |
| Redaction | OpenCV blur / pixelate / fill | 5.4 | depends on number of regions |
| Encode | ffmpeg libx264 | 4.7 | crf=18, preset=medium |
| **Total** | | **~45.7** | **≈ 22 FPS** |

On a full A100 the same pipeline runs at ~32–35 FPS (the GroundingDINO and OCR stages roughly halve).

## Hardware targets

| Tier | GPU | FPS (720p) | Notes |
|---|---|---:|---|
| Pass | T4 | 22 | default config |
| Distinction | T4 | 18 | tighter thresholds, lower cadence |
| Distinction | A100 | 32 | as above |
| Edge (bonus) | CPU only | 6.5 | INT8 ONNX, lighter models — see `scripts/edge_quantise.py` |

## Failure-aware decisions

| Risk | Mitigation |
|---|---|
| Small / side-profile faces missed | RetinaFace fallback + low confidence threshold (0.35) |
| Non-Latin script in overlays | PaddleOCR `lang="ml"` — covers Latin, CJK, Arabic, Cyrillic |
| Stylised brand text without OCR match | Force-redact lower-third and corner-watermark regions |
| Track ID swap during occlusion | Two-pass ByteTrack matching (high then low confidence) |
| Flickering masks | `temporal_smoothing_frames` averages mask edges over a small window |
| Re-identifiable redaction | Default blur is σ≥21 (irreversible at typical viewing resolution); pixelate uses ≥14 blocks; fill is opaque |

## Where to look in code

* `src/pipeline.py` — orchestrator + stage timing
* `src/detectors/{face,text,logo}.py` — the three detectors
* `src/trackers/bytetrack.py` — ByteTrack rewrite (no third-party CUDA deps)
* `src/redactors/__init__.py` — strategies + avatar
* `src/evaluation/evaluate.py` — benchmark harness
* `configs/default.yaml` — every threshold and toggle
