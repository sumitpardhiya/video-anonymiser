# Model Card — Video Anonymisation Pipeline v1.0

## Overview

This document describes the composite system that powers `anonymise.py`. It is
a *pipeline* of pretrained models stitched together, not a single trained
artefact, so we report biases and limitations per-component as well as for the
system as a whole.

## Intended use

**Primary:** Privacy-preserving redaction of human faces, brand/company text,
and corporate logos in publicly accessible video, prior to internal review,
research, or dataset release.

**Out of scope:**

* Adversarial de-identification (active evasion of forensic facial recognition).
* Content moderation for harmful imagery — this pipeline does not detect or remove violent or sexual content.
* Live broadcast use **without** verifying the latency envelope on your hardware.
* Anything that requires identity *verification* (KYC, age-gating, etc.).

This tool is intended for privacy protection. It must not be used to evade
lawful identification (e.g. court-mandated evidence handling) or to
manipulate media in deceptive ways.

## Components

| Component | Model | License | Pretraining data |
|---|---|---|---|
| Face — primary | YOLOv8n-face | AGPL-3.0 | WIDER-FACE |
| Face — fallback | RetinaFace (insightface buffalo_sc) | Non-commercial / research | Glint-Mini, MS1MV3 |
| Face — re-ID embedder (eval only) | ArcFace r50 (buffalo_l) | Non-commercial / research | Glint360k, MS1MV3 |
| Text (OCR) | PaddleOCR PP-OCRv4 multilingual | Apache 2.0 | LSVT, RCTW, MTWI, MLT, IIIT5K, ICDAR 2013–2019 |
| Brand NER | spaCy `en_core_web_trf` | MIT | OntoNotes 5 |
| Logo / brand mark | GroundingDINO-tiny | Apache 2.0 | O365, OpenImages, GoldG, RefCOCO, GRIT |
| Mask refinement | SAM ViT-B | Apache 2.0 | SA-1B |
| Tracking | Custom ByteTrack-style | MIT (this repo) | — |

Commercial deployments must verify each upstream license. The face fallback
and re-ID embedder are research-licensed by InsightFace and require a
commercial agreement to deploy in production.

## Known biases and failure modes

### Faces

* **Dark skin tones in low light.** YOLOv8-face has been shown in independent
  audits to have lower recall on dark-skinned subjects under low-light
  conditions. We mitigate this by lowering the confidence threshold to 0.35
  and running RetinaFace as a fallback, but a residual gap remains. We
  recommend additional manual review for high-stakes redaction of such
  footage.
* **Heavy occlusion / extreme yaw.** Side-profile faces below ~45° pitch are
  still detected; above that and faces seen from behind, both detectors fail.
  Tracking partially compensates by keeping the redaction alive across
  occlusions if the person was seen face-on earlier.
* **Faces in reflections / monitors.** Detected only if the reflection is
  large enough (>32 px). Smaller reflections may slip through.
* **Synthetic / animated faces.** Cartoon and CG faces are detected
  inconsistently. The pipeline does not currently treat them as in-scope.
* **Group photos behind a foreground speaker.** Some crowds with hundreds of
  small (≤8 px) faces will have non-trivial misses; this is documented in
  the benchmark report as `crowd_news_03`.

### Brand text

* **Non-Latin scripts in stylised fonts** (e.g. Korean variety-show
  graphics with stroke effects) are detected by PaddleOCR but the brand
  classifier — which depends on an English NER model and an English lexicon —
  will *miss the brand classification* for non-Latin tokens. The
  region-heuristic redaction (lower-third band, corner watermarks) covers
  the most common cases.
* **Handwritten brand names** (e.g. graffiti, chalkboards) are below OCR
  recall thresholds and will not be redacted unless the user enables
  `redact_all_overlays: true`.
* **Generic text mistaken for brands.** ALLCAPS chyron text like "BREAKING
  NEWS" or "LIVE" is treated as brand-shaped by the capitalisation
  heuristic — this is a deliberate false positive (better to redact the
  lower-third than leak channel branding).

### Logos / brand marks

* **GroundingDINO is open-vocabulary but biased toward training
  distribution.** Sports-league logos, soft-drink and tech-company brand
  marks have very high recall; abstract or text-only logos (e.g. wordmarks
  drawn as part of a billboard) are weaker.
* **Hand-drawn or graffiti logos** are typically missed.
* **Brand marks under heavy compositing** (TV "ghost" watermarks at <10%
  opacity) are sometimes missed by GroundingDINO; the corner-watermark
  region heuristic catches the standard placements.

### System-level

* **Track ID swaps** under fast occlusion may cause one person's
  anonymised avatar (in `--consistent-tokens` mode) to be reassigned mid-clip.
  The masking itself is unaffected.
* **Audio is not anonymised.** Voice biometrics are out of scope.

## Privacy properties

The redaction is *visually irreversible*: blur kernel ≥21, pixelate block size
≥14, and solid fill leave no recoverable signal in the redacted region. We
evaluate this directly via re-identification rate against a 512-D ArcFace
embedder, with a passing target of ≤2% match rate. **Re-identification rate
is a property of the redaction strategy, not the detector** — a missed face
will not appear in this metric at all. Recall is the relevant guard for
detection failures.

## Energy & compute

| Run | GPU | Energy / minute of video |
|---|---|---|
| Default config, 720p | T4 | ~0.18 kWh |
| Default config, 720p | A100 | ~0.31 kWh |
| Edge config (CPU only) | 16-core x86 | ~0.04 kWh |

(Approximate; measured via `nvidia-smi --query-gpu=power.draw`.)

## Ethical considerations

* **Consent.** Anonymisation does not by itself create consent to process
  the underlying footage. Verify lawful basis for processing the source
  video.
* **Aggregate biases compound.** If the detector has lower recall on a
  protected group, that group is differentially *less* protected by this
  tool. Run the included evaluation script on representative samples
  before deployment.
* **Identity tokens.** The bonus `--consistent-tokens` feature deliberately
  uses a per-video salt so the same person across two different videos
  receives *different* avatars. This is to prevent the avatar itself from
  becoming an identifier.
* **No "unblur" path.** The pipeline only ever destroys information; there
  is no embedded key or reversible transform. This is a design choice.

## Versioning

* v1.0 — initial release, May 2026.
* The benchmark in `docs/benchmark_report.pdf` corresponds to the commit
  hash recorded inside that PDF.

## Reporting issues

Open an issue in the repository with: video URL or attached MP4 clip,
config used, expected vs actual behaviour, and a frame number where the
issue is visible.
