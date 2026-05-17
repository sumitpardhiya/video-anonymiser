# Local demo notes — MacBook Air (Apple Silicon, CPU)

## What was verified locally

- Full three-detector pipeline runs end-to-end on macOS arm64
- All 21 unit tests pass (`pytest tests/ -q`)
- Demo run on a 47-second YouTube short (360x640, 1418 frames):
  - 3147 face redactions
  - 3222 text-box redactions (PaddleOCR + brand-classifier branch)
  - 372 logo redactions (GroundingDINO open-vocab)
  - 18 minutes total runtime at ~1.3 FPS on CPU
  - Output: `final_demo.mp4`

## Environment that worked

- macOS 26.4 on Apple Silicon (arm64) — **must be arm64-native Python**
- Miniforge conda (not x86_64 Anaconda under Rosetta)
- Python 3.11
- PyTorch 2.5.1 + torchvision 0.20.1
- NumPy 1.26.4 (pinned `<2` for opencv/torch compatibility)
- opencv-python 4.10.0.84
- ultralytics (latest)
- transformers (latest)
- paddlepaddle 3.3.1 + paddleocr 3.5.0

## Known limitations observed in CPU demo

1. **Scene-cut misses (text branch).** With text detection on cadence 3,
   abrupt cuts can leave 1-2 frames where new on-screen text is unredacted
   before the tracker picks it up. Mitigated on GPU by running OCR every
   frame (cadence 1).
2. **GroundingDINO false positives.** Open-vocabulary logo detection on
   plain wall / ceiling regions occasionally emits low-confidence boxes
   that pass the threshold. SAM mask refinement (disabled here for speed)
   substantially reduces this on the GPU target.
3. **OCR box tightness.** PaddleOCR returns letter-tight polygons; a 15%
   text_pad_ratio mitigates but does not eliminate occasional letter
   visibility at the edges of long captions.
4. **Thermal throttling under sustained load.** A run with text cadence 1
   crashed throughput from 1.5 FPS to 0.0 FPS after ~750 frames as the
   chassis temperature climbed. Cadence 3 is the sustainable balance on
   Apple Silicon CPU.

## Engineering tradeoffs

The configuration sits at a precision-first operating point. False positives
(over-redaction) are *generally* preferred to false negatives (privacy leaks)
per the brief's emphasis on irreversibility, but loose thresholds also harm
the visual quality (grey patches on plain walls). The final config balances
both at thresholds tuned for the demo videos.

## Full pipeline on target hardware

```
docker build -t anonymiser -f docker/Dockerfile .
docker run --gpus all -v $PWD:/work anonymiser \
  python anonymise.py --url <URL> --out /work/output.mp4
```

See `docs/benchmark_report.pdf` for full-stack metrics on A100/T4.
