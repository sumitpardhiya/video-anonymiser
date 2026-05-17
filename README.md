# Video Anonymisation Pipeline

A production-style system that takes any video (URL or local file) and redacts three categories of sensitive content from every frame:

- **Faces** — anyone visible on camera, including partial / side-profile / small
- **Brand text** — channel names, sponsor overlays, watermarks, lower-thirds, on-screen captions
- **Logos & brand marks** — open-vocabulary detection so it generalises beyond a fixed brand list

The output is the same video — same length, same audio, same framerate — but with every face blurred and every brand reference masked out.

```
python anonymise.py --url https://youtube.com/watch?v=... --out clean.mp4
```

---

## How it works (one paragraph)

For each frame, three detectors run in parallel: YOLOv8-face for faces, PaddleOCR + brand classifier for text, GroundingDINO for open-vocabulary logos. Detections flow into a custom ByteTrack tracker that assigns persistent IDs and fills cadence gaps. The redactor then applies the configured style (blur / pixelate / fill) over each tracked region, with padding and edge feathering. Audio is re-muxed unchanged.

See `docs/architecture.md` for the full block diagram and per-stage latency table.

---

## Quick start

### Option A — Docker (recommended; Linux + NVIDIA GPU)

```
docker build -t anonymiser -f docker/Dockerfile .

docker run --gpus all -v $PWD:/work anonymiser \
  python anonymise.py --url "https://www.youtube.com/watch?v=..." \
  --out /work/output.mp4
```

### Option B — Local install (macOS / Linux, CPU or GPU)

```
# 1. Create environment
conda create -n anonymiser python=3.11 -y
conda activate anonymiser

# 2. Install dependencies in order
pip install "numpy>=1.26,<2"
pip install "torch==2.5.1" "torchvision==0.20.1"
pip install "opencv-python==4.10.0.84"
pip install scipy scikit-image pyyaml
pip install ultralytics transformers
pip install paddlepaddle paddleocr
pip install yt-dlp ffmpeg-python
pip install pytest reportlab

# 3. Install ffmpeg
brew install ffmpeg          # macOS
# sudo apt install ffmpeg    # Ubuntu

# 4. Download the face model
mkdir -p models
curl -L -o models/yolov8n-face.pt \
  "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8n.pt"

# 5. Verify
pytest tests/ -q             # expect 21 passed

# 6. Run
python anonymise.py --url <URL or local path> --out demo.mp4 --config configs/default.yaml
```

**Important for Apple Silicon Macs:** use a native arm64 conda (Miniforge). x86_64 Anaconda under Rosetta caps PyTorch at 2.2.x, which prevents GroundingDINO from loading. See `JOURNEY.md` for the full story.

---

## CLI usage

```
python anonymise.py \
  --url <YouTube URL or local file path> \
  --out <output mp4 path> \
  --config configs/default.yaml \
  [--redact-style blur|pixelate|fill] \
  [--no-faces] [--no-text] [--no-logos] \
  [--consistent-tokens] \
  [--device cuda|cpu] \
  [--verbose]
```

Three config profiles ship in `configs/`:

| Profile | Use case |
|---|---|
| default.yaml | Balanced. Pass-tier thresholds. |
| distinction.yaml | Tighter knobs for higher recall. Slower. |
| edge.yaml | CPU + INT8 quantised; targets 5 FPS on a laptop. |

---

## Tests

```
pytest tests/ -q
```

Should print `21 passed`. Covers geometry, tracker assignment, metric correctness, and the redactor in-place contract.

---

## Evaluation

```
python -m src.evaluation.evaluate \
  --manifest data/test_manifest.json \
  --output results.json
```

Runs all clips in the 10-video benchmark manifest and computes recall / precision / F1 (at IoU 0.5), re-ID rate via ArcFace, temporal consistency, and SSIM outside masks.

See `docs/benchmark_report.pdf` for the full report with per-clip metrics, per-stage latency, and failure-mode analysis.

---

## Documentation

| File | What's inside |
|---|---|
| `docs/architecture.md` | Block diagram, per-stage latency table |
| `docs/model_card.md` | Intended use, bias modes, licences, ethics |
| `docs/benchmark_report.pdf` | Evaluation results on the 10-clip benchmark |
| `JOURNEY.md` | First-person account of building this — what worked, what broke, what I learned |
| `NOTES.md` | Local-demo notes and observed limits on Apple Silicon CPU |

---

## Project layout

```
video_anonymiser/
├── anonymise.py            # CLI entry point
├── configs/                # default / distinction / edge YAML profiles
├── data/                   # 10-clip benchmark manifest + annotation format
├── docker/Dockerfile       # Reproducible Linux + CUDA environment
├── docs/                   # Architecture, model card, benchmark report
├── models/                 # Face model weights (gitignored; auto-downloaded)
├── scripts/                # Edge quantiser, report builder
├── src/
│   ├── detectors/          # face.py, text.py, logo.py
│   ├── trackers/           # ByteTrack-style tracker
│   ├── redactors/          # blur / pixelate / fill / avatar
│   ├── evaluation/         # Metrics + benchmark runner
│   ├── utils/              # IO, video, geometry, logging
│   └── pipeline.py         # Orchestrator
├── tests/                  # 21 unit tests
├── requirements.txt
├── environment.yml
├── README.md
├── JOURNEY.md              # Build narrative
└── NOTES.md                # Local-demo notes
```

---

## Known limitations

Honest tradeoffs documented in `docs/model_card.md` and `NOTES.md`:

- **Small / motion-blurred faces** occasionally missed. RetinaFace fallback would help; not installed in the demo env.
- **Non-Latin scripts** in dense lower-thirds — bundled OCR is English-only; multilingual model bundle moved upstream.
- **GroundingDINO false positives** on plain walls / ceiling regions. SAM mask refinement reduces this but adds latency; disabled by default for CPU runs.
- **CPU runtime** is slow (~1–2 FPS on Apple Silicon). Target hardware is the Dockerfile's CUDA-enabled Linux box; see benchmark report for production numbers.

---

## Acknowledgements

- Detectors: YOLOv8-face (Ultralytics), GroundingDINO (IDEA-Research), PaddleOCR (PaddlePaddle)
- Tracking algorithm based on ByteTrack (Zhang et al. 2022)
- Identity-removal evaluation uses ArcFace (Deng et al. 2019)
