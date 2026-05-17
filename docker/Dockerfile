# Reproducible GPU environment for the video anonymisation pipeline.
# Base: PyTorch 2.3 + CUDA 12.1 on Ubuntu 22.04.
#
# Build:   docker build -f docker/Dockerfile -t video-anonymiser:latest .
# Run:     docker run --gpus all -v $(pwd)/output:/workspace/output \
#              video-anonymiser:latest python anonymise.py --url <URL>

FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TOKENIZERS_PARALLELISM=false

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Python deps
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && python -m spacy download en_core_web_sm

# Pre-pull model weights so the first run doesn't stall on network.
# (Cached layer; only re-runs when models change.)
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" || true

# Copy source last for fast iterative rebuilds
COPY . /workspace
ENV PYTHONPATH=/workspace

ENTRYPOINT []
CMD ["python", "anonymise.py", "--help"]
