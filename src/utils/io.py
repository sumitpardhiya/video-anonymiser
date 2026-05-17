"""IO helpers: resolve URLs to local video files."""
from __future__ import annotations

import hashlib
import logging
import os
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def is_url(s: str) -> bool:
    return s.startswith(("http://", "https://", "ftp://"))


def ensure_local_video(src: str, cfg: dict) -> Path:
    """Return a local Path for `src`. Downloads via yt-dlp if it's a URL."""
    if not is_url(src):
        p = Path(src).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Local video not found: {p}")
        return p
    return download_video(src, cfg)


def download_video(url: str, cfg: dict) -> Path:
    """Download `url` with yt-dlp; cache by URL hash."""
    tmp = Path(cfg["io"]["temp_dir"])
    tmp.mkdir(parents=True, exist_ok=True)

    url_hash = hashlib.sha1(url.encode()).hexdigest()[:12]
    out_template = tmp / f"{url_hash}.%(ext)s"

    # Check cache
    existing = list(tmp.glob(f"{url_hash}.*"))
    existing = [p for p in existing if p.suffix.lower() in {".mp4", ".mkv", ".webm"}]
    if existing:
        log.info("Cache hit for %s -> %s", url, existing[0])
        return existing[0]

    fmt = cfg["io"]["ytdlp_format"]
    cmd = [
        "yt-dlp",
        "-f", fmt,
        "--merge-output-format", "mp4",
        "-o", str(out_template),
        "--no-playlist",
        "--no-warnings",
        url,
    ]
    log.info("yt-dlp: downloading %s", url)
    subprocess.run(cmd, check=True)

    # Find what got written
    candidates = list(tmp.glob(f"{url_hash}.*"))
    candidates = [p for p in candidates if p.suffix.lower() in {".mp4", ".mkv", ".webm"}]
    if not candidates:
        raise RuntimeError(f"yt-dlp produced no video for {url}")
    return candidates[0]
