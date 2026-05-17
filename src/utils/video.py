"""
Thin video IO wrappers over OpenCV + ffmpeg.

We decode with OpenCV (fast, simple) and write with ffmpeg (better codec control
and to mux the original audio back in).
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)


class VideoReader:
    """Iterates over (frame_idx, BGR ndarray)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video {self.path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        log.info(
            "Video %s :: %dx%d @ %.2f FPS, %d frames",
            self.path.name, self.width, self.height, self.fps, self.frame_count,
        )

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield idx, frame
            idx += 1

    def close(self) -> None:
        self.cap.release()


class VideoWriter:
    """Writes BGR frames to disk via ffmpeg pipe; re-muxes original audio if asked."""

    def __init__(
        self,
        path: Path,
        fps: float,
        width: int,
        height: int,
        codec: str = "libx264",
        crf: int = 18,
        preserve_audio_from: Optional[Path] = None,
    ):
        self.path = Path(path)
        self.preserve_audio_from = preserve_audio_from

        # Stage 1: encode video-only to a temp file, then mux audio in close().
        self._tmp_video = self.path.with_suffix(".video_only.mp4")

        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "bgr24",
            "-r", f"{fps:.3f}",
            "-i", "-",
            "-an",
            "-vcodec", codec,
            "-crf", str(crf),
            "-preset", "medium",
            "-pix_fmt", "yuv420p",
            str(self._tmp_video),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def write(self, frame_bgr: np.ndarray) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(frame_bgr.tobytes())

    def close(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        self.proc.wait()

        if self.preserve_audio_from is not None and Path(self.preserve_audio_from).exists():
            # Mux original audio back in
            mux_cmd = [
                "ffmpeg", "-y",
                "-i", str(self._tmp_video),
                "-i", str(self.preserve_audio_from),
                "-c:v", "copy",
                "-c:a", "aac",
                "-map", "0:v:0",
                "-map", "1:a:0?",   # ? = optional; some sources have no audio
                "-shortest",
                str(self.path),
            ]
            subprocess.run(mux_cmd, check=False, stderr=subprocess.DEVNULL)
            try:
                self._tmp_video.unlink()
            except FileNotFoundError:
                pass
        else:
            self._tmp_video.rename(self.path)
