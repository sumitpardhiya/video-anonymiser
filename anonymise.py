#!/usr/bin/env python3
"""
anonymise.py — entry point for the video anonymisation pipeline.

Usage:
    python anonymise.py --url <URL> [--out clean.mp4] [--config configs/default.yaml]

Accepts any publicly accessible URL via yt-dlp, or a local file path.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import yaml

from src.pipeline import AnonymisationPipeline
from src.utils.io import download_video, ensure_local_video
from src.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Anonymise faces, brand text, and logos from any internet video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--url", required=True, help="Public URL or local path to a video.")
    p.add_argument("--out", default="anonymised.mp4", help="Output video path.")
    p.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")

    # Per-category toggles
    p.add_argument("--no-faces", action="store_true", help="Disable face redaction.")
    p.add_argument("--no-text", action="store_true", help="Disable text/brand redaction.")
    p.add_argument("--no-logos", action="store_true", help="Disable logo redaction.")

    # Redaction style override (applies to all categories unless category-specific)
    p.add_argument(
        "--redact-style",
        choices=["blur", "pixelate", "fill"],
        default=None,
        help="Override redaction style for all categories.",
    )

    # Bonus features
    p.add_argument(
        "--consistent-tokens",
        action="store_true",
        help="Bonus: assign each person a stable anonymised avatar across the video.",
    )

    # Diagnostics
    p.add_argument("--report", action="store_true", help="Emit per-stage timing report.")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    if args.no_faces:
        cfg["face"]["enabled"] = False
    if args.no_text:
        cfg["text"]["enabled"] = False
    if args.no_logos:
        cfg["logo"]["enabled"] = False

    if args.redact_style is not None:
        cfg["redaction"]["face_style"] = args.redact_style
        cfg["redaction"]["text_style"] = args.redact_style
        cfg["redaction"]["logo_style"] = args.redact_style

    if args.device == "cpu":
        cfg["device"]["use_cuda"] = False
        cfg["device"]["fp16"] = False

    if args.consistent_tokens:
        cfg["identity_tokens"]["enabled"] = True
    return cfg


def main() -> int:
    args = parse_args()
    setup_logging(verbose=args.verbose)
    log = logging.getLogger("anonymise")

    cfg = load_config(args.config)
    cfg = apply_cli_overrides(cfg, args)

    # 1. Resolve URL -> local file (yt-dlp for streaming sources, no-op for local paths)
    log.info("Resolving input: %s", args.url)
    local_path = ensure_local_video(args.url, cfg)
    log.info("Local video: %s", local_path)

    # 2. Build pipeline
    pipeline = AnonymisationPipeline(cfg)

    # 3. Run
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    stats = pipeline.run(local_path, out_path)
    elapsed = time.time() - t0

    log.info("Done in %.1fs — wrote %s", elapsed, out_path)
    log.info(
        "FPS: %.2f | frames: %d | faces redacted: %d | text boxes: %d | logos: %d",
        stats["fps"],
        stats["frames"],
        stats["face_redactions"],
        stats["text_redactions"],
        stats["logo_redactions"],
    )

    if args.report:
        import json
        report_path = out_path.with_suffix(".report.json")
        with open(report_path, "w") as f:
            json.dump(stats, f, indent=2)
        log.info("Per-stage report: %s", report_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
