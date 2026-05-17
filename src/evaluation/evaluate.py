"""
src/evaluation/evaluate.py — runs the pipeline on every clip listed in a
manifest, computes per-clip and aggregate metrics, and writes results.

Manifest format (data/test_manifest.json):
{
  "clips": [
    {
      "name": "news_lower_third_01",
      "domain": "broadcast_tv",
      "video": "data/clips/news_lower_third_01.mp4",
      "annotations": "data/annotations/news_lower_third_01.json"
    },
    ...
  ]
}

Annotations format (one JSON per clip):
{
  "fps": 25.0,
  "frames": {
    "0": {
      "faces": [[x1,y1,x2,y2], ...],
      "text":  [[x1,y1,x2,y2,"BREAKING NEWS"], ...],
      "logos": [[x1,y1,x2,y2,"channel-watermark"], ...]
    },
    ...
  }
}
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.evaluation.metrics import (
    aggregate_metrics,
    detection_metrics,
    reid_rate,
    ssim_outside_masks,
    temporal_consistency,
)
from src.pipeline import AnonymisationPipeline
from src.utils.logging import setup_logging
from src.utils.types import Track

log = logging.getLogger("evaluate")


# ---------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the benchmark evaluation suite.")
    p.add_argument("--manifest", required=True, help="Path to test_manifest.json")
    p.add_argument("--out", default="benchmark", help="Output directory.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------
class _ReIDEmbedder:
    """Thin wrapper over insightface for re-ID evaluation."""

    def __init__(self, device: str):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=0 if device == "cuda" else -1)

    def get_embedding(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = image_bgr[:, :, ::-1]
        faces = self.app.get(rgb)
        if not faces:
            # Failure to embed counts as successful anonymisation (no match possible)
            return np.zeros(512, dtype=np.float32)
        return faces[0].normed_embedding


# ---------------------------------------------------------------------
def evaluate_clip(
    cfg: dict,
    clip: dict,
    pipeline: AnonymisationPipeline,
    embedder,
    out_dir: Path,
) -> dict:
    log.info("=== %s (%s) ===", clip["name"], clip["domain"])
    video_in = Path(clip["video"])
    anno = json.loads(Path(clip["annotations"]).read_text())

    redacted_out = out_dir / "redacted" / f"{clip['name']}.mp4"
    redacted_out.parent.mkdir(parents=True, exist_ok=True)

    # 1. Run the pipeline (but also capture per-frame predicted boxes/tracks).
    instrumented = _InstrumentedPipeline(cfg)
    instrumented.run(video_in, redacted_out)

    # 2. Compare predictions to GT, frame by frame.
    per_frame: dict[str, list[dict]] = defaultdict(list)
    for frame_idx_str, gt in anno["frames"].items():
        idx = int(frame_idx_str)
        preds = instrumented.predictions_by_frame.get(idx, [])

        for cat in ("face", "text", "logo"):
            gt_boxes = [tuple(b[:4]) for b in gt.get(_anno_key(cat), [])]
            pred_boxes = [d.xyxy for d in preds if d.category == cat]
            per_frame[cat].append(
                detection_metrics(pred_boxes, gt_boxes, cfg["evaluation"]["iou_match_threshold"])
            )

    aggregates = {cat: aggregate_metrics(per_frame[cat]) for cat in ("face", "text", "logo")}

    # 3. Re-ID rate on face crops.
    reid = reid_rate(
        instrumented.original_face_crops,
        instrumented.redacted_face_crops,
        embedder,
        sim_threshold=cfg["evaluation"]["reid_similarity_threshold"],
    )

    # 4. SSIM (sampled to 30 frames evenly across clip).
    ssim_score = ssim_outside_masks(
        instrumented.sampled_original_frames,
        instrumented.sampled_redacted_frames,
        instrumented.sampled_masks,
        window=cfg["evaluation"]["ssim_window"],
    )

    # 5. Temporal consistency.
    tc = temporal_consistency(instrumented.tracks_by_frame)

    # 6. FPS from the pipeline stats.
    fps = instrumented.last_stats["fps"]

    result = {
        "clip": clip["name"],
        "domain": clip["domain"],
        "face": aggregates["face"],
        "text": aggregates["text"],
        "logo": aggregates["logo"],
        "reid_rate": reid,
        "ssim": ssim_score,
        "temporal_consistency": tc,
        "fps": fps,
    }
    log.info(
        "  face R/P: %.3f/%.3f | text R/P: %.3f/%.3f | logo R/P: %.3f/%.3f | "
        "reid %.3f | ssim %.3f | tc %.3f | %.1f FPS",
        aggregates["face"]["recall"], aggregates["face"]["precision"],
        aggregates["text"]["recall"], aggregates["text"]["precision"],
        aggregates["logo"]["recall"], aggregates["logo"]["precision"],
        reid, ssim_score, tc, fps,
    )
    return result


def _anno_key(cat: str) -> str:
    return {"face": "faces", "text": "text", "logo": "logos"}[cat]


# ---------------------------------------------------------------------
class _InstrumentedPipeline(AnonymisationPipeline):
    """Pipeline that records per-frame detections, tracks, and crops for evaluation."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.predictions_by_frame: dict[int, list] = {}
        self.tracks_by_frame: list[list[Track]] = []
        self.original_face_crops: list[np.ndarray] = []
        self.redacted_face_crops: list[np.ndarray] = []
        self.sampled_original_frames: list[np.ndarray] = []
        self.sampled_redacted_frames: list[np.ndarray] = []
        self.sampled_masks: list[np.ndarray] = []
        self.last_stats = {}

    def run(self, in_path, out_path):
        from src.utils.video import VideoReader, VideoWriter
        reader = VideoReader(in_path)
        writer = VideoWriter(
            out_path,
            fps=reader.fps,
            width=reader.width,
            height=reader.height,
            codec=self.cfg["io"]["output_codec"],
            crf=self.cfg["io"]["output_crf"],
            preserve_audio_from=None,   # eval doesn't need audio
        )
        stats = {"frames": 0, "face_redactions": 0, "text_redactions": 0, "logo_redactions": 0, "stage_ms": {}}
        t0 = time.time()

        # We'll sample 30 evenly-spaced frames for SSIM
        total = reader.frame_count
        sample_idxs = set(np.linspace(0, max(total - 1, 0), 30, dtype=int).tolist())

        for frame_idx, frame in reader:
            stats["frames"] += 1
            dets = self._detect(frame, frame_idx, stats)
            tracks = self._track(dets, frame.shape, frame_idx, stats)
            out_frame = self._redact(frame, tracks, stats)
            writer.write(out_frame)

            self.predictions_by_frame[frame_idx] = dets
            self.tracks_by_frame.append(tracks)

            # Cache crops for re-ID metric (sample up to 100)
            if len(self.original_face_crops) < 100:
                for t in tracks:
                    if t.category != "face":
                        continue
                    x1, y1, x2, y2 = [int(v) for v in t.xyxy]
                    if x2 - x1 < 24 or y2 - y1 < 24:
                        continue
                    self.original_face_crops.append(frame[y1:y2, x1:x2].copy())
                    self.redacted_face_crops.append(out_frame[y1:y2, x1:x2].copy())

            if frame_idx in sample_idxs:
                self.sampled_original_frames.append(frame.copy())
                self.sampled_redacted_frames.append(out_frame.copy())
                # Reconstruct a binary mask of redacted pixels by diffing
                diff = cv2.absdiff(frame, out_frame).sum(axis=2)
                self.sampled_masks.append((diff > 1).astype(np.uint8))

        reader.close()
        writer.close()
        stats["fps"] = stats["frames"] / max(time.time() - t0, 1e-6)
        self.last_stats = stats


# ---------------------------------------------------------------------
def main() -> int:
    args = parse_args()
    setup_logging(verbose=args.verbose)

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.device == "cpu":
        cfg["device"]["use_cuda"] = False
        cfg["device"]["fp16"] = False

    manifest = json.loads(Path(args.manifest).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build the heavy embedder once, share across clips
    embedder = _ReIDEmbedder(args.device)
    pipeline = AnonymisationPipeline(cfg)

    results: list[dict] = []
    for clip in manifest["clips"]:
        results.append(evaluate_clip(cfg, clip, pipeline, embedder, out_dir))

    # Persist
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    _write_csv(out_dir / "results.csv", results)

    # Aggregate
    agg = _aggregate(results)
    (out_dir / "summary.json").write_text(json.dumps(agg, indent=2))
    log.info("====== SUMMARY ======")
    for k, v in agg.items():
        log.info("  %s: %s", k, v)

    return 0


def _write_csv(path: Path, results: list[dict]) -> None:
    cols = [
        "clip", "domain",
        "face_recall", "face_precision",
        "text_recall", "text_precision",
        "logo_recall", "logo_precision",
        "reid_rate", "ssim", "temporal_consistency", "fps",
    ]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            w.writerow([
                r["clip"], r["domain"],
                r["face"]["recall"], r["face"]["precision"],
                r["text"]["recall"], r["text"]["precision"],
                r["logo"]["recall"], r["logo"]["precision"],
                r["reid_rate"], r["ssim"], r["temporal_consistency"], r["fps"],
            ])


def _aggregate(results: list[dict]) -> dict:
    if not results:
        return {}
    mean = lambda key, sub: float(np.mean([r[key][sub] for r in results]))
    return {
        "n_clips": len(results),
        "face_recall_mean": mean("face", "recall"),
        "face_precision_mean": mean("face", "precision"),
        "text_recall_mean": mean("text", "recall"),
        "text_precision_mean": mean("text", "precision"),
        "logo_recall_mean": mean("logo", "recall"),
        "logo_precision_mean": mean("logo", "precision"),
        "text_logo_recall_combined": float(np.mean(
            [r["text"]["recall"] for r in results] + [r["logo"]["recall"] for r in results]
        )),
        "reid_rate_mean": float(np.mean([r["reid_rate"] for r in results])),
        "ssim_mean": float(np.mean([r["ssim"] for r in results])),
        "temporal_consistency_mean": float(np.mean([r["temporal_consistency"] for r in results])),
        "fps_mean": float(np.mean([r["fps"] for r in results])),
    }


if __name__ == "__main__":
    import sys
    sys.exit(main())
