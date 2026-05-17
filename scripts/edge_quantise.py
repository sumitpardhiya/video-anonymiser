"""
scripts/edge_quantise.py — produce INT8 ONNX versions of the face detector
suitable for CPU-only deployment at ≥5 FPS (bonus challenge).

Usage:
    python scripts/edge_quantise.py --out models/edge/

We focus on the face detector because:
  - It runs every frame (highest CPU cost).
  - YOLOv8-face has a clean ONNX export path.
  - PaddleOCR and GroundingDINO can be swapped to lighter mobile variants in
    the same step (paddleocr_mobile_v4, mobileSAM) without retraining.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger("edge_quantise")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def export_yolo_onnx(out_dir: Path) -> Path:
    from ultralytics import YOLO
    log.info("Exporting YOLOv8n-face to ONNX")
    model = YOLO("yolov8n-face.pt")
    onnx_path = model.export(format="onnx", imgsz=640, simplify=True, dynamic=False, opset=17)
    target = out_dir / "face_fp32.onnx"
    Path(onnx_path).rename(target)
    return target


def quantise_int8(fp32_path: Path, out_path: Path, calib_images_dir: Path) -> None:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    import cv2

    class _Reader(CalibrationDataReader):
        def __init__(self, image_paths: list[Path]):
            self.it = iter(image_paths)

        def get_next(self):
            try:
                p = next(self.it)
            except StopIteration:
                return None
            img = cv2.imread(str(p))
            img = cv2.resize(img, (640, 640))
            img = img[:, :, ::-1].astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))[None]
            return {"images": img}

    calib = sorted(calib_images_dir.glob("*.jpg")) + sorted(calib_images_dir.glob("*.png"))
    if not calib:
        log.warning("No calibration images found in %s — using random data (worse accuracy).", calib_images_dir)

        class _Random(CalibrationDataReader):
            def __init__(self):
                self.i = 0

            def get_next(self):
                if self.i >= 32:
                    return None
                self.i += 1
                return {"images": np.random.rand(1, 3, 640, 640).astype(np.float32)}

        reader = _Random()
    else:
        log.info("Using %d calibration images from %s", len(calib), calib_images_dir)
        reader = _Reader(calib[:200])

    log.info("Running INT8 static quantisation")
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(out_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
        per_channel=True,
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="models/edge")
    p.add_argument("--calib-images", default="data/calibration")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fp32 = export_yolo_onnx(out_dir)
    int8 = out_dir / "face_int8.onnx"
    quantise_int8(fp32, int8, Path(args.calib_images))

    log.info("Done. fp32=%s int8=%s", fp32, int8)
    log.info("Test with: python anonymise.py --device cpu --config configs/edge.yaml --url <URL>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
