"""Thin wrapper around an Ultralytics YOLO model (PyTorch or OpenVINO IR)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .fusion import Detections


class Detector:
    """Runs one YOLO model on a BGR frame and returns its raw detections.

    ``model_path`` can be a ``.pt`` file (FP32 PyTorch) or an exported
    ``*_openvino_model/`` directory (FP32 or INT8 OpenVINO IR). Ultralytics
    picks the matching runtime automatically.
    """

    def __init__(self, model_path: str | Path, conf: float = 0.25, imgsz: int = 640):
        from ultralytics import YOLO

        self.path = Path(model_path)
        self.name = self.path.name
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLO(str(self.path), task="detect")
        self.names: dict[int, str] = {}
        self.last_ms = 0.0

    def __call__(self, frame_bgr: np.ndarray) -> Detections:
        t0 = time.perf_counter()
        result = self.model.predict(
            frame_bgr, imgsz=self.imgsz, conf=self.conf, verbose=False
        )[0]
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.names = result.names
        b = result.boxes
        if b is None or len(b) == 0:
            return Detections()
        return Detections(
            b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(np.int64)
        )

    def warmup(self, shape: tuple[int, int, int] = (480, 640, 3), runs: int = 3) -> None:
        """Run a few dummy inferences so the first timed frame is representative."""
        dummy = np.zeros(shape, dtype=np.uint8)
        for _ in range(runs):
            self(dummy)
