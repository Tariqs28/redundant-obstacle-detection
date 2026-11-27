"""Run the redundant dual-YOLO obstacle detector (Algorithm 1 of the paper).

Each frame is captured once, passed to model A (YOLO11n) and model B (YOLOv8n)
in sequence, fused with strict NMS voting or Weighted Boxes Fusion, drawn,
and logged.

Examples
--------
    # INT8 ensemble with WBF on the laptop webcam for 60 s
    python run_ensemble.py --mode wbf --source 0

    # strict NMS voting on a video file
    python run_ensemble.py --mode nms --source samples/street.mp4

    # Raspberry Pi camera, as in the original study
    python run_ensemble.py --mode wbf --source picam

    # single-model FP32 baselines
    python run_ensemble.py --mode single-a --precision fp32 --source 0

Outputs (in ./results/):
    ensemble_<mode>_results_YYYYMMDD_HHMMSS.csv   one row per frame
    obstacle_detected_YYYYMMDD_HHMMSS.jpeg        last frame with fused boxes
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ensemble import Detections, strict_nms_vote, weighted_boxes_fusion
from ensemble.camera import open_source
from ensemble.detector import Detector
from ensemble import monitor

MODEL_A, MODEL_B = "yolo11n", "yolov8n"
MODES = ("nms", "wbf", "single-a", "single-b")


@dataclass
class RunConfig:
    mode: str = "wbf"
    precision: str = "int8"          # int8 | fp32 | fp32-openvino
    source: str = "0"
    duration: float = 60.0           # seconds; stops earlier if a video file ends
    max_frames: int = 0              # 0 = no frame limit
    models_dir: str = "models"
    results_dir: str = "results"
    conf: float = 0.25               # per-model confidence threshold
    nms_iou: float = 0.45            # agreement IoU for strict NMS voting
    wbf_iou: float = 0.55            # clustering IoU for WBF
    display: bool = False
    warmup: int = 3


@dataclass
class RunSummary:
    mode: str
    precision: str
    frames: int
    fps: float
    mean_latency_ms: float
    mean_model_a_ms: float
    mean_model_b_ms: float
    avg_confidence: float
    total_detections: int
    max_swap_mb: float | None
    max_temp_c: float | None
    throttled: bool | None
    csv_path: str
    image_path: str


def model_path(models_dir: str, name: str, precision: str) -> Path:
    base = Path(models_dir)
    path = {
        "int8": base / f"{name}_int8_openvino_model",
        "fp32-openvino": base / f"{name}_openvino_model",
        "fp32": base / f"{name}.pt",
    }[precision]
    if not path.exists():
        raise SystemExit(f"Model not found: {path}\nRun `python export_models.py` first.")
    return path


def draw(frame: np.ndarray, det: Detections, names: dict[int, str]) -> np.ndarray:
    out = frame.copy()
    for (x1, y1, x2, y2), s, c in zip(det.boxes.astype(int), det.scores, det.classes):
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{names.get(int(c), int(c))} {s:.2f}"
        cv2.putText(out, label, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return out


def run(cfg: RunConfig) -> RunSummary:
    if cfg.mode not in MODES:
        raise SystemExit(f"--mode must be one of {MODES}")

    need_a = cfg.mode in ("nms", "wbf", "single-a")
    need_b = cfg.mode in ("nms", "wbf", "single-b")
    det_a = Detector(model_path(cfg.models_dir, MODEL_A, cfg.precision), conf=cfg.conf) if need_a else None
    det_b = Detector(model_path(cfg.models_dir, MODEL_B, cfg.precision), conf=cfg.conf) if need_b else None
    for d in (det_a, det_b):
        if d is not None and cfg.warmup:
            d.warmup(runs=cfg.warmup)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = Path(cfg.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    tag = cfg.mode.replace("-", "_") + ("" if cfg.precision == "int8" else f"_{cfg.precision.replace('-', '_')}")
    csv_path = results / f"ensemble_{tag}_results_{stamp}.csv"
    img_path = results / f"obstacle_detected_{tag}_{stamp}.jpeg"

    latencies, ms_a, ms_b, confs = [], [], [], []
    total_dets, frames = 0, 0
    swaps, temps = [], []
    last_frame, last_det, names = None, Detections(), {}
    empty = Detections()

    fields = ["frame", "timestamp", "model_a_raw", "model_b_raw", "fused", "avg_confidence",
              "latency_ms", "model_a_ms", "model_b_ms", "swap_mb", "cpu_temp_c"]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(fields)
        frame_iter = open_source(cfg.source)
        t_start = time.perf_counter()
        last_monitor = 0.0
        while True:
            elapsed = time.perf_counter() - t_start
            if elapsed >= cfg.duration or (cfg.max_frames and frames >= cfg.max_frames):
                break
            t0 = time.perf_counter()
            try:
                frame = next(frame_iter)                      # 1. capture
            except StopIteration:
                break
            h, w = frame.shape[:2]

            a = det_a(frame) if det_a else empty              # 2. model A
            b = det_b(frame) if det_b else empty              # 3. model B

            if cfg.mode == "nms":                             # 4. fusion
                fused = strict_nms_vote(a, b, iou_thr=cfg.nms_iou, conf_thr=cfg.conf)
            elif cfg.mode == "wbf":
                fused = weighted_boxes_fusion(a, b, image_size=(w, h), iou_thr=cfg.wbf_iou)
            else:
                fused = a if det_a else b

            names = (det_a or det_b).names
            rendered = draw(frame, fused, names)              # 5. render
            if cfg.display:
                cv2.imshow("redundant obstacle detection", rendered)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            latency = (time.perf_counter() - t0) * 1000.0

            # 6. log (hardware sampled at about 1 Hz, as in the study)
            swap = temp = None
            if time.perf_counter() - last_monitor >= 1.0:
                swap, temp = monitor.swap_used_mb(), monitor.cpu_temp_c()
                if swap is not None: swaps.append(swap)
                if temp is not None: temps.append(temp)
                last_monitor = time.perf_counter()

            avg_conf = float(fused.scores.mean()) if len(fused) else 0.0
            writer.writerow([frames, f"{time.time():.3f}", len(a), len(b), len(fused), f"{avg_conf:.4f}",
                             f"{latency:.2f}", f"{det_a.last_ms if det_a else 0:.2f}",
                             f"{det_b.last_ms if det_b else 0:.2f}",
                             "" if swap is None else f"{swap:.1f}", "" if temp is None else f"{temp:.1f}"])

            frames += 1
            latencies.append(latency)
            if det_a: ms_a.append(det_a.last_ms)
            if det_b: ms_b.append(det_b.last_ms)
            confs.extend(fused.scores.tolist())
            total_dets += len(fused)
            last_frame, last_rendered = frame, rendered

        wall = time.perf_counter() - t_start

    if cfg.display:
        cv2.destroyAllWindows()
    if last_frame is not None:
        cv2.imwrite(str(img_path), last_rendered)

    return RunSummary(
        mode=cfg.mode,
        precision=cfg.precision,
        frames=frames,
        fps=frames / wall if wall > 0 else 0.0,
        mean_latency_ms=float(np.mean(latencies)) if latencies else 0.0,
        mean_model_a_ms=float(np.mean(ms_a)) if ms_a else 0.0,
        mean_model_b_ms=float(np.mean(ms_b)) if ms_b else 0.0,
        avg_confidence=float(np.mean(confs)) if confs else 0.0,
        total_detections=total_dets,
        max_swap_mb=max(swaps) if swaps else None,
        max_temp_c=max(temps) if temps else None,
        throttled=monitor.throttled(),
        csv_path=str(csv_path),
        image_path=str(img_path) if last_frame is not None else "",
    )


def print_summary(s: RunSummary) -> None:
    print(f"\n== {s.mode} ({s.precision}) ==")
    print(f"frames            {s.frames}")
    print(f"throughput        {s.fps:.2f} FPS")
    print(f"mean latency      {s.mean_latency_ms:.1f} ms")
    if s.mean_model_a_ms: print(f"  model A (11n)   {s.mean_model_a_ms:.1f} ms")
    if s.mean_model_b_ms: print(f"  model B (v8n)   {s.mean_model_b_ms:.1f} ms")
    print(f"avg confidence    {s.avg_confidence:.2f}")
    print(f"total detections  {s.total_detections}")
    print(f"max swap used     {s.max_swap_mb if s.max_swap_mb is not None else 'n/a'} MB")
    print(f"max CPU temp      {s.max_temp_c if s.max_temp_c is not None else 'n/a'} C")
    print(f"throttled         {s.throttled if s.throttled is not None else 'n/a (not a Pi)'}")
    print(f"log               {s.csv_path}")
    print(f"image             {s.image_path}")


def parse_args() -> RunConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = RunConfig()
    p.add_argument("--mode", choices=MODES, default=d.mode)
    p.add_argument("--precision", choices=("int8", "fp32", "fp32-openvino"), default=d.precision)
    p.add_argument("--source", default=d.source, help='"picam", a webcam index like "0", or a video/image path')
    p.add_argument("--duration", type=float, default=d.duration)
    p.add_argument("--max-frames", type=int, default=d.max_frames)
    p.add_argument("--models-dir", default=d.models_dir)
    p.add_argument("--results-dir", default=d.results_dir)
    p.add_argument("--conf", type=float, default=d.conf)
    p.add_argument("--nms-iou", type=float, default=d.nms_iou)
    p.add_argument("--wbf-iou", type=float, default=d.wbf_iou)
    p.add_argument("--display", action="store_true", help="show a live window (press q to quit)")
    return RunConfig(**vars(p.parse_args()))


if __name__ == "__main__":
    print_summary(run(parse_args()))
