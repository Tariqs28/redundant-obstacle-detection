"""Run the four configurations from the study back to back and compare them.

    python benchmark.py --source 0 --duration 60
    python benchmark.py --source picam --duration 60      # on the Raspberry Pi

Configurations (paper, Section IV-A):
    1. Baseline A  - YOLO11n FP32, single model
    2. Baseline B  - YOLOv8n FP32, single model
    3. Ensemble    - both models INT8, strict NMS voting
    4. Ensemble    - both models INT8, Weighted Boxes Fusion

Writes results/benchmark_summary_<timestamp>.md and .csv.
"""

from __future__ import annotations

import argparse
import csv
import platform
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from run_ensemble import RunConfig, print_summary, run

CONFIGS = [
    ("YOLO11n FP32", "single-a", "fp32"),
    ("YOLOv8n FP32", "single-b", "fp32"),
    ("INT8 ensemble / NMS", "nms", "int8"),
    ("INT8 ensemble / WBF", "wbf", "int8"),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0")
    p.add_argument("--duration", type=float, default=60.0, help="seconds per configuration")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--models-dir", default="models")
    p.add_argument("--results-dir", default="results")
    args = p.parse_args()

    rows = []
    for label, mode, precision in CONFIGS:
        cfg = RunConfig(mode=mode, precision=precision, source=args.source, duration=args.duration,
                        max_frames=args.max_frames, models_dir=args.models_dir, results_dir=args.results_dir)
        s = run(cfg)
        print_summary(s)
        rows.append((label, s))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.results_dir)
    md = out / f"benchmark_summary_{stamp}.md"
    with open(md, "w") as fh:
        fh.write(f"# Benchmark ({stamp})\n\n")
        fh.write(f"Machine: `{platform.platform()}` / `{platform.processor() or platform.machine()}`  \n")
        fh.write(f"Source: `{args.source}`, {args.duration:g} s per configuration\n\n")
        fh.write("| Config | FPS | Latency (ms) | Avg. conf. | Detections | Frames |\n|---|---:|---:|---:|---:|---:|\n")
        for label, s in rows:
            fh.write(f"| {label} | {s.fps:.2f} | {s.mean_latency_ms:.1f} | {s.avg_confidence:.2f} "
                     f"| {s.total_detections} | {s.frames} |\n")
    with open(out / f"benchmark_summary_{stamp}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", *asdict(rows[0][1]).keys()])
        w.writeheader()
        for label, s in rows:
            w.writerow({"config": label, **asdict(s)})
    print(f"\nSummary written to {md}")
    print(md.read_text())


if __name__ == "__main__":
    main()
