"""Download the two YOLO nano models and export them to OpenVINO (FP32 and INT8).

    python export_models.py

Creates, inside ./models/:

    yolo11n.pt, yolov8n.pt                         original PyTorch FP32 weights
    yolo11n_openvino_model/, yolov8n_openvino_model/            OpenVINO FP32 IR
    yolo11n_int8_openvino_model/, yolov8n_int8_openvino_model/  OpenVINO INT8 IR

INT8 conversion is post-training quantisation with OpenVINO NNCF (Ultralytics
calls ``nncf.quantize`` under the hood), calibrated on the 128-image COCO
subset ``coco128``. No retraining is involved.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

MODELS = ("yolo11n", "yolov8n")


def dir_size_mb(path: Path) -> float:
    files = [path] if path.is_file() else list(path.rglob("*"))
    return sum(f.stat().st_size for f in files if f.is_file()) / 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="models", help="output folder (default: models)")
    parser.add_argument("--calib-data", default="coco128.yaml", help="calibration dataset (default: coco128.yaml, 128 images)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--skip-int8", action="store_true", help="only export FP32")
    args = parser.parse_args()

    from ultralytics import YOLO

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    cwd = Path.cwd()
    os.chdir(out)  # Ultralytics downloads weights into the working directory
    try:
        rows = []
        for name in MODELS:
            model = YOLO(f"{name}.pt")  # downloads on first use
            fp32_ir = Path(model.export(format="openvino", imgsz=args.imgsz, half=False))
            row = [name, dir_size_mb(Path(f"{name}.pt")), dir_size_mb(fp32_ir), None]
            if not args.skip_int8:
                int8_ir = Path(model.export(format="openvino", imgsz=args.imgsz, int8=True, data=args.calib_data))
                row[3] = dir_size_mb(int8_ir)
            rows.append(row)
            if Path(f"{name}.onnx").exists():  # intermediate file, not needed
                os.remove(f"{name}.onnx")
    finally:
        os.chdir(cwd)

    print("\nModel sizes (MB)")
    print(f"{'model':10} {'PyTorch FP32':>13} {'OpenVINO FP32':>14} {'OpenVINO INT8':>14}")
    for name, pt, fp32, int8 in rows:
        int8_s = f"{int8:14.1f}" if int8 is not None else f"{'-':>14}"
        print(f"{name:10} {pt:13.1f} {fp32:14.1f} {int8_s}")


if __name__ == "__main__":
    main()
