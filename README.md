# Redundant Obstacle Detection on Raspberry Pi 5

**Two quantised YOLO models cross-check each other in real time on a CPU-only edge device, so a single detector failure is no longer a single point of failure.**

![Tests](https://github.com/YOUR-USERNAME/redundant-obstacle-detection/actions/workflows/tests.yml/badge.svg)

Course project · Frankfurt University of Applied Sciences · Winter semester 2025/26
Hassan Rauf · Amit Ephraim Sadhu · **Mohd Tariq Khan**

<p align="center">
  <img src="docs/images/live-detection-pi5.png" width="560" alt="Live detection on Raspberry Pi 5">
  <br><em>Live output of the INT8 + WBF ensemble on the Raspberry Pi 5 with Pi Camera V3 (original study).</em>
</p>

---

## The problem

Many electric vehicles rely mainly on cameras for obstacle detection. If that one detector fails, for example in low light or through occlusion, nothing catches the miss. Safety standards such as ISO 26262 handle this with **independent redundancy**: two channels that check each other.

Running two neural networks on a cheap embedded CPU is slow, though. Two FP32 YOLO models in sequence take about **400 ms per frame**. At 60 mph a car covers about 11 m in that time. The target was **under 300 ms**.

**Research question:** can post-training INT8 quantisation make a two-model YOLO ensemble fit within real-time limits on a Raspberry Pi 5, and what trade-off does the choice of fusion strategy create?

## How it works

```
Pi Camera / webcam ─► preprocess ─┬─► YOLO11n  INT8 (Model A, primary)  ─┐
      640×480                     │                                      ├─► fusion: strict NMS | WBF ─► render + CSV log
                                  └─► YOLOv8n  INT8 (Model B, validator) ─┘
```

- **Two different architectures.** YOLO11n (2.6 M parameters) and YOLOv8n (3.2 M) have different backbones and heads, so they are less likely to miss the same object.
- **Post-training INT8 quantisation** with OpenVINO NNCF, calibrated on 128 COCO images, with no retraining.
- **Two fusion strategies, switchable at runtime:**
  - **Strict NMS voting** (precision-first): a detection survives only if both models agree (same class, IoU > 0.45). One model's hallucination can't trigger anything on its own, which guards against phantom braking.
  - **Weighted Boxes Fusion** (recall-first): overlapping boxes are averaged by confidence. A box seen by only one model is kept with half its confidence, which protects against missed obstacles.

## Results (original study, Raspberry Pi 5)

<p align="center"><img src="docs/images/results-pi5.png" width="900" alt="FPS, latency and detection counts"></p>

| Configuration | FPS | Latency | Avg. confidence | Detections (60 s) |
|---|---:|---:|---:|---:|
| YOLO11n FP32 (single) | 4.67 | 204.9 ms | 0.61 | 208 |
| YOLOv8n FP32 (single) | 5.09 | 187.7 ms | 0.68 | 148 |
| **INT8 ensemble + strict NMS** | 3.37 | **284.5 ms** | 0.35 | 17 |
| **INT8 ensemble + WBF** | 3.41 | **278.1 ms** | 0.47 | 113 |

**Key findings**

1. **Quantisation makes redundancy possible.** INT8 shrank each model 4× (12 MB → 3 MB) and kept the two-model ensemble at **284 ms, inside the 300 ms budget**. Running two models cost only 34% of throughput, not the 50% you'd expect from doubling the work.
2. **The fusion strategy is a safety decision, not a tuning detail.** Strict NMS kept 17 detections and WBF kept 113, a 6.6× difference from the same models on the same scene. NMS suits high-speed driving, where a false brake is dangerous. WBF suits low-speed and parking scenarios, where a missed obstacle is the bigger risk.
3. **The Pi 5 can handle it.** There was no swap usage and no thermal throttling over the full runs, with active cooling.

<p align="center"><img src="docs/images/latency-breakdown-pi5.png" width="640" alt="Latency breakdown"></p>

The two model inferences take 72.5% of each frame, so moving to a C++ pipeline with asynchronous inference is the largest remaining speed-up.

## About this repository

> **This is a re-implementation.** The original team code from the course is no longer accessible. I rebuilt the pipeline in 2026 from the study's own specification: the models, quantisation procedure, thresholds, per-frame algorithm and log format. The numbers above are the **original measurements on the Raspberry Pi 5**. Your numbers will differ on other hardware; run `benchmark.py` to measure your own.

One design note: the study's text describes strict NMS voting ambiguously. This version uses the precision-first reading that matches the reported behaviour: **a detection must be confirmed by both models**.

## Quick start (laptop or desktop)

```bash
git clone https://github.com/YOUR-USERNAME/redundant-obstacle-detection.git
cd redundant-obstacle-detection
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

python export_models.py                     # download YOLO11n + YOLOv8n, export FP32 and INT8 OpenVINO models
python run_ensemble.py --mode wbf --source 0 --display    # webcam, live window (q to quit)
python run_ensemble.py --mode nms --source my_video.mp4    # or any video file
python benchmark.py --source 0 --duration 60               # all 4 configurations, summary table
```

`export_models.py` prints the model sizes, so you can check the 4× reduction yourself:

```
model       PyTorch FP32  OpenVINO FP32  OpenVINO INT8
yolo11n              5.6           10.9            3.4
yolov8n              6.5           12.9            3.8
```

## Running on a Raspberry Pi 5

Tested setup in the original study: Pi 5 (8 GB), active cooler and 27 W power supply, Pi Camera V3 Wide, 64-bit Raspberry Pi OS.

```bash
sudo apt install -y python3-picamera2
python3 -m venv --system-site-packages venv && source venv/bin/activate   # makes picamera2 visible inside the venv
pip install -r requirements.txt
python export_models.py
python run_ensemble.py --mode wbf --source picam
```

The hardware monitor reads `vcgencmd measure_temp` and `vcgencmd get_throttled` once per second, plus swap usage from `/proc/meminfo`.

## Output

Each run writes to `results/`:

| File | Contents |
|---|---|
| `ensemble_<mode>_results_YYYYMMDD_HHMMSS.csv` | One row per frame: raw detection count per model, fused count, average confidence, end-to-end latency, per-model inference time, swap, CPU temperature |
| `obstacle_detected_<mode>_YYYYMMDD_HHMMSS.jpeg` | Last frame with the fused boxes drawn |
| `benchmark_summary_*.md / .csv` | From `benchmark.py`: the four configurations side by side |

## Tests

The fusion logic is unit-tested and runs on every push (see badge):

```bash
pip install -r requirements-test.txt
pytest -v tests
```

The 16 tests cover IoU, agreement-only voting, the class and confidence gates, one-to-one matching, WBF confidence averaging (including the paper's example 0.30 + 0.75 → 0.525), and halving of single-model boxes.

## Project structure

```
ensemble/
  fusion.py      strict NMS voting + Weighted Boxes Fusion (pure NumPy + ensemble-boxes)
  detector.py    YOLO wrapper (PyTorch or OpenVINO IR) with per-inference timing
  camera.py      Pi camera, webcam or video-file frame source
  monitor.py     swap, temperature and throttling checks
export_models.py download + FP32/INT8 OpenVINO export (NNCF post-training quantisation)
run_ensemble.py  per-frame pipeline (capture → model A → model B → fuse → render → log)
benchmark.py     runs the four study configurations and writes a summary
tests/           unit tests for the fusion logic
```

## Limitations and next steps

- **No ground-truth accuracy (mAP) yet.** The study measured system behaviour, not correctness. Labelled data is needed to say whether NMS's 17 detections reflect higher precision or lost true positives.
- **Static indoor scenes only.** Real driving adds motion blur, night, rain and fast-moving objects, so the next step is evaluation on KITTI, nuScenes or BDD100K.
- **Fixed thresholds.** A threshold sweep against labelled data would map the full precision/recall curve.
- **Python overhead.** A C++ OpenVINO pipeline with asynchronous inference is expected to reach 6–8 FPS.
- **Similar architectures.** Pairing YOLO with a different family, such as SSD or EfficientDet, would make the two channels more independent.

## My contribution

<!-- Replace with what you actually did in the original project, plus: -->
<!-- "Re-implemented the pipeline from the study specification in 2026, added the unit tests and CI." -->
_To be completed._

## Acknowledgements

Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [OpenVINO](https://github.com/openvinotoolkit/openvino) / [NNCF](https://github.com/openvinotoolkit/nncf) and [ensemble-boxes](https://github.com/ZFTurbo/Weighted-Boxes-Fusion). Weighted Boxes Fusion: Solovyev, Wang & Gabruseva, *Image and Vision Computing* 107 (2021).

**License note:** Ultralytics YOLO is AGPL-3.0, so a project that uses it is generally expected to be AGPL-3.0 compatible. Choose this repository's license with that in mind (AGPL-3.0 is the simple option).
