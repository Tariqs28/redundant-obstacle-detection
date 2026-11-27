"""Frame sources: Raspberry Pi camera, USB/laptop webcam, or a video file."""

from __future__ import annotations

from typing import Iterator

import numpy as np


def open_source(source: str, width: int = 640, height: int = 480) -> Iterator[np.ndarray]:
    """Yield BGR frames from ``source``.

    * ``"picam"``        - Raspberry Pi camera via picamera2 (Pi only)
    * ``"0"``, ``"1"``...  - webcam index for OpenCV
    * anything else      - path to a video file or an image
    """
    if source == "picam":
        yield from _picamera(width, height)
    else:
        yield from _opencv(source, width, height)


def _picamera(width: int, height: int) -> Iterator[np.ndarray]:
    try:
        from picamera2 import Picamera2
    except ImportError as e:  # pragma: no cover - only on a Pi
        raise SystemExit(
            "picamera2 is not installed. On Raspberry Pi OS run: sudo apt install python3-picamera2"
        ) from e

    cam = Picamera2()
    # RGB888 in picamera2 is laid out as BGR in memory, which is what OpenCV expects.
    cam.configure(cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"}))
    cam.start()
    try:
        while True:
            yield cam.capture_array()
    finally:
        cam.stop()


def _opencv(source: str, width: int, height: int) -> Iterator[np.ndarray]:
    import cv2

    if source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        frame = cv2.imread(source)
        if frame is None:
            raise SystemExit(f"Could not read image: {source}")
        while True:  # treat a still image as an endless stream of the same frame
            yield frame
        return

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source}")
    if source.isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            yield frame
    finally:
        cap.release()
