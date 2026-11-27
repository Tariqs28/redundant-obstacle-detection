"""Bounding-box fusion strategies for a two-model detector ensemble.

Both functions take the raw detections of model A and model B for one frame and
return a single fused set of detections. Boxes are in pixel coordinates
``[x1, y1, x2, y2]``.

Two strategies, matching the two operating points studied in the paper:

* ``strict_nms_vote`` - precision-first. A detection survives only if *both*
  models report the same class at roughly the same place (IoU above a
  threshold). The higher-confidence box of the agreeing pair is kept.
  Single-model detections are dropped, so one model's hallucination can never
  reach the output on its own.

* ``weighted_boxes_fusion`` - recall-first. Overlapping boxes are averaged,
  weighted by confidence, and the fused confidence is divided by the number of
  models. A box seen by only one model is kept but with its confidence halved,
  so nothing valid is thrown away while single-model noise is down-weighted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detections:
    """Detections for one frame: N boxes, N scores, N integer class ids."""

    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    classes: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float32).reshape(-1)
        self.classes = np.asarray(self.classes, dtype=np.int64).reshape(-1)
        if not (len(self.boxes) == len(self.scores) == len(self.classes)):
            raise ValueError("boxes, scores and classes must have the same length")

    def __len__(self) -> int:
        return len(self.scores)

    def filter(self, mask: np.ndarray) -> "Detections":
        return Detections(self.boxes[mask], self.scores[mask], self.classes[mask])


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes ``a`` (N x 4) and ``b`` (M x 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def strict_nms_vote(
    det_a: Detections,
    det_b: Detections,
    iou_thr: float = 0.45,
    conf_thr: float = 0.25,
) -> Detections:
    """Precision-first fusion: keep a detection only if both models agree.

    1. Discard every box below ``conf_thr``.
    2. Greedily pair boxes of the same class across the two models, highest
       IoU first; a pair counts as agreement when IoU > ``iou_thr``.
    3. Each agreeing pair becomes one detection: the higher-confidence box.
    4. Unpaired (single-model) boxes are dropped.
    """
    a = det_a.filter(det_a.scores >= conf_thr)
    b = det_b.filter(det_b.scores >= conf_thr)
    if len(a) == 0 or len(b) == 0:
        return Detections()

    ious = iou_matrix(a.boxes, b.boxes)
    ious[a.classes[:, None] != b.classes[None, :]] = 0.0  # only same-class pairs can agree

    used_a, used_b = set(), set()
    keep_boxes, keep_scores, keep_classes = [], [], []
    # Greedy matching on the IoU matrix, best overlap first.
    for flat in np.argsort(-ious, axis=None):
        i, j = np.unravel_index(flat, ious.shape)
        if ious[i, j] <= iou_thr:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        if a.scores[i] >= b.scores[j]:
            keep_boxes.append(a.boxes[i]); keep_scores.append(a.scores[i])
        else:
            keep_boxes.append(b.boxes[j]); keep_scores.append(b.scores[j])
        keep_classes.append(a.classes[i])

    if not keep_scores:
        return Detections()
    return Detections(np.stack(keep_boxes), np.array(keep_scores), np.array(keep_classes))


def weighted_boxes_fusion(
    det_a: Detections,
    det_b: Detections,
    image_size: tuple[int, int],
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
) -> Detections:
    """Recall-first fusion with Weighted Boxes Fusion (Solovyev et al., 2021).

    Uses the reference ``ensemble-boxes`` implementation. With two models and
    the default ``conf_type='avg'``, a box confirmed by both models keeps the
    average confidence while a box from only one model has its confidence
    halved (paper, Eq. 1).

    ``image_size`` is ``(width, height)``, needed because WBF works on
    coordinates normalised to [0, 1].
    """
    from ensemble_boxes import weighted_boxes_fusion as _wbf

    if len(det_a) == 0 and len(det_b) == 0:
        return Detections()

    w, h = image_size
    scale = np.array([w, h, w, h], dtype=np.float32)
    boxes_list, scores_list, labels_list = [], [], []
    for det in (det_a, det_b):
        boxes_list.append(np.clip(det.boxes / scale, 0.0, 1.0).tolist())
        scores_list.append(det.scores.tolist())
        labels_list.append(det.classes.tolist())

    boxes, scores, labels = _wbf(
        boxes_list, scores_list, labels_list,
        iou_thr=iou_thr, skip_box_thr=skip_box_thr,
    )
    if len(scores) == 0:
        return Detections()
    return Detections(np.asarray(boxes) * scale, scores, np.asarray(labels).astype(np.int64))
