"""Unit tests for the two fusion strategies. No models or camera needed."""

import numpy as np
import pytest

from ensemble import Detections, iou_matrix, strict_nms_vote, weighted_boxes_fusion

IMG = (640, 480)
PERSON, CAR = 0, 2


def det(boxes, scores, classes):
    return Detections(np.array(boxes, dtype=float), np.array(scores), np.array(classes))


# ---------------------------------------------------------------- IoU
def test_iou_identical_boxes_is_one():
    b = np.array([[10, 10, 110, 110]], dtype=float)
    assert iou_matrix(b, b)[0, 0] == pytest.approx(1.0)


def test_iou_disjoint_boxes_is_zero():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[20, 20, 30, 30]], dtype=float)
    assert iou_matrix(a, b)[0, 0] == 0.0


def test_iou_half_overlap():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[5, 0, 15, 10]], dtype=float)  # intersection 50, union 150
    assert iou_matrix(a, b)[0, 0] == pytest.approx(1 / 3)


# ---------------------------------------------------------------- strict NMS voting
def test_nms_keeps_agreeing_pair_once_with_higher_confidence():
    a = det([[100, 100, 200, 200]], [0.60], [PERSON])
    b = det([[102, 98, 203, 201]], [0.80], [PERSON])
    out = strict_nms_vote(a, b)
    assert len(out) == 1
    assert out.scores[0] == pytest.approx(0.80)
    np.testing.assert_allclose(out.boxes[0], [102, 98, 203, 201])


def test_nms_drops_single_model_detection():
    """A box seen by only one model never reaches the output (precision-first)."""
    a = det([[100, 100, 200, 200], [400, 300, 450, 350]], [0.9, 0.9], [PERSON, CAR])
    b = det([[100, 100, 200, 200]], [0.9], [PERSON])
    out = strict_nms_vote(a, b)
    assert len(out) == 1 and out.classes[0] == PERSON


def test_nms_requires_same_class():
    a = det([[100, 100, 200, 200]], [0.9], [PERSON])
    b = det([[100, 100, 200, 200]], [0.9], [CAR])
    assert len(strict_nms_vote(a, b)) == 0


def test_nms_rejects_pair_below_iou_threshold():
    """Same object, but boxes too misaligned to count as agreement (paper, VI-B)."""
    a = det([[0, 0, 100, 100]], [0.9], [PERSON])
    b = det([[50, 0, 150, 100]], [0.9], [PERSON])  # IoU = 1/3 < 0.45
    assert len(strict_nms_vote(a, b, iou_thr=0.45)) == 0


def test_nms_applies_confidence_threshold_before_matching():
    a = det([[100, 100, 200, 200]], [0.20], [PERSON])  # below 0.25
    b = det([[100, 100, 200, 200]], [0.90], [PERSON])
    assert len(strict_nms_vote(a, b, conf_thr=0.25)) == 0


def test_nms_one_to_one_matching():
    """Two boxes from A overlapping one box from B produce only one detection."""
    a = det([[100, 100, 200, 200], [105, 105, 205, 205]], [0.9, 0.8], [PERSON, PERSON])
    b = det([[100, 100, 200, 200]], [0.7], [PERSON])
    assert len(strict_nms_vote(a, b)) == 1


def test_nms_empty_inputs():
    assert len(strict_nms_vote(Detections(), Detections())) == 0
    assert len(strict_nms_vote(det([[0, 0, 10, 10]], [0.9], [0]), Detections())) == 0


# ---------------------------------------------------------------- WBF
def test_wbf_averages_confidence_of_agreeing_pair():
    """Paper example: 0.30 + 0.75 -> (0.30 + 0.75) / 2 = 0.525."""
    a = det([[100, 100, 200, 200]], [0.30], [PERSON])
    b = det([[100, 100, 200, 200]], [0.75], [PERSON])
    out = weighted_boxes_fusion(a, b, IMG)
    assert len(out) == 1
    assert out.scores[0] == pytest.approx(0.525, abs=1e-6)


def test_wbf_keeps_single_model_box_with_halved_confidence():
    """Recall-first: nothing is discarded, single-model boxes are down-weighted."""
    a = det([[100, 100, 200, 200]], [0.80], [PERSON])
    out = weighted_boxes_fusion(a, Detections(), IMG)
    assert len(out) == 1
    assert out.scores[0] == pytest.approx(0.40, abs=1e-6)


def test_wbf_recovers_detection_that_strict_nms_drops():
    """An object only model A sees: NMS discards it, WBF keeps it down-weighted."""
    a = det([[100, 100, 200, 200], [400, 300, 450, 350]], [0.9, 0.7], [PERSON, CAR])
    b = det([[100, 100, 200, 200]], [0.9], [PERSON])
    assert len(strict_nms_vote(a, b)) == 1
    out = weighted_boxes_fusion(a, b, IMG)
    assert len(out) == 2
    assert out.scores[out.classes == CAR][0] == pytest.approx(0.35, abs=1e-6)


def test_wbf_fused_box_is_confidence_weighted_average():
    a = det([[100, 100, 200, 200]], [0.75], [PERSON])
    b = det([[110, 100, 210, 200]], [0.25], [PERSON])
    out = weighted_boxes_fusion(a, b, IMG)
    # x1 = (0.75*100 + 0.25*110) / 1.0 = 102.5
    assert out.boxes[0, 0] == pytest.approx(102.5, abs=0.5)


def test_wbf_returns_pixel_coordinates():
    a = det([[320, 240, 640, 480]], [0.9], [CAR])
    b = det([[320, 240, 640, 480]], [0.9], [CAR])
    out = weighted_boxes_fusion(a, b, IMG)
    np.testing.assert_allclose(out.boxes[0], [320, 240, 640, 480], atol=1e-3)


def test_wbf_empty_inputs():
    assert len(weighted_boxes_fusion(Detections(), Detections(), IMG)) == 0
