"""Redundant dual-YOLO obstacle detection with configurable box fusion."""

from .fusion import Detections, iou_matrix, strict_nms_vote, weighted_boxes_fusion

__all__ = ["Detections", "iou_matrix", "strict_nms_vote", "weighted_boxes_fusion"]
