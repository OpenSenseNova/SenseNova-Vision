# Copyright 2026 SenseTime Group Inc. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from .edit_dataset_jsonl import EditJSONLIterableDataset
from .recon3d.recon3d_dataset_jsonl import Recon3DJsonLIterableDataset
from .seg_dataset_jsonl import SegJSONLIterableDataset
from .t2i_dataset_jsonl import T2IJSONLIterableDataset
from .vlm_dataset import SftJSONLIterableDataset


DATASET_REGISTRY = {
    "seg_instance_sft": SegJSONLIterableDataset,
    "seg_gcg_sft": SegJSONLIterableDataset,
    "seg_sft": SegJSONLIterableDataset,
    "vlm_sft": SftJSONLIterableDataset,
    "t2i_general": T2IJSONLIterableDataset,
    "general_edit": EditJSONLIterableDataset,
    "cv_depth": EditJSONLIterableDataset,
    "cv_normal": EditJSONLIterableDataset,
    "cv_detection_bbox": SftJSONLIterableDataset,
    "cv_detection_point": SftJSONLIterableDataset,
    "cv_detection_point_dense": SftJSONLIterableDataset,
    "cv_detection_bbox_dense": SftJSONLIterableDataset,
    "cv_detection_bbox_referring": SftJSONLIterableDataset,
    "cv_detection_point_referring": SftJSONLIterableDataset,
    "cv_detection_ocr_text_box": SftJSONLIterableDataset,
    "cv_detection_ocr_text_poly": SftJSONLIterableDataset,
    "cv_detection_ocr_word_box": SftJSONLIterableDataset,
    "cv_detection_ocr_word_poly": SftJSONLIterableDataset,
    "cv_detection_visual": SftJSONLIterableDataset,
    "cv_detection_keypoint": SftJSONLIterableDataset,
    "cv_detection_layout": SftJSONLIterableDataset,
    "cv_detection_gui": SftJSONLIterableDataset,
    "recon3d_jsonl_sft": Recon3DJsonLIterableDataset,
    "camera_pose_sft": SftJSONLIterableDataset,
}
