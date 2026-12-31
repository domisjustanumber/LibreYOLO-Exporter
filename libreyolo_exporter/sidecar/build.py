"""Build a sidecar from the ONNX files of the convert step. It needs no skellytracker, so it runs in each environment.

The values here are of the library LibreYOLO: they are the same for each model of a task.
"""

import hashlib
from pathlib import Path

import yaml

from libreyolo_exporter.export.graph import ends
from libreyolo_exporter.families import (
    BATCH,
    FIELDS,
    INPUT,
    IOU_THRESHOLD,
    MAX_DETECTIONS,
    MIN_SCORE,
    NMS_SCORE_THRESHOLD,
    OUTPUT,
    POINT_FIELDS,
)

SCHEMA_VERSION = "2.0.0-alpha.2"


def build_sidecar(
    sizes: dict[str, dict[str, Path]],
    *,
    source: dict,
    model_id: str,
    display_name: str,
    license: dict,
    classes: list[str | None],
    points: list[str] | None = None,
    landmark_schema: str | None = None,
    skeletons: list[dict] | None = None,
) -> dict:
    """The sidecar of one model. `sizes` holds the batch 3 file of each precision of each size.

    A pose model has `points`, and `landmark_schema` names a schema that holds these names.
    """
    columns = len(FIELDS) + len(points or ()) * len(POINT_FIELDS)
    packed, keypoint, roles = {}, {}, ["object_detector"]
    if points:
        roles = [*roles, "keypoint_detector"]
        packed = {"packed_keypoints": {"offset": len(FIELDS), "components": list(POINT_FIELDS)}}
        keypoint = {
            "keypoint": {
                "estimator_type": "bottom_up",
                "geometry": "2d",
                "landmark_schema": landmark_schema,
                "point_names": points,
                "skeletons": skeletons or [],
                # LibreYOLO clamps each keypoint to the picture (postprocess/libreyolo26.py).
                "decode": {"method": "coordinate", "clamp_keypoints": True},
            }
        }
    return {
        "source": source,
        "model_id": model_id,
        "display_name": display_name,
        "role": roles,
        "license": license,
        "input": {
            "name": INPUT,
            "dtype": {"fp32": "float32", "fp16": "float32"},
            "color_format": "rgb",
            "normalization": "unit_float",
            "resize": {
                "method": "letterbox",
                "pad_position": "center",
                "rounding": "half_even",
                "pad_value": 114,
                "interpolation": "linear",
            },
        },
        "batching": {"batch": BATCH, "batch_conversion": {"profile_id": "static-batch-v1"}},
        "outputs": [
            {
                "name": OUTPUT,
                "dtype": {"fp32": "float32", "fp16": "float32"},
                "semantic": "packed_detections",
                "fields": list(FIELDS),
                **packed,
            }
        ],
        "object": {
            "classes": classes,
            "decode": {
                "selection": "nms",
                "box_format": "xyxy",
                "box_space": "pixel",
                "score_field": "score",
                "class_field": "class_index",
                "min_score": MIN_SCORE,
                "clamp_boxes": True,
                "nms": {
                    "iou_threshold": IOU_THRESHOLD,
                    "score_threshold": NMS_SCORE_THRESHOLD,
                    "class_agnostic": False,
                    "post_nms_top_k": MAX_DETECTIONS,
                },
            },
        },
        **keypoint,
        "sizes": {size: _size(size, files, columns) for size, files in sizes.items()},
    }


def _size(size: str, files: dict[str, Path], columns: int) -> dict:
    shapes = [ends(path) for path in files.values()]
    (batch, channels, height, width), output = shapes[0]
    right = (batch, channels, output[0], output[2:]) == (BATCH, 3, BATCH, [columns])
    if any(shape != shapes[0] for shape in shapes) or not right or not (height and width and output[1]):
        raise ValueError(f"size {size}: the files are not batch {BATCH} files with {columns} columns: {shapes}")
    return {
        "input": {"shape": [-1, channels, height, width], "resize": {"target_size": [height, width]}},
        "onnx": {
            "precision_artifacts": {
                precision: {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for precision, path in files.items()
            },
            "output_shapes": [output],
        },
    }


class _NoAliases(yaml.SafeDumper):
    def ignore_aliases(self, data) -> bool:
        return True


def sidecar_bytes(sidecar: dict) -> bytes:
    body = yaml.dump(sidecar, Dumper=_NoAliases, sort_keys=False, allow_unicode=True, width=1000)
    # The spec wants quotes on the version. PyYAML writes none.
    return f'schema_version: "{SCHEMA_VERSION}"\n{body}'.encode()
