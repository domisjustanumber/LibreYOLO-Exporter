"""What the families share: the upstream release, the export settings and the file names. Standard library only."""

import argparse
import importlib
from pathlib import Path
from types import ModuleType

UPSTREAM = {"library": "libreyolo", "version": "1.10.0", "commit": "a25f88c84310e003c2478aee2ce642e952b5ed2c"}
LIBRARY_FAMILY = "libreyolo26"  # `model_family` in a checkpoint

FAMILIES = ("libreyolo26_detect", "libreyolo26_pose")
SIZES = ("n", "s", "m", "l", "xl")
PRECISIONS = ("fp32", "fp16")
BATCH = 3  # The published batch.
BATCHES = (1, 2, BATCH, 6)  # The other batches only verify the batch conversion.
STRIDE = 32  # An image size must be a multiple of it.
OPSET = 20  # the newest that this exporter of torch writes. Each node stays on the GPU with it.

# The defaults of `predict` (libreyolo/models/base/model.py:1668-1669, 1.10.0), and its limit of results.
MIN_SCORE = 0.25
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 300
# Below `MIN_SCORE`, so a caller can use a lower limit. Hard NMS gives the same rows above each limit.
NMS_SCORE_THRESHOLD = 0.01

INPUT = "images"
OUTPUT = "detections"
FIELDS = ("x1", "y1", "x2", "y2", "score", "class_index")
POINT_FIELDS = ("x", "y", "score")


def load_family(name: str) -> ModuleType:
    """The module of a family. It is the `type` of the option `--family`."""
    if name not in FAMILIES:
        raise argparse.ArgumentTypeError(f"{name!r} is not one of {', '.join(FAMILIES)}")
    return importlib.import_module(f"{__name__}.{name}")


def file_name(stem: str, precision: str, batch: int = BATCH) -> str:
    return f"{stem}_b{batch}_{precision}.onnx"


def onnx_name(family: ModuleType, size: str, precision: str, batch: int = BATCH) -> str:
    return file_name(f"{family.MODEL_ID}-{size}", precision, batch)


def sidecar_path(family: ModuleType, root: Path) -> Path:
    return root / family.SIDECAR_FOLDER / f"{family.MODEL_ID}.yaml"
