"""The LibreYOLO26 pose family: plain values for the export and the sidecar writer."""

from libreyolo_exporter.families.libreyolo26_detect import TRAINING_DATA as TRAINING_DATA
from libreyolo_exporter.families.libreyolo26_detect import WEIGHTS_LICENSE as WEIGHTS_LICENSE

MODEL_ID = "libreyolo26-coco17"
TASK = "pose"
# size: (checkpoint, its SHA-256). The pages on Hugging Face give the same values (2026-12-31).
CHECKPOINTS: dict[str, tuple[str, str | None]] = {
    "n": ("LibreYOLO26n-pose.pt", "dcce90baa3e52ad3f253fae0ea3eaf40251a78cb30ef9fd803fd1e29592fbba9"),
    "s": ("LibreYOLO26s-pose.pt", "5c91480edc0d518a2482263e9efdfe658e0c5f67950e9e88706f525ff074893d"),
    "m": ("LibreYOLO26m-pose.pt", "c3e1209327ad5ac4f9ff65f2e89f68d2a14ece85774dba0443f1e176d94f2e95"),
    "l": ("LibreYOLO26l-pose.pt", "47d8b6d8028870860a65e0d4b0807883fc0a4bf9ff55da54826cff1e716d3cfa"),
    "xl": ("LibreYOLO26xl-pose.pt", "3f24391fd8ea17a66fe6e4f92e0bf23c3120712445a69d7e8ec03e21a471b433"),
}

DISPLAY_NAME = "LibreYOLO26 Pose"
SIDECAR_FOLDER = "detectors/keypoint_detectors/libreyolo26/coco17"
# A schema of skellytracker. `POINTS` has its points in its order, which is also the order of LibreYOLO (data/pose_metadata.py).
LANDMARK_SCHEMA = "COCO17"
SIDED = ("eye", "ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle")
POINTS = ["nose", *(f"{side}_{part}" for part in SIDED for side in ("left", "right"))]
# `COCO17_SKELETON` of LibreYOLO (data/pose_metadata.py), which counts from 1.
_EDGES = [
    (16, 14), (14, 12), (17, 15), (15, 13), (12, 13), (6, 12), (7, 13), (6, 7), (6, 8), (7, 9),
    (8, 10), (9, 11), (2, 3), (1, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7),
]  # fmt: skip
SKELETONS = [{"name": "coco_17", "edges": [[POINTS[a - 1], POINTS[b - 1]] for a, b in _EDGES]}]
