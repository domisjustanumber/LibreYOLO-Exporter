"""The LibreYOLO26 pose family: plain values for the export and the sidecar writer."""

from libreyolo_exporter.families.libreyolo26_detect import TRAINING_DATA as TRAINING_DATA
from libreyolo_exporter.families.libreyolo26_detect import WEIGHTS_LICENSE as WEIGHTS_LICENSE

MODEL_ID = "libreyolo26-coco17"
TASK = "pose"
# size: (checkpoint, its SHA-256). None: nobody has checked the file yet, and the export then refuses it.
CHECKPOINTS: dict[str, tuple[str, str | None]] = {size: (f"LibreYOLO26{size}-pose.pt", None) for size in ("n", "s", "m", "l", "xl")}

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
