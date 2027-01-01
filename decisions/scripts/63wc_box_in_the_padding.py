"""A constructed input for ADR-63WC: a false box in the padding with a higher score than a real box that it overlaps.

Run it in both environments. Each one prints the boxes of its own side:

    uv run --project export-env --no-sync python decisions/scripts/63wc_box_in_the_padding.py
    uv run python decisions/scripts/63wc_box_in_the_padding.py
"""

import importlib.util
from types import SimpleNamespace

import numpy as np

WIDTH, HEIGHT = 1280, 640  # at 640 px, the picture has the rows 160 to 480 of the input
FALSE, REAL = (200, 20, 260, 158, 0.9), (200, 60, 260, 170, 0.8)  # IoU 0.65


def upstream(rows):
    import torch
    from libreyolo.postprocess.libreyolo26 import postprocess

    data = torch.tensor([rows], dtype=torch.float32)
    return postprocess([data[..., :4], data[..., 4:]], original_size=(WIDTH, HEIGHT))["boxes"].tolist()


def host(rows):
    from pathlib import Path

    from skellytracker.core.detectors.generic.object_detector import GenericObjectDetector
    from skellytracker.core.model_spec.loader import load_sidecar

    root = Path(__file__).parents[2] / "exports"
    sidecar = load_sidecar(root / "detectors/object_detectors/libreyolo26/libreyolo26.yaml", root)
    output = np.zeros((1, 8400, 6), np.float32)
    output[0, : len(rows), :5] = rows
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(shape=[1, 3, 640, 640])], run=lambda *_: [output])
    (found,) = GenericObjectDetector(sidecar, "n", "fp32", session).detect([np.zeros((HEIGHT, WIDTH, 3), np.uint8)])
    return found.boxes.tolist()


side = upstream if importlib.util.find_spec("libreyolo") else host
for name, rows in (("both boxes", [FALSE, REAL]), ("only the real box", [REAL]), ("only the false box", [FALSE])):
    print(side.__name__, name, side(rows))
