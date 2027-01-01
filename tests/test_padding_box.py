"""A box that lies in the padding of the letterbox is no detection (ADR-63WC)."""

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from skellytracker.core.detectors.generic.object_detector import GenericObjectDetector
from skellytracker.core.model_spec.loader import load_sidecar

from libreyolo_exporter.families import FAMILIES, load_family, sidecar_path

ROOT = Path(__file__).parents[1] / "exports"
IN_THE_PADDING, PERSON = (200, 20, 260, 158, 0.9), (300, 200, 360, 300, 0.8)  # a 1280 x 640 picture has the rows 160 to 480


@pytest.mark.parametrize("name", FAMILIES)
def test_a_box_in_the_padding_goes(name: str, tmp_path: Path):
    source = sidecar_path(load_family(name), ROOT)
    path = tmp_path / source.relative_to(ROOT)
    path.parent.mkdir(parents=True)
    shutil.copyfile(source, path)
    sidecar = load_sidecar(path, tmp_path)
    output = np.zeros((1, *sidecar.sizes["n"].onnx.output_shapes[0][1:]), np.float32)
    output[0, :2, :5] = [IN_THE_PADDING, PERSON]
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(shape=[1, 3, 640, 640])], run=lambda *_: [output])
    (found,) = GenericObjectDetector(sidecar, "n", "fp32", session).detect([np.zeros((640, 1280, 3), np.uint8)])
    assert found.boxes.tolist() == [[600.0, 80.0, 720.0, 280.0]]
