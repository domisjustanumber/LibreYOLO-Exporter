"""The parts of the plugin that need no LibreYOLO. `tests/check_plugin.py` runs the complete plugin."""

import ast
import shutil
import zipfile
from pathlib import Path

import onnx
import pytest
import skellytracker
import yaml
from freemocap_plugin_kit.pack import pack
from libreyolo_plugin.describe import COCO17, describe
from onnx import TensorProto, helper

from libreyolo_exporter.families import FAMILIES, SIZES, load_family
from libreyolo_exporter.sidecar.build import build_sidecar

ROOT = Path(__file__).parents[1]


def model_file(work: Path, columns: int, batch: int = 3) -> dict[str, Path]:
    """An ONNX file with the input and the output of a converted model."""
    path = work / "libreyolo/my-model/my-model-64x64_b3_fp32.onnx"
    path.parent.mkdir(parents=True)
    ends = [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name, shape in (("images", [batch, 3, 64, 64]), ("detections", [batch, 300, columns]))]  # fmt: skip
    onnx.save(helper.make_model(helper.make_graph([helper.make_node("Identity", ["images"], ["detections"])], "g", ends[:1], ends[1:])), path)
    return {"fp32": path}


def test_only_the_layout_that_freemocap_knows_gets_lines(tmp_path):
    schemas = Path(skellytracker.__file__).parent / "core/model_zoo/landmark_schemas"
    known = yaml.safe_load((schemas / "COCO17.yaml").read_text(encoding="utf-8"))
    assert [point for group in known["groups"] for point in group["points"]] == COCO17

    def keypoint(name, points):
        work = tmp_path / name
        written = describe(work, "My model", model_file(work, 6 + 3 * len(points)), "64x64", ["body"], points, None, "MIT")
        return yaml.safe_load(written["models"][0].read_bytes())["keypoint"], written["landmark_schemas"]

    body, own = keypoint("body", COCO17)
    assert (body["landmark_schema"], len(body["skeletons"][0]["edges"]), own) == ("COCO17", 19, [])
    swapped = [COCO17[0], COCO17[2], COCO17[1], *COCO17[3:]]
    for name, points in (("order", swapped), ("mouse", ["snout", "tail"])):
        other, own = keypoint(name, points)
        assert (other["landmark_schema"], other["skeletons"], len(own)) == ("libreyolo_my_model", [], 1)


@pytest.mark.parametrize("columns, batch", [(9, 3), (6, 1)])
def test_a_file_with_another_shape_gives_no_sidecar(tmp_path, columns, batch):
    with pytest.raises(ValueError, match="size s"):
        build_sidecar({"s": model_file(tmp_path, columns, batch)}, source={}, model_id="m", display_name="M", license={}, classes=["a"])


def test_the_families_have_each_size_and_only_known_edges():
    for family in map(load_family, FAMILIES):
        assert tuple(family.CHECKPOINTS) == SIZES
        assert {point for skeleton in family.SKELETONS for edge in skeleton["edges"] for point in edge} <= set(family.POINTS)


def test_the_zip_has_each_module_that_it_imports(tmp_path):
    # A copy, so the test needs no lock and no commit. The real `pack` command demands both.
    for folder in ("plugin", "libreyolo_exporter"):
        shutil.copytree(ROOT / folder, tmp_path / folder, ignore=shutil.ignore_patterns(".venv", "__pycache__"))
    (tmp_path / "plugin/uv.lock").touch()
    with zipfile.ZipFile(pack(tmp_path / "plugin", tmp_path / "zip")) as archive:
        names = set(archive.namelist())
        code = {name: archive.read(name).decode() for name in names if name.endswith(".py")}
    for name, text in code.items():
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("libreyolo_"):
                # `from package import module` needs the package and the module.
                for module in (node.module, *(f"{node.module}.{alias.name}" for alias in node.names)):
                    path = module.replace(".", "/")
                    files = {f"{path}.py", f"{path}/__init__.py"}
                    if module == node.module or any((tmp_path / root / file).is_file() for root in (".", "plugin") for file in files):
                        assert files & names, f"{name} imports {module}, which is not in the zip"
