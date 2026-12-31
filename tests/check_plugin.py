"""Check the plugin of FreeMoCap from its zip, as a user gets it. pytest does not collect this file, because it needs the
environment of the plugin, and models that `train_models.py` and `make_models.py` make.

    uv run python -m freemocap_plugin_kit.pack plugin temp/plugin
    <unpack the zip in temp/plugin/install, then: uv sync --frozen --no-dev --project temp/plugin/install>
    uv run python tests/check_plugin.py temp/plugin/install <runs> [case ...]

`<runs>` holds training folders of LibreYOLO26: `pose` (1 class, 5 keypoints), `detect` (2 classes: figure, block), and
`coco` with weights/best.pt of a pose model that has 17 keypoints. `<runs>/picture.png` shows a figure and a block.
"""

import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import yaml
from freemocap_plugin_kit.test_host import ScriptedAnswers, try_plugin

KEYPOINTS = ["head", "left hand", "right hand", "left foot", "right foot"]
PIPELINE = {
    "schema_version": "2.0.0-alpha.3",
    "pipeline_id": "yolox-rtmw-wholebody",
    "name": "YOLOX+RTMW",
    "source": {"name": "skellytracker", "version": "2.0.0"},
    "nodes": [
        {
            "id": "person",
            "type": "onnx_model",
            "inputs": {"image": "frame.image"},
            "params": {"key": "yolox-person@openmmlab-exporter", "size": "m", "sidecar_sha256": "0" * 64},
        },
        {
            "id": "wholebody",
            "type": "onnx_model",
            "inputs": {"image": "frame.image", "boxes": "person.boxes"},
            "params": {"key": "rtmw-wholebody133@openmmlab-exporter", "size": "l-256"},
        },
    ],
    "outputs": {"wholebody": "wholebody.keypoints", "boxes": "person.boxes"},
}
INSTALLED = {
    "models": [
        {"key": "yolox-person@openmmlab-exporter", "name": "YOLOX", "roles": ["object_detector"], "sizes": ["m"]},
        {"key": "rtmw-wholebody133@openmmlab-exporter", "name": "RTMW", "roles": ["keypoint_detector"], "sizes": ["l-256"]},
    ],
    "pipelines": [{"key": "yolox-rtmw-wholebody@skellytracker", "name": "YOLOX+RTMW", "description": "", "pipeline": PIPELINE}],
}
APACHE = {"license": "Apache-2.0"}
WORK = "wörk 鼠"  # OpenCV does not open each path of Windows, and the account of a user can have such a name.


def launch(folder: Path, answers: list[dict], work: Path, **more):
    script = ScriptedAnswers({"answers": answers, **more})
    python = folder / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    with (work / "log.txt").open("w+b") as log:
        outcome = try_plugin(folder, script, python=str(python), work_folder=work / WORK, data_folder=work / "data", log=log)
        log.seek(0)
        text = log.read().decode("utf-8", "replace")
    for kind, what in script.shown:
        if kind != "progress":
            print(f"  {kind:8} {what}")
    print(f"  {outcome.kind}: {outcome.keys or outcome.message}")
    if outcome.kind == "failed" and "Traceback" in text:
        print(text)
    if outcome.kind == "imported":
        assert not (advice := [what for kind, what in script.shown if kind == "advice"]), advice
        assert not script.left, script.left
    return outcome, script


def results(work: Path) -> tuple[dict, dict | None]:
    (sidecar,) = (work / WORK / "libreyolo").glob("*/*.yaml")
    pipelines = list((work / WORK / "pipelines").glob("*.yaml"))
    return yaml.safe_load(sidecar.read_text("utf-8")), yaml.safe_load(pipelines[0].read_text("utf-8")) if pipelines else None


def case_folder(install: Path, runs: Path, work: Path) -> None:
    """A folder with no model, then a pose model. The user gives too few names, then the right number."""
    answers = [{"choice": "folder"}, {"folder": str(runs)}, {"folder": str(runs / "pose")}, {"points": ["one"]}, {"points": KEYPOINTS},
               {"name": "My figure", **APACHE, "picture": str(runs / "picture.png")}]  # fmt: skip
    outcome, script = launch(install, answers, work)
    assert outcome.kind == "imported", outcome
    errors = str([what["errors"] for kind, what in script.shown if kind == "screen"])
    assert "weights/best.pt" in errors and "5 keypoints" in errors
    sidecar, pipeline = results(work)
    assert sidecar["keypoint"]["point_names"] == [name.replace(" ", "_") for name in KEYPOINTS]
    assert sidecar["license"]["model"]["id"] == "Apache-2.0" and sidecar["object"]["classes"] == ["figure"]
    assert set(sidecar["sizes"]["320x320"]["onnx"]["precision_artifacts"]) == {"fp32", "fp16"}
    assert pipeline["nodes"][0]["params"] == {"key": "my-figure@libreyolo==1.0.0", "size": "320x320"}


def case_file(install: Path, runs: Path, work: Path) -> None:
    """A box model, a taken name, a copy of an installed pipeline, and paths that are not ASCII."""
    picture, model = work / "Bild é 鼠.png", work / "Modell é 鼠.pt"
    shutil.copy(runs / "picture.png", picture)
    shutil.copy(runs / "detect/weights/best.pt", model)
    answers = [{"choice": "file"}, {"file": str(model)}, {"choice": INSTALLED["pipelines"][0]["key"]}, {"choice": 1},
               {"name": "Taken", **APACHE}, {"name": "Finder", **APACHE, "picture": str(picture)}]  # fmt: skip
    outcome, _ = launch(install, answers, work, taken_names=["taken"], **INSTALLED)
    assert outcome.kind == "imported", outcome
    sidecar, pipeline = results(work)
    assert sidecar["object"]["classes"] == ["figure", "block"] and "keypoint" not in sidecar
    person, wholebody = pipeline["nodes"]
    assert person["params"] == {"key": "finder@libreyolo==1.0.0", "size": "320x320", "object_decode": {"keep_classes": ["block"]}}
    assert wholebody == PIPELINE["nodes"][1] and pipeline["name"] == "Finder"


def case_alone(install: Path, runs: Path, work: Path) -> None:
    """A box model with no pipeline that can use it, an unknown license, and a file that is not a picture."""
    answers = [{"choice": "folder"}, {"folder": str(runs / "detect")},
               {"name": "Alone", "license": "unknown", "picture": str(runs / "detect/weights/best.pt")}, {"name": "Alone", "license": "unknown"}]  # fmt: skip
    outcome, script = launch(install, answers, work)
    assert outcome.kind == "imported", outcome
    assert results(work)[1] is None and "not a picture" in str(script.shown)
    assert results(work)[0]["license"]["model"]["unknown_reason"]


def case_coco(install: Path, runs: Path, work: Path) -> None:
    """A model with 17 keypoints gets the names, the schema and the lines of COCO17 only when the user says so."""
    outcome, _ = launch(install, [{"choice": "folder"}, {"folder": str(runs / "coco")}, {"choice": "coco"}, {"name": "Body", **APACHE}], work)
    assert outcome.kind == "imported", outcome
    keypoint = results(work)[0]["keypoint"]
    assert keypoint["landmark_schema"] == "COCO17" and len(keypoint["skeletons"][0]["edges"]) == 19
    assert not (work / WORK / "landmark_schemas").exists()


def case_animal(install: Path, runs: Path, work: Path) -> None:
    """A model with 17 other points does not become a human."""
    answers = [{"choice": "folder"}, {"folder": str(runs / "coco")}, {"choice": "other"}, {}, {"name": "Horse", **APACHE}]
    outcome, _ = launch(install, answers, work)
    assert outcome.kind == "imported", outcome
    keypoint = results(work)[0]["keypoint"]
    assert keypoint["landmark_schema"] != "COCO17" and keypoint["point_names"][0] == "point_1" and keypoint["skeletons"] == []


def case_other_models(install: Path, runs: Path, work: Path) -> None:
    """Another task, a file that is no model, and a file that would run code. Each shows the screen again, and then a good model works."""
    bad = {"segment.pt": "task segment", "yolo9.pt": "family yolo9", "text.pt": "cannot be read", "code.pt": "cannot be read"}
    answers = [{"choice": "file"}, *({"file": str(runs / "bad" / name)} for name in bad), {"file": str(runs / "detect/weights/best.pt")},
               {"name": "Good", "license": "MIT"}]  # fmt: skip
    outcome, script = launch(install, answers, work)
    assert outcome.kind == "imported", outcome
    errors = [what["errors"]["file"] for kind, what in script.shown if kind == "screen" and "file" in what["errors"]]
    assert len(errors) == len(bad) and all(words in error for words, error in zip(bad.values(), errors, strict=True)), errors
    assert not (runs / "bad/code-ran").exists()


def main() -> None:
    install, runs, names = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:]
    cases = {name.removeprefix("case_"): case for name, case in globals().items() if name.startswith("case_")}
    bad = []
    for name in names or cases:
        print(f"{name}: {cases[name].__doc__}")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
            try:
                cases[name](install, runs, Path(work))
            except Exception:
                traceback.print_exc(file=sys.stdout)
                bad.append(name)
    print(f"failed: {bad}" if bad else "all cases passed")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
