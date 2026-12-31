"""The conversation with the user. FreeMoCap starts this module."""

import contextlib
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Literal

from freemocap_plugin_kit import Host, PluginError, connect, converter
from pydantic import BaseModel, DirectoryPath, Field, FilePath, field_validator

from libreyolo_exporter.export.checkpoint import build_network, find_checkpoint, read_checkpoint
from libreyolo_exporter.export.compare import NoResultError, Original, compare, draw, read_picture
from libreyolo_exporter.export.convert import convert, go_offline
from libreyolo_exporter.families import BATCH
from libreyolo_plugin.describe import COCO17, PLUGIN, describe

NO_RESULT = "The original model gives no result for this picture. Start again with another picture."


class ChooseTrainingFolder(BaseModel):
    """Choose the folder that LibreYOLO made for the training. It holds the folder weights with the file best.pt."""

    folder: DirectoryPath = Field(title="Training folder")

    @field_validator("folder")
    @classmethod
    def _has_checkpoint(cls, folder: Path) -> Path:
        find_checkpoint(folder)
        return folder


class ChooseModelFile(BaseModel):
    """Choose the .pt file of the model."""

    file: FilePath = Field(title="Model file")

    @field_validator("file")
    @classmethod
    def _is_checkpoint(cls, file: Path) -> Path:
        return find_checkpoint(file)


def get_model(host: Host):
    """The checkpoint that the user chooses, its network, and a name for it. A model that cannot be used shows the screen again."""
    source = host.choose(
        "Where is your model?",
        {"folder": "In a training folder", "file": "In a .pt file"},
        "FreeMoCap can use a LibreYOLO26 model that finds boxes (detect) or keypoints (pose).",
    )
    found = []

    def refuse(answer: BaseModel) -> dict[str, str]:
        host.progress(None, "Reading the model")
        try:
            checkpoint = read_checkpoint(find_checkpoint(getattr(answer, source)))
            checkpoint = replace(checkpoint, classes=converter.class_names(checkpoint.classes))
            found[:] = checkpoint, build_network(checkpoint)
        except ValueError as error:
            return {source: f"FreeMoCap cannot use this model: {str(error).rstrip('.')}."}
        return {}

    path = getattr(host.ask(ChooseTrainingFolder if source == "folder" else ChooseModelFile, refuse), source)
    return *found, path.resolve().name if source == "folder" else path.stem


def ask_points(host: Host, count: int) -> list[str]:
    if count == len(COCO17):
        # The file does not tell it, and a wrong guess makes a human of an animal.
        kind = host.choose(
            "Which points does your model find?",
            {"coco": "The 17 body points of a person in COCO", "other": "Other points"},
            "A LibreYOLO model does not hold the names of its keypoints.",
        )
        if kind == "coco":
            return COCO17

    class NameTheKeypoints(BaseModel):
        __doc__ = f"A LibreYOLO model does not hold the names of its {count} keypoints. Give one name on each line, in the order of your training data."

        points: list[str] = Field([f"point_{number}" for number in range(1, count + 1)], title="Keypoints")

        @field_validator("points")
        @classmethod
        def _fit(cls, points: list[str]) -> list[str]:
            if len(points) != count:
                raise ValueError(f"The model has {count} keypoints. Give {count} names, one on each line.")
            return converter.point_names(points)

    return host.ask(NameTheKeypoints).points


def ask_details(host: Host, suggested: str):
    class NameTheModel(BaseModel):
        """The plugin converts the model, and then compares it with the original on one picture."""

        name: str = Field(suggested[:40], title="Name", min_length=1, max_length=40)
        license: Literal[tuple(converter.LICENSES)] = Field(
            title="License of your model",
            description="The published LibreYOLO26 models have the license Apache-2.0. For a model that you trained, you choose.",
        )
        picture: FilePath | None = Field(
            None,
            title="A picture for the comparison",
            description="Take one that shows what the model finds. With no picture, the plugin takes a picture of a building from LibreYOLO.",
        )

        @field_validator("name")
        @classmethod
        def _has_text(cls, name: str) -> str:
            if not name.strip():
                raise ValueError("Give a name.")
            return name.strip()

        @field_validator("picture")
        @classmethod
        def _can_read(cls, picture: Path | None) -> Path | None:
            if picture is not None and read_picture(picture) is None:
                raise ValueError("This file is not a picture that the plugin can read.")
            return picture

    return host.ask_name(NameTheModel)


def check(host: Host, checkpoint, network, files: dict[str, Path], picture_file: Path | None) -> dict[str, Path]:
    """Compare each file with LibreYOLO on one picture, show the result, and return the files that agree."""
    import cv2
    import numpy as np
    from libreyolo import SAMPLE_IMAGE

    picture = read_picture(picture_file or Path(SAMPLE_IMAGE))
    host.progress(0.6, "Comparing the converted model with the original")
    try:
        result = compare(Original(checkpoint, network), files, picture, BATCH)
    except NoResultError:
        raise PluginError(NO_RESULT) from None
    for precision in files:
        print(precision, {name: value for name, value in result[precision].items() if name != "detections"})
    fp32, count = result["fp32"], len(result["original"]["detections"])
    if not fp32["good"]:
        raise PluginError("The converted model does not give the results of the original model, so nothing is imported.")

    shown = [draw(picture, result[side]["detections"], checkpoint.classes) for side in ("original", "fp32")]
    shown = np.concatenate(shown, axis=1)
    scale = min(1.0, 1600 / shown.shape[1])
    shown = cv2.resize(shown, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # `cv2.imwrite` does not open each path of Windows, and tells it only with its result.
    cv2.imencode(".jpg", cv2.cvtColor(shown, cv2.COLOR_RGB2BGR))[1].tofile(host.work_folder / "comparison.jpg")
    host.show_picture("comparison.jpg", "Left: the original model. Right: the converted model.")
    found = f"Objects that the original finds in the picture: {count}" if count else "The original finds nothing in the picture, so its weak guesses were compared"
    host.notice(f"{found}. The converted model agrees within {fp32['pixels']:.2f} pixels.")
    if not result["fp16"]["good"]:
        files["fp16"].unlink()
        host.notice("The half-precision file gives other results than the original, so the import has only the full-precision file.")
        return {"fp32": files["fp32"]}
    return files


def main() -> None:
    go_offline()
    with connect() as host, tempfile.TemporaryDirectory(dir=host.work_folder, ignore_cleanup_errors=True) as scratch, contextlib.chdir(scratch):
        checkpoint, network, name = get_model(host)
        points = ask_points(host, checkpoint.keypoints) if checkpoint.keypoints else None
        place = None if points else converter.ask_detector_place(host, checkpoint.classes)
        details = ask_details(host, name)

        host.progress(0.1, "Converting the model")
        model_id = converter.model_id(details.name)
        size = f"{checkpoint.image_size}x{checkpoint.image_size}"
        folder = converter.model_folder(host.work_folder, PLUGIN, model_id)
        files = convert(checkpoint, network, folder, f"{model_id}-{size}")
        files = check(host, checkpoint, network, files, details.picture)

        host.progress(0.95, "Writing the files")
        host.done(**describe(host.work_folder, details.name, files, size, checkpoint.classes, points, place, details.license))


if __name__ == "__main__":
    main()
