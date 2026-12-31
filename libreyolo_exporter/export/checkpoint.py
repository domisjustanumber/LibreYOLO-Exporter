"""Read the numbers and the names of a checkpoint, and make the network new. Nothing of the file runs.

A checkpoint of LibreYOLO is a dict of plain values with the weights in `model` (docs/checkpoint_schema.md of LibreYOLO).
LibreYOLO26 needs no class of another library in it, so the reader permits none.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from libreyolo_exporter.families import LIBRARY_FAMILY, SIZES, STRIDE

TASKS = ("detect", "pose")
MAX_IMAGE_SIZE = 4096
MAX_COUNT = 10_000  # of classes and of keypoints. A hostile file must not ask for a network that fills the memory.


class UnsupportedError(ValueError):
    """The checkpoint is good, but the exporter cannot use the model. The text is a sentence part for the user."""


@dataclass(frozen=True)
class Checkpoint:
    size: str
    task: str
    classes: list[str]
    keypoints: int
    """0 for a detect model."""
    image_size: int
    weights: dict[str, Any] = field(repr=False)


def find_checkpoint(source: Path) -> Path:
    """The checkpoint of a training folder of LibreYOLO, or `source` itself when it is a checkpoint."""
    path = source / "weights" / "best.pt" if source.is_dir() else source
    if path.suffix.lower() != ".pt" or not path.is_file():
        raise ValueError(f"{source.name}: give a .pt file, or a training folder that holds weights/best.pt")
    return path


def read_checkpoint(path: Path) -> Checkpoint:
    """The facts and the weights of a file. A ValueError has a sentence part for the user."""
    import torch

    # A library can permit its classes for the whole process. Here only tensors and plain values are permitted.
    torch.serialization.clear_safe_globals()
    try:
        content = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # A file can hold anything, so the error can have each type.
        raise ValueError("the file cannot be read. It is damaged, or it is not a model of LibreYOLO26") from error
    if type(content) is not dict or "model_family" not in content or "model" not in content:
        raise ValueError("the file does not say which LibreYOLO model it holds. Train or save the model with LibreYOLO 1.10 or newer")
    return _checked(content, torch.Tensor)


def _checked(content: dict, tensor: type) -> Checkpoint:
    family, task, size = (content.get(key) for key in ("model_family", "task", "size"))
    if family != LIBRARY_FAMILY:
        raise UnsupportedError(f"it is a model of the family {_text(family)}. Only LibreYOLO26 is supported")
    if task not in TASKS:
        raise UnsupportedError(f"it is a LibreYOLO26 model for the task {_text(task)}. Only detect and pose are supported")
    if size not in SIZES:
        raise ValueError(f"its size is {_text(size)}, which is not a size of LibreYOLO26")
    if content.get("channels") not in (None, 3) or content.get("input_profile") is not None:
        raise UnsupportedError("it does not take color pictures, and FreeMoCap gives only these")
    count, names = content.get("nc"), content.get("names")
    if not _whole(count, 1, MAX_COUNT) or type(names) is not dict or set(names) != set(range(count)):
        raise ValueError("it does not have one name for each class")
    classes = [names[number] for number in range(count)]
    if not all(type(name) is str and name.strip() for name in classes):
        raise ValueError("a class has no name")
    if twice := sorted({name for name in classes if classes.count(name) > 1}):
        raise ValueError(f"two classes have the name {twice[0]}")
    keypoints = content.get("num_keypoints", 0) if task == "pose" else 0
    if task == "pose" and not _whole(keypoints, 1, MAX_COUNT):
        raise ValueError("it does not say how many keypoints it has")
    image_size = content.get("imgsz")
    if any(content.get(key) not in (None, image_size) for key in ("imgsz_h", "imgsz_w")):
        raise UnsupportedError("its pictures are not square")
    if not _whole(image_size, STRIDE, MAX_IMAGE_SIZE) or image_size % STRIDE:
        raise UnsupportedError(f"its image size is {_text(image_size)}, which is not a multiple of {STRIDE}")
    weights = content["model"]
    if not isinstance(weights, dict) or not all(type(key) is str and type(value) is tensor for key, value in weights.items()):
        raise ValueError("its weights have a wrong form")
    return Checkpoint(size, task, classes, keypoints, image_size, dict(weights))


def _whole(value: Any, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def _text(value: Any) -> str:
    return str(value)[:40] if value is not None else "unknown"


def build_network(checkpoint: Checkpoint):
    """The network of LibreYOLO with the weights of the file. Each weight must have its place, and each place its weight."""
    from libreyolo.models.libreyolo26.nn import LibreYOLO26Model

    network = LibreYOLO26Model(checkpoint.size, len(checkpoint.classes), checkpoint.task, checkpoint.keypoints)
    # The pretraining had a bias after each activation. LibreYOLO ignores it too (`_prepare_state_dict`).
    weights = {key: value for key, value in checkpoint.weights.items() if ".lab." not in key}
    try:
        network.load_state_dict(weights, strict=True)
    except (RuntimeError, ValueError, TypeError) as error:
        raise ValueError("its weights do not fit the LibreYOLO26 network. Another release of LibreYOLO made it, or it is damaged") from error
    return network.eval()
