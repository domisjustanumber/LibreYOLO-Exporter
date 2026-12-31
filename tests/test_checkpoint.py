"""The checks of a checkpoint that need no torch: `_checked` gets the content of the file."""

import pytest

from libreyolo_exporter.export.checkpoint import UnsupportedError, _checked, find_checkpoint

GOOD = {
    "model_family": "libreyolo26", "task": "pose", "size": "n", "nc": 2, "names": {0: "mouse", 1: "rat"},
    "num_keypoints": 3, "imgsz": 320, "model": {"a": 1.0},
}  # fmt: skip


def read(**changes):
    return _checked({**GOOD, **changes}, float)


def test_a_good_checkpoint():
    found = read()
    assert (found.size, found.task, found.classes, found.keypoints, found.image_size) == ("n", "pose", ["mouse", "rat"], 3, 320)
    assert read(task="detect").keypoints == 0


@pytest.mark.parametrize(
    "changes",
    [{"model_family": "yolonas"}, {"task": "segment"}, {"task": None}, {"channels": 4}, {"input_profile": "ir"}, {"imgsz": 330}, {"imgsz_h": 640}],
)
def test_a_model_that_freemocap_cannot_use(changes):
    with pytest.raises(UnsupportedError):
        read(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"size": "x"}, {"size": []}, {"nc": 3}, {"nc": True}, {"nc": 10**9}, {"names": ["mouse", "rat"]}, {"names": {0: "mouse", 1: " "}},
        {"names": {0: "mouse", 1: "mouse"}}, {"names": {0: "mouse", 1: 7}}, {"num_keypoints": 0}, {"num_keypoints": 10**9},
        {"imgsz": "320"}, {"imgsz": 320000}, {"model": None}, {"model": {"a": "text"}}, {"model": {1: 1.0}},
    ],
)  # fmt: skip
def test_a_damaged_checkpoint_gives_a_sentence(changes):
    with pytest.raises(ValueError):
        read(**changes)


def test_the_file_of_a_training_folder(tmp_path):
    (tmp_path / "weights").mkdir()
    with pytest.raises(ValueError, match="weights/best.pt"):
        find_checkpoint(tmp_path)
    best = tmp_path / "weights/best.pt"
    best.touch()
    assert find_checkpoint(tmp_path) == best == find_checkpoint(best)
    with pytest.raises(ValueError):
        find_checkpoint(tmp_path / "weights/best.onnx")
