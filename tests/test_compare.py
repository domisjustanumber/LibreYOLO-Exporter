from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from libreyolo_exporter.export import compare as comparison
from libreyolo_exporter.export.compare import difference, positions, read_picture, select
from libreyolo_exporter.export.graph import largest_value
from libreyolo_exporter.parity.host import match, rows_of

ROW = [10.0, 10.0, 50.0, 60.0, 0.9, 0.0, 20.0, 30.0, 0.8]


def rows(*changes: dict) -> np.ndarray:
    result = np.array([ROW] * len(changes))
    for row, change in zip(result, changes, strict=True):
        for column, value in change.items():
            row[column] = value
    return result


def test_positions_are_the_box_and_the_keypoints():
    assert positions(rows({})).tolist() == [[10, 10, 50, 60, 20, 30]]


def test_select_keeps_the_best_row_of_each_object_and_each_class():
    found = select(rows({4: 0.5}, {}, {5: 1.0, 4: 0.6}, {0: 200.0, 2: 240.0, 4: 0.7}, {0: 300.0, 2: 340.0, 4: 0.2}), 0.25)
    assert found[:, 4].tolist() == [0.9, 0.7, 0.6]
    assert select(rows({4: 0.1}), 0.25).shape == (0, 9)


def test_difference_takes_the_worst_value_of_the_nearest_row():
    found = difference(rows({}), rows({6: 23.0, 8: 0.7}, {0: 90.0}), scale=0.5)
    assert found == pytest.approx({"pixels": 1.5, "score": 0.1})


@pytest.mark.parametrize("change", [{5: 1.0}, {0: np.nan}, {4: np.nan}, {6: np.nan}, {8: np.nan}])
def test_a_missing_class_or_a_nan_never_agrees(change):
    found = difference(rows({}), rows(change), scale=1.0)
    assert not (found["pixels"] <= 2 and found["score"] <= 0.02)


def test_match_counts_the_detections_with_no_partner():
    assert match(rows({}), rows({4: 0.8}), 1.0) == pytest.approx({"pixels": 0, "score": 0.1, "missing": 0, "extra": 0})
    found = match(rows({}, {0: 200.0}), rows({}, {0: 100.0}, {5: 1.0}), 1.0)
    assert (found["missing"], found["extra"]) == (1, 2)
    assert match(rows({}), rows({0: np.nan}), 1.0)["missing"] == 1


def run_compare(monkeypatch, run_onnx, guesses=(0.9,)):
    """`compare` with a stand-in for LibreYOLO. `prepare` keeps a mark of the picture, so a stand-in file can tell the pictures apart."""
    found = rows(*({4: score} for score in guesses)).reshape(-1, len(ROW))
    original = SimpleNamespace(side=100, detect=lambda picture, score: found[found[:, 4] > score])
    monkeypatch.setattr(comparison, "prepare", lambda picture, side: np.linspace(0, 1, 3 * side * side, dtype=np.float32).reshape(3, side, side))
    monkeypatch.setattr(comparison, "to_picture", lambda found, picture, side: found)
    monkeypatch.setattr(comparison, "run_onnx", run_onnx)
    return comparison.compare(original, {"fp32": None}, np.zeros((100, 100, 3), np.uint8), 3)


def each_picture(file, images):
    """A good file: the box of a picture depends on that picture only."""
    return np.stack([rows({0: 10.0 + 50 * float(image[0, 0, 0])}) for image in images])


def test_compare_finds_a_file_that_mixes_the_pictures_of_a_batch(monkeypatch):
    assert run_compare(monkeypatch, each_picture)["fp32"]["good"]
    assert not run_compare(monkeypatch, lambda file, images: np.stack([each_picture(file, images)[0]] * 3))["fp32"]["good"]


def test_compare_uses_the_guesses_of_a_picture_with_no_detection(monkeypatch):
    found = run_compare(monkeypatch, lambda file, images: np.stack([rows({4: 0.1})] * 3), guesses=(0.1,))
    assert found["fp32"]["good"] and not len(found["original"]["detections"])
    with pytest.raises(comparison.NoResultError):
        run_compare(monkeypatch, each_picture, guesses=())


def test_rows_of_a_picture_with_no_detection():
    keypoints = SimpleNamespace(keypoints=np.zeros((0, 17, 2)), raw_scores=np.zeros((0, 17)))
    empty = SimpleNamespace(boxes=np.zeros((0, 4)), scores=np.zeros(0), class_indices=np.zeros(0), keypoints=keypoints)
    assert rows_of(empty).shape == (0, 6 + 3 * 17)


@pytest.mark.parametrize("weight, value, expected", [(1.0, 5.0, 5.0), (900.0, 0.001, 900.0), (1.0, float("nan"), None)])
def test_the_largest_value_reads_results_and_weights_and_keeps_a_nan(tmp_path, weight, value, expected):
    ends = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2]) for name in ("in", "out")]
    nodes = [helper.make_node("Mul", ["in", "w"], ["middle"]), helper.make_node("Relu", ["middle"], ["out"])]
    onnx.save(helper.make_model(helper.make_graph(nodes, "g", ends[:1], ends[1:], [helper.make_tensor("w", TensorProto.FLOAT, [1], [weight])]),
                                opset_imports=[helper.make_opsetid("", 18)], ir_version=10), tmp_path / "a.onnx")  # fmt: skip
    found = largest_value(tmp_path / "a.onnx", np.array([[value, 0.0]], np.float32))
    assert np.isnan(found) if expected is None else found == pytest.approx(expected)


def test_a_picture_with_a_name_that_is_not_ascii(tmp_path):
    import cv2

    path = tmp_path / "Bild é 鼠.png"
    cv2.imencode(".png", np.full((2, 3, 3), (255, 0, 0), np.uint8))[1].tofile(path)
    assert read_picture(path)[0, 0].tolist() == [0, 0, 255]
    path.write_text("text")
    assert read_picture(path) is None
