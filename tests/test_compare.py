import numpy as np
import pytest

from libreyolo_exporter.export.compare import difference, positions, select
from libreyolo_exporter.parity.host import match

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
