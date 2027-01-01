import math

import numpy as np
import pytest

from libreyolo_exporter.parity import gate
from libreyolo_exporter.parity.pairs import clear_difference, compare, point_95

PERSON = [10.0, 10, 50, 110, 0.9, 0, 20, 30, 0.8, 40, 50, 0.7]
OTHER = [300.0, 10, 340, 110, 0.6, 0, 320, 30, 0.8, 330, 50, 0.7]


def changed(row: list, **columns: float) -> np.ndarray:
    """One picture with one row. `c4=0.5` changes column 4."""
    found = np.array([row], np.float32)
    for name, value in columns.items():
        found[0, int(name[1:])] = value
    return found


def test_the_95_point_is_a_value_of_the_set():
    assert point_95(np.arange(1.0, 141)) == 133
    assert point_95(np.array([1.0, math.inf])) == math.inf


def test_a_position_is_in_pixels_of_the_model_input():
    found = compare(changed(PERSON), changed(PERSON, c0=12, c7=34), (0.5, 0.25))
    assert found["box"] == [1.0] and found["keypoint"] == [1.0, 0.0] and not found["moved_points"]


def test_a_row_of_one_side_has_no_keypoint_value():
    found = compare(np.concatenate([changed(PERSON), changed(OTHER)]), changed(PERSON), (1, 1))
    assert found["box"] == [0, math.inf] and len(found["keypoint"]) == 2 and [len(side) for side in found["alone"]] == [1, 0]
    assert compare(changed(PERSON), changed(PERSON, c5=1), (1, 1))["box"] == [math.inf] * 2  # another class is no partner


def test_a_large_change_of_the_score_is_a_clear_difference():
    assert clear_difference([compare(changed(PERSON), changed(PERSON, c4=0.86), (1, 1))])["passes"]
    assert not clear_difference([compare(changed(PERSON), changed(PERSON, c4=0.8), (1, 1))])["passes"]
    assert not clear_difference([compare(changed(PERSON), changed(PERSON, c6=25), (1, 1))])["passes"]


def judge(package: np.ndarray, file: np.ndarray | None = None, final: np.ndarray | None = None) -> list[str]:
    """The failures of an fp32 file whose reference is PERSON."""
    reference = changed(PERSON)
    file = reference if file is None else file
    rows = {"accepted": reference, "accepted_low": reference, "final": reference if final is None else final, "fp32": file, "fp32_low": file}
    rows |= {"fp32_package": package, "fp32_raw_difference": np.zeros(len(PERSON))}
    return gate.check_file({f"a/{name}": value for name, value in rows.items()}, {"a": None}, {"a": (1, 1)}, "fp32", 640)["failures"]


@pytest.mark.parametrize(
    ("arguments", "start"),
    [
        ({"package": changed(PERSON, c0=10.001)}, "gate: box"),
        ({"package": changed(PERSON, c4=0.9001)}, "gate: score"),
        ({"package": np.concatenate([changed(PERSON), changed(OTHER)])}, "gate: a: only one side"),
        ({"package": changed(PERSON, c0=10.1), "file": changed(PERSON, c0=10.1)}, "export error: box"),
        ({"package": changed(PERSON), "final": changed(PERSON, c4=0.7)}, "clear difference"),
    ],
)
def test_each_check_stops_its_own_fault(arguments: dict, start: str):
    assert judge(changed(PERSON)) == []
    failures = judge(**arguments)
    assert failures and failures[0].startswith(start)
