import numpy as np
import pytest

from libreyolo_exporter.parity.gpu import judge, pairs

ROW = [10.0, 10.0, 50.0, 60.0, 0.9, 0.0, 20.0, 30.0, 0.8]


def pictures(**changes) -> np.ndarray:
    """20 pictures with one row. The changes are for the first three: more than the share that can fail."""
    result = np.array([[ROW]] * 20)
    for column, value in changes.items():
        result[:3, 0, int(column[1:])] = value
    return result


def test_equal_results_are_good():
    assert judge(pictures(), pictures(), pictures())["good"]


@pytest.mark.parametrize("change", [{"c0": 30.0}, {"c4": 0.1}, {"c5": 1.0}, {"c6": 25.0}, {"c6": np.nan}, {"c8": np.nan}])
def test_a_moved_a_missing_or_a_damaged_result_is_not_good(change):
    assert not judge(pictures(), pictures(**change), pictures())["good"]


def test_one_lost_picture_or_no_detection_is_not_good():
    lost = pictures()
    lost[0] = np.nan
    assert judge(pictures(), lost, pictures())["lost_inputs"] == 1
    assert not judge(pictures(), lost, pictures())["good"]
    assert not judge(*[pictures()[:0]] * 3)["good"]


def test_pairs_take_the_largest_overlap_first():
    a = np.array([ROW, ROW])
    a[1, :4] += 5
    assert [(i, j) for i, j, _ in pairs(a, a[::-1])] in ([(1, 0), (0, 1)], [(0, 1), (1, 0)])
