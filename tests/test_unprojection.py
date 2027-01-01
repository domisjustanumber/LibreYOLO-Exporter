"""The change of scale of `parity/unprojection.py`."""

import numpy as np

from libreyolo_exporter.parity.unprojection import to_spec_scale


def test_a_side_that_the_resize_rounds_gets_its_own_scale():
    # 1000 x 563 at 640: the scale is 0.64, and the height 360.32 becomes 360.
    row = np.array([[10.0, 100.0, 500.0, 563.0, 0.9, 0, 250.0, 200.0, 0.8]])
    factor = 360.32 / 360
    expected = [[10.0, 100 * factor, 500.0, 563.0, 0.9, 0, 250.0, 200 * factor, 0.8]]
    np.testing.assert_allclose(to_spec_scale(row, 1000, 563, 640), expected)


def test_a_picture_with_whole_sizes_does_not_change():
    row = np.array([[10.0, 100.0, 500.0, 400.0, 0.9, 0]])
    np.testing.assert_array_equal(to_spec_scale(row, 1280, 720, 640), row)
