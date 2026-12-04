"""Guards for the ink preprocessing.

The failure this suite exists for is silent: an image that normalizes to
nothing still gets a correct label attached, so training "works" and the model
then fails on that class for no visible reason.

The tests are on synthetic strokes rather than real characters, which is the
point -- they pin down the three claims in `preprocess.py` without needing a
dataset.
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import preprocess as P  # noqa: E402


def _bar(height, width, y0, x0, size=64):
    ink = np.zeros((size, size))
    ink[y0:y0 + height, x0:x0 + width] = 1.0
    return ink


def test_output_is_square_in_range_and_float32():
    grid, ok = P.normalize(_bar(40, 20, 10, 20), out=20)
    assert ok
    assert grid.shape == (20, 20)
    assert grid.dtype == np.float32
    assert grid.min() >= 0.0 and grid.max() <= 1.0


def test_blank_input_is_reported_not_silently_labeled():
    grid, ok = P.normalize(np.zeros((64, 64)))
    assert not ok
    assert grid.sum() == 0.0


def test_aspect_ratio_is_preserved():
    """Squashing the bbox to a square would map a vertical stroke onto `一`."""
    gh, _ = P.normalize(_bar(4, 48, 30, 8))     # horizontal stroke
    gv, _ = P.normalize(_bar(48, 4, 8, 30))     # vertical stroke

    assert (gh.mean(axis=1) > 0.05).sum() < (gv.mean(axis=1) > 0.05).sum()
    assert float(np.linalg.norm(gh - gv)) > 2.0, "strokes collapsed to one shape"


def test_the_frame_is_removed_so_position_stops_mattering():
    """The 46-point claim: the same stroke anywhere normalizes to the same grid.

    Without the bounding-box crop these two differ as much as two different
    characters, which is why nearest centroid scores 32% on uncropped images
    and 80% after it.
    """
    top_left = P.normalize(_bar(4, 40, 5, 10))[0]
    bottom_right = P.normalize(_bar(4, 40, 50, 14))[0]
    assert np.allclose(top_left, bottom_right, atol=1e-6)


def test_centre_of_mass_moves_to_the_centre():
    """An off-centre blob must end up centred, as MNIST images are."""
    ink = np.zeros((32, 32))
    ink[0:6, 0:6] = 1.0
    grid, ok = P.normalize(ink, out=20)
    assert ok
    ys, xs = np.mgrid[0:20, 0:20]
    w = grid / grid.sum()
    assert abs((ys * w).sum() - 9.5) < 1.5
    assert abs((xs * w).sum() - 9.5) < 1.5
