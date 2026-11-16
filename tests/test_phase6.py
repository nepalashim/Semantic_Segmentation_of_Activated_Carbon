import matplotlib.colors
import numpy as np

from src.failure_analysis import BOTH, EXTRA, MISSED, overlay


def test_overlay_colours_missed_extra_and_both_pixels_and_keeps_the_rest_grey():
    image = np.tile(np.linspace(0, 255, 4), (2, 1))
    gt = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], bool)
    pred = np.array([[0, 1, 1, 0], [0, 0, 0, 0]], bool)
    rgb = overlay(image, gt, pred, alpha=1.0)
    assert np.allclose(rgb[0, 0], matplotlib.colors.to_rgb(MISSED))
    assert np.allclose(rgb[0, 1], matplotlib.colors.to_rgb(BOTH))
    assert np.allclose(rgb[0, 2], matplotlib.colors.to_rgb(EXTRA))
    assert np.allclose(rgb[0, 3], rgb[0, 3, 0]) and np.allclose(rgb[1], rgb[1, :, :1])  # untouched pixels stay grey
