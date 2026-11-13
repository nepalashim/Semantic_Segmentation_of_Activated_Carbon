import numpy as np

from src.phase4_filter import C, COLS, SETTINGS, choose, f1


def rows_with(pred, gt, matched):
    """Count rows (images, settings, COLS) with the given totals in the first image."""
    rows = np.zeros((2, len(SETTINGS), len(COLS)))
    rows[0, :, C["pred"]], rows[0, :, C["gt"]], rows[0, :, C["matched"]] = pred, gt, matched
    return rows


def test_pooled_f1():
    rows = np.zeros((2, len(COLS)))
    rows[:, C["pred"]], rows[:, C["gt"]], rows[:, C["matched"]] = (10, 30), (20, 20), (5, 15)
    precision, recall, score = f1(rows)
    assert precision == 0.5 and recall == 0.5 and score == 0.5


def test_choose_best_setting_per_family_and_overall():
    n = len(SETTINGS)
    matched = np.full(n, 5.0)
    best_area = next(i for i, s in enumerate(SETTINGS) if s == ("area", 256))
    best_peak = next(i for i, s in enumerate(SETTINGS) if s == ("peak", 0.9))
    matched[best_area], matched[best_peak] = 7, 8
    picked = choose(rows_with(np.full(n, 10.0), np.full(n, 10.0), matched))
    assert SETTINGS[picked["area"]] == ("area", 256) and SETTINGS[picked["peak"]] == ("peak", 0.9)
    assert SETTINGS[picked["floor"]] == ("floor", 0) and picked["any"] == best_peak


def test_choose_prefers_the_first_setting_on_ties():
    n = len(SETTINGS)
    picked = choose(rows_with(np.full(n, 10.0), np.full(n, 10.0), np.full(n, 5.0)))
    assert picked["any"] == 0 and SETTINGS[picked["peak"]] == ("peak", 0.6)
