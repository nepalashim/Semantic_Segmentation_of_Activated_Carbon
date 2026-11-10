import numpy as np
import pytest

from src.summarize import average_scores, holm, leak_means, paired_test, pm, same_image_effect, series_interval


def test_holm_step_down():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def test_paired_test_shares_images_and_averages_zoom_series():
    a = {str(i): 0.5 + 0.01 * i for i in range(20)}
    b = {str(i): 0.4 + 0.002 * i for i in range(20)}
    b["only_in_b"] = 0.9
    groups = {str(i): i // 2 for i in range(20)}  # each zoom series holds two images
    t = paired_test(a, b, groups)
    assert (t["n"], t["n_groups"]) == (20, 10)
    assert t["diff"] == pytest.approx(100 * np.mean([a[k] - b[k] for k in a]))
    assert t["p"] < t["p_groups"] < 0.05  # fewer independent units give less evidence
    assert t["interval"][0] < t["diff"] < t["interval"][1]


def test_series_interval_resamples_whole_series():
    # Every series has the same mean difference, so any resampling of whole series gives exactly that.
    diff = np.array([1.0, 3.0, 2.0, 2.0, 0.0, 4.0])
    ids = np.array([0, 0, 1, 1, 2, 2])
    assert series_interval(diff, ids) == pytest.approx([2.0, 2.0])
    # With differing series means the interval has width, and stays within the series means.
    low, high = series_interval(np.array([0.0, 0.0, 5.0, 5.0]), np.array([0, 0, 1, 1]))
    assert 0.0 <= low < high <= 5.0


def test_same_image_effect_separates_leaked_from_clean():
    split = {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.8, "e": 0.9, "f": 0.6, "clean": 0.5, "only_split": 1.0}
    cv = {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5, "e": 0.5, "f": 0.5, "clean": 0.6}
    e = same_image_effect(split, cv, {"a", "b", "c", "d", "e", "f", "only_split"})
    assert e["n"] == 6
    assert e["diff"] == pytest.approx(100 * np.mean([0.4, 0.3, 0.2, 0.3, 0.4, 0.1]))
    assert e["median"] == pytest.approx(30)
    assert e["clean_diff"] == pytest.approx(-10)


def test_average_scores():
    assert average_scores([{"a": 0.2}, {"a": 0.4}]) == {"a": pytest.approx(0.3)}


def test_paired_test_needs_enough_shared_images():
    assert paired_test({"1": 0.5}, {"1": 0.4}, {"1": 0}) is None


def test_leak_means_and_empty_cells():
    rows = lambda r: r["rows"]
    run = {"rows": [{"name": "a", "dice": 0.8}, {"name": "b", "dice": 0.6}, {"name": "c", "dice": 0.2}]}
    assert leak_means([run], rows, {"a", "b"}) == ([pytest.approx(0.7)], [pytest.approx(0.2)])
    assert leak_means([], rows, {"a"}) == ([], [])
    assert pm([]) == "–"
