import numpy as np
import pytest

from src.pores import keep_components, local_thickness, match_instances, min_diameter_px, split_pores


def disk(shape, center, radius):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius ** 2


def test_resolvability_floor():
    assert min_diameter_px(5.0) == 2.0 and min_diameter_px(1.0) == 2.0
    assert min_diameter_px(0.12) == pytest.approx(16.67, abs=0.01)
    mask = np.zeros((20, 20), bool)
    mask[1, 1:4] = True  # 3 px: equivalent diameter 1.95 < 2
    mask[10:12, 10:12] = True  # 4 px: 2.26
    kept = keep_components(mask, 5.0)
    assert not kept[1, 1:4].any() and kept[10:12, 10:12].all()
    assert not keep_components(mask, 0.12).any()  # both below 16.7 px at 0.12 nm/px


def test_peak_and_area_filters():
    mask = np.zeros((30, 30), bool)
    mask[2:6, 2:6] = True  # 16 px, confident
    mask[20:28, 20:28] = True  # 64 px, unsure
    prob = np.where(mask, 0.6, 0.0)
    prob[3, 3] = 0.95
    peak = keep_components(mask, 5.0, prob=prob, min_peak=0.9)
    assert peak[2:6, 2:6].all() and not peak[20:28, 20:28].any()
    area = keep_components(mask, 5.0, min_area=32)
    assert not area[2:6, 2:6].any() and area[20:28, 20:28].all()


def test_split_two_touching_pores_but_not_a_slit():
    shape = (80, 120)
    pair = disk(shape, (40, 35), 20) | disk(shape, (40, 85), 20) | (np.abs(np.arange(80) - 40)[:, None] <= 3) & (
        (np.arange(120) > 35) & (np.arange(120) < 85))[None]
    labels, n = split_pores(pair)
    assert n == 2 and (labels[pair] > 0).all() and (labels[~pair] == 0).all()
    assert labels[40, 30] != labels[40, 90]
    slit = np.zeros(shape, bool)
    slit[30:50, 10:110] = True  # constant width: one ridge of equal distance values
    assert split_pores(slit)[1] == 1


def test_split_counts_grow_with_neck_and_keep_corner_pores():
    shape = (60, 60)
    mask = disk(shape, (20, 20), 12) | disk(shape, (20, 40), 12)
    counts = [split_pores(mask, neck)[1] for neck in (0.3, 0.5, 0.7, 0.9)]
    assert counts == sorted(counts) and counts[0] >= 1
    corner = np.zeros((10, 10), bool)
    corner[1:4, 1:4] = True
    corner[4, 4] = True  # touches the square only at a corner
    labels, n = split_pores(corner)
    assert n >= 1 and (labels[corner] > 0).all()


def test_local_thickness_of_disk_and_strip():
    shape = (120, 160)
    d = disk(shape, (60, 60), 30)
    t = local_thickness(d)
    assert (t[~d] == 0).all() and (t[d] > 0).all()
    assert np.median(t[d]) == pytest.approx(60, rel=0.1)  # within a grid step (2^(1/8) = 9%)
    strip = np.zeros(shape, bool)
    strip[40:60, 10:150] = True  # 20 px wide
    assert np.median(local_thickness(strip)[strip]) == pytest.approx(20, rel=0.15)
    both = local_thickness(d | strip)
    assert np.median(both[d & ~strip]) > 2 * np.median(both[strip & ~d])


def test_match_instances():
    labels = np.zeros((10, 10), np.int32)
    labels[1:4, 1:4], labels[6:9, 6:9] = 1, 2
    hit_gt, hit_pred = match_instances(labels, 2, labels, 2)
    assert hit_gt.all() and hit_pred.all()
    shifted = np.roll(labels, 2, axis=1)  # IoU 1/5 per pore
    assert not match_instances(shifted, 2, labels, 2)[0].any()
