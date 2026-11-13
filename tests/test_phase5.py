import numpy as np
import pytest
from PIL import Image

from src.data import DATABAR_ROWS, TileDataset
from src.learning_curve import ALL, subset

TRAIN = [f"{i}" for i in range(30)]
GROUPS = {name: i // 4 for i, name in enumerate(TRAIN)}  # series of 4 images (the last of 2)


def test_subsets_are_nested_deterministic_and_vary_by_draw_and_fold():
    draw = lambda n, fold=0, d=0: subset(TRAIN, GROUPS, n, fold, d)
    sizes = [draw(n) for n in (5, 10, 20)]
    assert [len(s) for s in sizes] == [5, 10, 20] and all(len(set(s)) == len(s) for s in sizes)
    assert sizes[0] == sizes[1][:5] and sizes[1] == sizes[2][:10]
    assert draw(10) == draw(10)
    assert draw(10, d=1) != draw(10) and draw(10, fold=1) != draw(10)
    assert draw(ALL) == TRAIN


def test_subsets_take_whole_series_in_turn():
    order = subset(TRAIN, GROUPS, len(TRAIN), 0, 0)
    series = [GROUPS[n] for n in order]
    starts = [i for i in range(len(series)) if i == 0 or series[i] != series[i - 1]]
    assert len(starts) == len(set(GROUPS.values()))  # each series appears as one run


def test_subset_rejects_impossible_sizes():
    with pytest.raises(ValueError):
        subset(TRAIN, GROUPS, 31, 0, 0)


@pytest.fixture
def samples(tmp_path):
    out = []
    for k in range(3):
        image = np.full((200 + DATABAR_ROWS, 200), 50 * k, np.uint8)
        Image.fromarray(image).save(tmp_path / f"image{k}.tif")
        Image.fromarray(image).save(tmp_path / f"mask{k}.tif")
        out.append({"image": tmp_path / f"image{k}.tif", "mask": tmp_path / f"mask{k}.tif", "nm_per_px": 1.0})
    return out


def test_epoch_tiles_fixes_the_epoch_length_and_spreads_tiles_evenly(samples):
    usual = TileDataset(samples, tile=64, tiles_per_image=4)
    assert len(usual) == 12 and [usual.image_of(i) for i in range(12)] == [0] * 4 + [1] * 4 + [2] * 4
    fixed = TileDataset(samples, tile=64, tiles_per_image=4, epoch_tiles=20)
    assert len(fixed) == 20 and np.bincount([fixed.image_of(i) for i in range(20)]).tolist() == [7, 7, 6]
    assert all(fixed[i][0].mean() * 255 == pytest.approx(50 * fixed.image_of(i)) for i in range(20))


def test_collect_averages_draws_per_image_and_sums_counts():
    from src.phase4_filter import COLS, C
    from src.summarize_phase5 import collect

    def row(pred, gt, matched, err):
        r = [0.0] * len(COLS)
        r[C["pred"]], r[C["gt"]], r[C["matched"]], r[C["porosity_err"]] = pred, gt, matched, err
        return r

    entries = [({"draw": 0}, {"names": ["a", "b"], "dice": [0.5, 0.7], "rows": [row(2, 4, 1, 0.1), row(3, 3, 3, -0.2)]}),
               ({"draw": 1}, {"names": ["a", "b"], "dice": [0.7, 0.9], "rows": [row(4, 4, 3, -0.3), row(1, 3, 1, 0.0)]})]
    c = collect(entries)
    assert c["dice"] == {"a": 0.6, "b": 0.8} and c["runs"] == 2
    assert c["draw_dice"] == {0: 0.6, 1: 0.8}
    assert c["rows"]["a"][C["matched"]] == 4 and c["rows"]["b"][C["pred"]] == 4
    assert abs(c["porosity"]["a"] - 0.2) < 1e-12 and abs(c["porosity"]["b"] - 0.1) < 1e-12
