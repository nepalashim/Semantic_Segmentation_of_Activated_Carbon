import cv2
import numpy as np
import pytest
from PIL import Image

from src.classical import adaptive_predict, dice, open_close, watershed_predict
from src.data import DATABAR_ROWS, TileDataset


def dark_disks(shape=(300, 400), seed=0):
    """Bright noisy surface with dark disks; returns the uint8 image and the bool pore mask."""
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    pores = np.zeros(shape, bool)
    for cy, cx, r in ((70, 80, 30), (200, 150, 45), (110, 300, 25), (240, 330, 35)):
        pores |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
    noise = np.random.default_rng(seed).normal(0, 4, shape)
    return np.clip(np.where(pores, 50, 180) + noise, 0, 255).astype(np.uint8), pores


def test_open_close_removes_specks_and_keeps_pores():
    _, pores = dark_disks()
    specks = pores.copy()
    specks[10, 10] = specks[290, 390] = True
    assert (open_close(specks, 0) == specks).all()
    assert dice(open_close(specks, 2), pores) > 0.99
    assert not open_close(specks, 2)[10, 10]


def test_adaptive_finds_dark_pores():
    image, pores = dark_disks()
    assert dice(adaptive_predict(image, 64, 16, 1), pores) > 0.9


def test_watershed_finds_dark_pores():
    image, pores = dark_disks()
    assert dice(watershed_predict(image, 1, 5, 50), pores) > 0.95


@pytest.fixture
def sample(tmp_path):
    image, pores = dark_disks((300 + DATABAR_ROWS, 400))
    Image.fromarray(image).save(tmp_path / "image.tif")
    Image.fromarray(pores.astype(np.uint8) * 255).save(tmp_path / "mask.tif")
    return {"image": tmp_path / "image.tif", "mask": tmp_path / "mask.tif"}


def test_scale_jitter_keeps_tile_size_and_alignment(sample):
    tiles = TileDataset([sample], tile=128, tiles_per_image=40, scale_jitter=(0.5, 2.0))
    for i in range(len(tiles)):
        x, y, scale = tiles[i]
        assert x.shape == y.shape == (1, 128, 128) and scale.shape == (2,) and 0.5 <= scale[1] <= 2.0
        assert set(y.unique().tolist()) <= {0.0, 1.0}
        assert ((x < 0.45) == (y > 0.5)).float().mean() > 0.97  # resampled image and mask still agree


def test_scale_jitter_resamples_only_when_enabled(sample, monkeypatch):
    crops, resize = [], cv2.resize
    monkeypatch.setattr(cv2, "resize", lambda image, *a, **k: crops.append(image.shape[0]) or resize(image, *a, **k))

    native = TileDataset([sample], tile=128, tiles_per_image=20, scale_jitter=None)
    assert all(native[i][0].shape == (1, 128, 128) for i in range(len(native))) and not crops

    jittered = TileDataset([sample], tile=128, tiles_per_image=20, scale_jitter=(0.5, 2.0))
    assert all(jittered[i][0].shape == (1, 128, 128) for i in range(len(jittered)))
    assert min(crops) < 128 < max(crops) <= 256  # both zooming in and out, within the range
