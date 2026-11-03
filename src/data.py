"""Dataset indexing, loading and PyTorch datasets for the SEM activated-carbon pore dataset."""

import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "sem-activated-carbon-dataset" / "sem-activated-carbon-dataset"

# Hitachi info bar at the bottom of every image. Only 7 masks touch it, where labels of pores at
# the image edge spill 1-6 rows into the bar; cropping removes those pixels too.
DATABAR_ROWS = 64
DUPLICATES = {"79": "78"}  # img_79 is a pixel-identical copy of img_78 (image and mask)
MASK_NAME_FIXES = {"603P": "603"}  # img_603P.tif is paired with mask_603.tif

# Grayscale equivalent of the ImageNet statistics expected by pretrained encoders
# (smp sums the RGB filters of the first conv when in_channels=1).
NORM_MEAN, NORM_STD = 0.449, 0.226


def series_of(name: str) -> str:
    """Filename series: 'P', 'W', 'mo' or 'plain' (no prefix/suffix)."""
    m = re.fullmatch(r"([a-z]*)\d+([A-Za-z]*)", name)
    if m is None:
        raise ValueError(f"unexpected sample name {name!r}")
    return (m.group(1) + m.group(2)) or "plain"


def list_samples(drop_duplicates: bool = True, data_dir: Path = DATA_DIR) -> list[dict]:
    """All image/mask pairs, sorted by filename. Each sample: name, series, image, mask."""
    samples = []
    for image in sorted((data_dir / "images").glob("img_*.tif")):
        name = image.stem.removeprefix("img_")
        if drop_duplicates and name in DUPLICATES:
            continue
        mask = data_dir / "masks" / f"mask_{MASK_NAME_FIXES.get(name, name)}.tif"
        if not mask.exists():
            raise FileNotFoundError(mask)
        samples.append({"name": name, "series": series_of(name), "image": image, "mask": mask})
    return samples


def load_image(path: Path, keep_databar: bool = False) -> np.ndarray:
    """uint8 HxW grayscale image (1280x896 without the databar)."""
    image = np.asarray(Image.open(path).convert("L"))
    return image if keep_databar else image[:-DATABAR_ROWS]


def load_mask(path: Path, keep_databar: bool = False) -> np.ndarray:
    """bool HxW pore mask."""
    mask = np.asarray(Image.open(path).convert("L")) > 0
    return mask if keep_databar else mask[:-DATABAR_ROWS]


def normalize(image: np.ndarray) -> np.ndarray:
    return (image.astype(np.float32) / 255.0 - NORM_MEAN) / NORM_STD


def _augment(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    """Geometric (flips, rot90) and SEM-plausible intensity jitter. image is float in [0, 1]."""
    k = int(rng.integers(4))
    image, mask = np.rot90(image, k), np.rot90(mask, k)
    if rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    image = np.clip(image, 0.0, 1.0) ** rng.uniform(0.7, 1.4)  # gamma
    mean = image.mean()
    image = (image - mean) * rng.uniform(0.75, 1.25) + mean + rng.uniform(-0.1, 0.1)
    image = image + rng.normal(0.0, rng.uniform(0.0, 0.03), image.shape)  # detector noise
    return np.clip(image, 0.0, 1.0), mask


class TileDataset(torch.utils.data.Dataset):
    """Random square tiles cropped from full-resolution images, for training.

    One epoch draws `tiles_per_image` tiles from every image. Randomness comes from torch's
    RNG so each DataLoader worker gets a different stream.
    """

    def __init__(self, samples: list[dict], tile: int = 512, tiles_per_image: int = 4,
                 augment: bool = True):
        self.images = [load_image(s["image"]) for s in samples]
        self.masks = [load_mask(s["mask"]) for s in samples]
        self.tile, self.tiles_per_image, self.augment = tile, tiles_per_image, augment

    def __len__(self):
        return len(self.images) * self.tiles_per_image

    def __getitem__(self, index):
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, ()).item()))
        image, mask = self.images[index // self.tiles_per_image], self.masks[index // self.tiles_per_image]
        y = int(rng.integers(image.shape[0] - self.tile + 1))
        x = int(rng.integers(image.shape[1] - self.tile + 1))
        image = image[y:y + self.tile, x:x + self.tile].astype(np.float32) / 255.0
        mask = mask[y:y + self.tile, x:x + self.tile]
        if self.augment:
            image, mask = _augment(image, mask, rng)
        image = (image - NORM_MEAN) / NORM_STD
        return (torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None],
                torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None])


class FullImageDataset(torch.utils.data.Dataset):
    """Whole 1280x896 images for evaluation. Returns (image 1xHxW, mask 1xHxW, name)."""

    def __init__(self, samples: list[dict]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        s = self.samples[index]
        image = torch.from_numpy(normalize(load_image(s["image"])))[None]
        mask = torch.from_numpy(load_mask(s["mask"]).astype(np.float32))[None]
        return image, mask, s["name"]
