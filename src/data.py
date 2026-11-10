"""Dataset indexing, loading, PyTorch datasets and augmentation for the SEM activated-carbon pore dataset.

Datasets return images as float tensors in [0, 1]; normalisation happens inside the model
(src/models.py). Geometric augmentation runs on the CPU in the dataset, intensity augmentation
runs batch-wise on the GPU (`augment_intensity`) so it never becomes the bottleneck for small models.
"""

import math
import re
from pathlib import Path

import cv2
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


def samples_by_name(names: list[str]) -> list[dict]:
    index = {s["name"]: s for s in list_samples(drop_duplicates=False)}
    return [index[n] for n in names]


def load_image(path: Path, keep_databar: bool = False) -> np.ndarray:
    """uint8 HxW grayscale image (1280x896 without the databar)."""
    image = np.asarray(Image.open(path).convert("L"))
    return image if keep_databar else image[:-DATABAR_ROWS]


def load_mask(path: Path, keep_databar: bool = False) -> np.ndarray:
    """bool HxW pore mask."""
    mask = np.asarray(Image.open(path).convert("L")) > 0
    return mask if keep_databar else mask[:-DATABAR_ROWS]


def augment_intensity(x: torch.Tensor) -> torch.Tensor:
    """Per-image gamma, contrast, brightness and detector noise. x: Bx1xHxW in [0, 1]."""
    rand = lambda lo, hi: torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(lo, hi)
    x = x.clamp(0, 1) ** rand(0.7, 1.4)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * rand(0.75, 1.25) + mean + rand(-0.1, 0.1)
    x = x + torch.randn_like(x) * rand(0.0, 0.03)
    return x.clamp(0, 1)


class TileDataset(torch.utils.data.Dataset):
    """Random square tiles cropped from full-resolution images, with random scale, rot90 and flips.

    One epoch draws `tiles_per_image` tiles from every image. `scale_jitter` (lo, hi) draws a
    log-uniform zoom: a crop of tile/zoom px, at most the image height, is resized to the tile;
    None keeps native pixels. Randomness comes from torch's RNG so each DataLoader worker gets
    a different stream.
    """

    def __init__(self, samples: list[dict], tile: int = 512, tiles_per_image: int = 4,
                 augment: bool = True, scale_jitter: tuple[float, float] | None = None):
        self.images = [load_image(s["image"]) for s in samples]
        self.masks = [load_mask(s["mask"]) for s in samples]
        self.tile, self.tiles_per_image, self.augment = tile, tiles_per_image, augment
        self.scale_jitter = scale_jitter

    def __len__(self):
        return len(self.images) * self.tiles_per_image

    def __getitem__(self, index):
        image, mask = self.images[index // self.tiles_per_image], self.masks[index // self.tiles_per_image]
        crop = self.tile
        if self.augment and self.scale_jitter:
            lo, hi = map(math.log, self.scale_jitter)
            crop = min(round(self.tile / math.exp(lo + (hi - lo) * float(torch.rand(())))), *image.shape)
        y, x, k, flip = (int(torch.randint(n, ())) for n in
                         (image.shape[0] - crop + 1, image.shape[1] - crop + 1, 4, 2))
        image = image[y:y + crop, x:x + crop]
        mask = mask[y:y + crop, x:x + crop]
        if crop != self.tile:
            size = (self.tile, self.tile)
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if crop > self.tile else cv2.INTER_LINEAR)
            mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        if self.augment:
            image, mask = np.rot90(image, k), np.rot90(mask, k)
            if flip:
                image, mask = image[:, ::-1], mask[:, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(image)).float()[None] / 255,
                torch.from_numpy(np.ascontiguousarray(mask)).float()[None])


class FullImageDataset(torch.utils.data.Dataset):
    """Whole 1280x896 images for evaluation. Returns (image 1xHxW in [0, 1], mask 1xHxW bool, name)."""

    def __init__(self, samples: list[dict]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        s = self.samples[index]
        image = torch.from_numpy(load_image(s["image"])).float()[None] / 255
        return image, torch.from_numpy(load_mask(s["mask"]))[None], s["name"]
