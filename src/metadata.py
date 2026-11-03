"""Read acquisition metadata from the Hitachi S-4800 databar at the bottom of each SEM image.

The databar is a pure black/white bitmap in a fixed font, so characters are matched exactly
against known glyph fingerprints instead of running OCR.

Layout of the 64-row bar:
  rows  0-16   scale-bar ticks: 11 ticks (10 divisions) spanning the labelled length
  rows 18-60   text, e.g. "S4800 10.0kV 8.7mm x22.0k SE(M)" on the left, "2.00um" on the right

Pixel size is derived two independent ways and cross-checked:
  - from magnification: Hitachi defines magnification against a 127 mm wide image, so
    nm/px = 127e6 nm / (magnification * 1280 px)
  - from the scale bar: label length / (10 * tick spacing)

Run as a script to write data/metadata.csv:  python -m src.metadata
"""

import csv
import hashlib
import re

import numpy as np
from PIL import Image

from src.data import DATABAR_ROWS, PROJECT_ROOT, list_samples

NM_PER_PX_AT_X1 = 127e6 / 1280
TICK_ROWS, TEXT_ROWS = slice(0, 17), slice(18, 60)
SPACE_MIN_GAP = 12  # px; intra-word gaps are <= 11, word gaps 13-17, text-to-label gap > 500
LABEL_MIN_GAP = 200

GLYPHS = {
    "723145ee80": "S", "18eb11c665": "4", "fd690f714d": "8", "9ac701bb14": "0",
    "2798f39381": "1", "eb9c54346c": ".", "058e208e0c": "k", "d2359f4287": "V",
    "af22cd2205": "7", "eed0feb751": "m", "08f9267fda": "x", "2073c17dc6": "2",
    "6c635d2bc0": "E", "92de266508": "(", "252f03c22e": "M", "58667336cb": ")",
    "1b304c2743": "u", "7d4ba13212": "5", "6c3cafc2ba": "n", "448843f640": "9",
    "32ee57db9e": "3", "2b36990cec": "U", "a08f7a1901": "6",
}
UNIT_NM = {"nm": 1.0, "um": 1e3, "mm": 1e6}


def _ink_runs(band: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) column ranges containing ink."""
    ink = np.concatenate([[False], band.any(axis=0), [False]])
    edges = np.flatnonzero(np.diff(ink.astype(np.int8)))
    return list(zip(edges[::2], edges[1::2]))


def _glyph_id(glyph: np.ndarray) -> str:
    glyph = np.ascontiguousarray(glyph)
    return hashlib.sha1(np.packbits(glyph).tobytes() + bytes([glyph.shape[1]])).hexdigest()[:10]


def read_text(bar: np.ndarray) -> tuple[str, str]:
    """Decode the databar text into (left info line, scale-bar label)."""
    band = bar[TEXT_ROWS]
    chunks, prev_end = [[]], None
    for start, end in _ink_runs(band):
        if prev_end is not None and start - prev_end >= LABEL_MIN_GAP:
            chunks.append([])
        elif prev_end is not None and start - prev_end >= SPACE_MIN_GAP:
            chunks[-1].append(" ")
        glyph_id = _glyph_id(band[:, start:end])
        if glyph_id not in GLYPHS:
            raise ValueError(f"unknown databar glyph at column {start} (id {glyph_id})")
        chunks[-1].append(GLYPHS[glyph_id])
        prev_end = end
    if len(chunks) != 2:
        raise ValueError(f"expected info text and scale label, got {len(chunks)} text blocks")
    return "".join(chunks[0]), "".join(chunks[1])


def read_tick_centers(bar: np.ndarray) -> list[float]:
    return [(start + end - 1) / 2 for start, end in _ink_runs(bar[TICK_ROWS])]


def parse_magnification(token: str) -> float:
    """'x22.0k' -> 22000, 'x500' -> 500."""
    m = re.fullmatch(r"x([\d.]+)(k?)", token)
    if m is None:
        raise ValueError(f"not a magnification token: {token!r}")
    return float(m.group(1)) * (1000 if m.group(2) else 1)


def parse_length_nm(label: str) -> float:
    """'2.00um' -> 2000, '500nm' -> 500."""
    m = re.fullmatch(r"([\d.]+)(nm|um|mm)", label)
    if m is None:
        raise ValueError(f"not a scale-bar label: {label!r}")
    return float(m.group(1)) * UNIT_NM[m.group(2)]


def read_databar(image_path) -> dict:
    full = np.asarray(Image.open(image_path).convert("L"))
    bar = full[-DATABAR_ROWS:] > 128
    info, label = read_text(bar)
    instrument, kv, wd, mag, detector = info.split(" ")
    ticks = read_tick_centers(bar)
    if len(ticks) != 11:
        raise ValueError(f"{image_path}: expected 11 scale-bar ticks, found {len(ticks)}")
    magnification = parse_magnification(mag)
    tick_spacing = (ticks[-1] - ticks[0]) / 10
    scale_nm = parse_length_nm(label)
    return {
        "info_text": info,
        "instrument": instrument,
        "kv": float(kv.removesuffix("kV")),
        "wd_mm": float(wd.removesuffix("mm")),
        "magnification": magnification,
        "detector": detector,
        "scale_label": label,
        "scale_bar_px": ticks[-1] - ticks[0],
        "nm_per_px": NM_PER_PX_AT_X1 / magnification,
        "nm_per_px_scalebar": scale_nm / (10 * tick_spacing),
    }


def load_metadata() -> dict[str, dict]:
    """data/metadata.csv keyed by sample name (values as strings)."""
    with open(PROJECT_ROOT / "data" / "metadata.csv", newline="") as f:
        return {row["name"]: row for row in csv.DictReader(f)}


def main():
    rows = []
    for s in list_samples(drop_duplicates=False):
        meta = read_databar(s["image"])
        meta["agreement_pct"] = 100 * (meta["nm_per_px_scalebar"] / meta["nm_per_px"] - 1)
        rows.append({"name": s["name"], "series": s["series"], **meta})
    out = PROJECT_ROOT / "data" / "metadata.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    agreement = np.array([r["agreement_pct"] for r in rows])
    print(f"wrote {len(rows)} rows to {out}")
    print(f"scale bar vs magnification: max |difference| {np.abs(agreement).max():.2f}%")


if __name__ == "__main__":
    main()
