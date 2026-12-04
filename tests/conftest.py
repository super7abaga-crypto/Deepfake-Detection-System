"""Shared fixtures for the Deepfake Detection System test suite.

Nothing here downloads pretrained weights. The API and service tests build their
own throw-away images and clips, so the suite runs offline on CPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_COLOURS = {
    "RGB": (200, 120, 40),
    "RGBA": (200, 120, 40, 255),
    "LA": (128, 255),
    "CMYK": (0, 128, 128, 0),
    "L": 128,
    "1": 1,
    "I": 128,
    "F": 128.0,
    "P": 128,
}


def make_image(width=400, height=200, colour=None, mode="RGB") -> Image.Image:
    if colour is None:
        colour = _COLOURS.get(mode, _COLOURS["RGB"])
    return Image.new(mode, (width, height), colour)


@pytest.fixture()
def image_path(tmp_path):
    """A square PNG on disk."""
    path = tmp_path / "square.png"
    make_image(width=300, height=300).save(path)
    return path


@pytest.fixture()
def wide_image_path(tmp_path):
    """A 400x200 PNG, so letterboxing is observable."""
    path = tmp_path / "wide.png"
    make_image(width=400, height=200).save(path)
    return path


@pytest.fixture()
def tall_image_path(tmp_path):
    path = tmp_path / "tall.png"
    make_image(width=100, height=400).save(path)
    return path


@pytest.fixture()
def split_dataset_dir(tmp_path):
    """A tiny on-disk dataset laid out as dataset/splits/<split>/<class>/*.png."""
    root = tmp_path / "dataset"
    for split in ("train", "validation", "test"):
        for class_name in ("real", "fake"):
            folder = root / split / class_name
            folder.mkdir(parents=True)
            for index in range(3):
                make_image(width=32, height=32).save(folder / f"{class_name}_{index}.png")
    return root


@pytest.fixture()
def video_writer(tmp_path):
    """Write a short synthetic clip with OpenCV so no external codec is needed."""
    import cv2

    def _write(path=None, frames=30, fps=10.0, size=(64, 48)):
        path = Path(path) if path else tmp_path / "clip.avi"
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size
        )
        assert writer.isOpened(), "OpenCV could not open a video writer"
        for index in range(frames):
            frame = np.full((size[1], size[0], 3), (index * 7) % 255, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        return path

    return _write
