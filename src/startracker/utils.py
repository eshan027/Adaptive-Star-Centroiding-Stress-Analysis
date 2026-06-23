from __future__ import annotations

import json
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def save_image(path, image):
    path = Path(path)
    ensure_dir(path.parent)
    arr = np.clip(image, 0.0, 1.0)
    mpimg.imsave(path, arr, cmap="gray", vmin=0.0, vmax=1.0)


def load_image(path):
    arr = mpimg.imread(path).astype(np.float64)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return np.clip(arr, 0.0, 1.0)


def write_json(path, data):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
