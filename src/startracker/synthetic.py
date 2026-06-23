from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import ensure_dir, save_image


def gaussian_star(size, x0, y0, brightness, sigma_x, sigma_y, angle, background):
    yy, xx = np.mgrid[0:size, 0:size]
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    x = xx - x0
    y = yy - y0
    x_rot = x * cos_a + y * sin_a
    y_rot = -x * sin_a + y * cos_a
    star = brightness * np.exp(-((x_rot ** 2) / (2.0 * sigma_x ** 2) + (y_rot ** 2) / (2.0 * sigma_y ** 2)))
    return np.clip(background + star, 0.0, 1.0)


def generate_star_dataset(out_dir, cfg):
    rng = np.random.default_rng(cfg["seed"])
    base_dir = Path(out_dir) / "base"
    image_dir = base_dir / "images"
    ensure_dir(image_dir)

    size = int(cfg["image_size"])
    n = int(cfg["num_images"])
    g = cfg["generator"]
    rows = []

    for i in range(n):
        margin = float(g.get("margin", 8))
        true_x = rng.uniform(margin, size - margin)
        true_y = rng.uniform(margin, size - margin)
        if rng.random() < g.get("faint_star_probability", 0.0):
            brightness = rng.uniform(g.get("faint_brightness_min", g["min_brightness"]), g.get("faint_brightness_max", 0.35))
            star_class = "faint"
        else:
            brightness = rng.uniform(g["min_brightness"], g["max_brightness"])
            star_class = "nominal"
        sigma_major = rng.uniform(g["sigma_min"], g["sigma_max"])
        ellipticity = rng.uniform(1.0, g.get("ellipticity_max", 1.0))
        sigma_minor = max(g["sigma_min"], sigma_major / ellipticity)
        if rng.random() < 0.5:
            sigma_x, sigma_y = sigma_major, sigma_minor
        else:
            sigma_x, sigma_y = sigma_minor, sigma_major
        psf_angle = rng.uniform(0.0, np.pi)
        background = rng.uniform(g["background_min"], g["background_max"])

        image = gaussian_star(size, true_x, true_y, brightness, sigma_x, sigma_y, psf_angle, background)
        image_id = "star_{:05d}".format(i)
        image_path = image_dir / "{}.png".format(image_id)
        save_image(image_path, image)
        rows.append(
            {
                "image_id": image_id,
                "image_path": str(image_path),
                "true_x": true_x,
                "true_y": true_y,
                "brightness": brightness,
                "sigma_x": sigma_x,
                "sigma_y": sigma_y,
                "psf_angle": psf_angle,
                "star_class": star_class,
                "background": background,
            }
        )

    gt = pd.DataFrame(rows)
    gt.to_csv(base_dir / "ground_truth.csv", index=False)
    return gt
