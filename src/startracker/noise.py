from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import convolve, gaussian_filter

from .utils import ensure_dir, load_image, save_image


def _star_position(row, image):
    h, w = image.shape
    x = float(row.get("true_x", w / 2.0))
    y = float(row.get("true_y", h / 2.0))
    return x, y


def _safe_set(image, yy, xx, value):
    h, w = image.shape
    valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    image[yy[valid], xx[valid]] = value


def _disk_offsets(radius):
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    mask = (xx ** 2 + yy ** 2) <= radius ** 2
    return yy[mask], xx[mask]


def _line_kernel(length, angle, width=1):
    length = max(3, int(length))
    if length % 2 == 0:
        length += 1
    radius = length // 2
    size = length + 2 * width + 2
    kernel = np.zeros((size, size), dtype=np.float64)
    center = size // 2
    steps = np.linspace(-radius, radius, length)
    dx = np.cos(angle)
    dy = np.sin(angle)
    for step in steps:
        cx = int(round(center + step * dx))
        cy = int(round(center + step * dy))
        yoff, xoff = _disk_offsets(width)
        yy = cy + yoff
        xx = cx + xoff
        valid = (yy >= 0) & (yy < size) & (xx >= 0) & (xx < size)
        kernel[yy[valid], xx[valid]] = 1.0
    total = kernel.sum()
    if total <= 0:
        kernel[center, center] = 1.0
        total = 1.0
    return kernel / total


def _add_gradient(image, level, rng):
    h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w]
    angle = rng.uniform(0, 2 * np.pi)
    ramp = np.cos(angle) * (xx / max(w - 1, 1) - 0.5) + np.sin(angle) * (yy / max(h - 1, 1) - 0.5)
    low_freq = gaussian_filter(rng.normal(0.0, 1.0, image.shape), sigma=max(3.0, 11.0 - 5.0 * level))
    low_freq = low_freq / (np.std(low_freq) + 1e-9)
    return image + (0.08 * level * ramp) + (0.025 * level * low_freq)


def add_gaussian_noise(image, level, rng, row=None):
    gradient = _add_gradient(image, level, rng)
    h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w]
    spatial_scale = 0.55 + 0.9 * (xx / max(w - 1, 1)) + 0.35 * np.sin(2 * np.pi * yy / max(h, 1))
    noise = rng.normal(0.0, 0.025 + 0.105 * level, image.shape) * spatial_scale
    shot = rng.normal(0.0, 0.018 * level, image.shape) * np.sqrt(np.clip(image, 0.0, 1.0))
    return np.clip(gradient + noise + shot, 0.0, 1.0)


def add_hot_pixels(image, level, rng, row=None):
    noisy = image.copy()
    h, w = image.shape
    x_star, y_star = _star_position(row or {}, image)
    cluster_count = max(1, int(round(1 + level * 5)))
    for i in range(cluster_count):
        near_star = rng.random() < (0.12 + 0.18 * level)
        if near_star:
            angle = rng.uniform(0, 2 * np.pi)
            distance = rng.uniform(2.0, 7.5 + 4.0 * level)
            cx = int(round(x_star + distance * np.cos(angle)))
            cy = int(round(y_star + distance * np.sin(angle)))
        else:
            cx = int(rng.integers(0, w))
            cy = int(rng.integers(0, h))
        radius = int(rng.integers(1, 2 + int(2 * level)))
        yoff, xoff = _disk_offsets(radius)
        yy = cy + yoff
        xx = cx + xoff
        value = rng.uniform(0.72, 1.0) if not near_star else rng.uniform(0.24, 0.48)
        _safe_set(noisy, yy, xx, value)

    # Add a broad one-sided contamination lobe near the star, which pulls COG more than squared weighting.
    angle = rng.uniform(0, 2 * np.pi)
    yy_grid, xx_grid = np.mgrid[0:h, 0:w]
    distance = rng.uniform(3.0, 6.5 + 2.5 * level)
    cx = x_star + distance * np.cos(angle)
    cy = y_star + distance * np.sin(angle)
    blob_sigma = 2.4 + 2.8 * level
    contaminant = np.exp(-(((xx_grid - cx) ** 2 + (yy_grid - cy) ** 2) / (2.0 * blob_sigma ** 2)))
    noisy += (0.10 + 0.18 * level) * contaminant
    return np.clip(noisy, 0.0, 1.0)


def add_dead_pixels(image, level, rng, row=None):
    noisy = image.copy()
    h, w = image.shape
    x_star, y_star = _star_position(row or {}, image)
    cluster_count = max(1, int(round(1 + level * 7)))
    for _ in range(cluster_count):
        near_star = rng.random() < (0.55 + 0.30 * level)
        if near_star:
            angle = rng.uniform(0, 2 * np.pi)
            distance = rng.uniform(0.0, 4.0 + 3.0 * level)
            cx = int(round(x_star + distance * np.cos(angle)))
            cy = int(round(y_star + distance * np.sin(angle)))
        else:
            cx = int(rng.integers(0, w))
            cy = int(rng.integers(0, h))
        radius = max(1, int(round(1 + level * 3)))
        yoff, xoff = _disk_offsets(radius)
        _safe_set(noisy, cy + yoff, cx + xoff, 0.0)

    # Truncate one side of the PSF so symmetric Gaussian assumptions become biased.
    angle = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    side = (xx - x_star) * np.cos(angle) + (yy - y_star) * np.sin(angle)
    distance = np.hypot(xx - x_star, yy - y_star)
    wedge = (side > rng.uniform(0.0, 1.5 + 2.5 * level)) & (distance < 3.5 + 4.0 * level)
    noisy[wedge] *= rng.uniform(0.0, 0.25)
    return np.clip(noisy, 0.0, 1.0)


def add_cosmic_rays(image, level, rng, row=None):
    noisy = image.copy()
    h, w = image.shape
    x_star, y_star = _star_position(row or {}, image)
    streak_count = max(1, int(round(1 + level * 4)))
    for i in range(streak_count):
        overlap_star = rng.random() < (0.35 + 0.45 * level)
        angle = rng.uniform(0, 2 * np.pi)
        length = int(round(rng.uniform(7, 18 + 34 * level)))
        width = 1 if rng.random() < 0.75 else 2
        if overlap_star:
            center_x = int(round(x_star + rng.normal(0.0, 3.0 + 2.0 * level)))
            center_y = int(round(y_star + rng.normal(0.0, 3.0 + 2.0 * level)))
        else:
            center_x = int(rng.integers(0, w))
            center_y = int(rng.integers(0, h))
        steps = np.linspace(-length / 2.0, length / 2.0, length)
        for step in steps:
            cx = int(round(center_x + step * np.cos(angle)))
            cy = int(round(center_y + step * np.sin(angle)))
            yoff, xoff = _disk_offsets(width)
            yy = cy + yoff
            xx = cx + xoff
            valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            intensity = rng.uniform(0.72, 1.0)
            noisy[yy[valid], xx[valid]] = np.maximum(noisy[yy[valid], xx[valid]], intensity)

    # A short saturated streak through the ROI creates multi-peak windows that can destabilize Gaussian fitting.
    if rng.random() < 0.25 + 0.5 * level:
        angle = rng.uniform(0, 2 * np.pi)
        length = int(round(5 + 12 * level))
        steps = np.linspace(-length / 2.0, length / 2.0, length)
        for step in steps:
            cx = int(round(x_star + step * np.cos(angle)))
            cy = int(round(y_star + step * np.sin(angle)))
            _safe_set(noisy, np.array([cy]), np.array([cx]), 1.0)
    return np.clip(noisy, 0.0, 1.0)


def add_motion_blur(image, level, rng, row=None):
    angle = rng.uniform(0.0, np.pi)
    length = int(round(5 + 30 * level))
    width = 1 if level < 0.7 else 2
    kernel = _line_kernel(length, angle, width=width)
    blurred = convolve(image, kernel, mode="nearest")
    h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w]
    x_star, y_star = _star_position(row or {}, image)
    # Add broad asymmetric low-intensity mass inside the centroid window.
    # COG integrates this mass; weighted centroid and Gaussian fitting stay closer to the bright core.
    trail = np.zeros_like(image)
    trail_length = int(round(4 + 15 * level))
    for step in range(1, trail_length + 1):
        tx = x_star + step * np.cos(angle)
        ty = y_star + step * np.sin(angle)
        cross = -np.sin(angle) * (xx - tx) + np.cos(angle) * (yy - ty)
        along = np.cos(angle) * (xx - tx) + np.sin(angle) * (yy - ty)
        trail += np.exp(-((along ** 2) / (2.0 * (1.2 + 1.8 * level) ** 2) + (cross ** 2) / (2.0 * (2.2 + 2.0 * level) ** 2)))
    trail = trail / (trail.max() + 1e-9)
    side = (xx - x_star) * np.cos(angle) + (yy - y_star) * np.sin(angle)
    cross = np.abs(-(xx - x_star) * np.sin(angle) + (yy - y_star) * np.cos(angle))
    local_pedestal = (side > 1.0) & (side < 8.0 + 4.0 * level) & (cross < 3.5 + 1.5 * level)
    pedestal = np.zeros_like(image)
    pedestal[local_pedestal] = 0.055 + 0.16 * level
    core_boost = image * (0.30 + 0.25 * (1.0 - level))
    return np.clip(0.62 * blurred + core_boost + (0.13 + 0.18 * level) * trail * max(float(image.max()), 0.15) + pedestal, 0.0, 1.0)


def add_gaussian_hot_pixels(image, level, rng, row=None):
    return add_hot_pixels(add_gaussian_noise(image, 0.65 * level, rng, row), level, rng, row)


def add_motion_blur_gaussian(image, level, rng, row=None):
    return add_gaussian_noise(add_motion_blur(image, level, rng, row), 0.55 * level, rng, row)


def add_cosmic_rays_gaussian(image, level, rng, row=None):
    return add_gaussian_noise(add_cosmic_rays(image, level, rng, row), 0.45 * level, rng, row)


NOISE_FUNCTIONS = {
    "gaussian": add_gaussian_noise,
    "hot_pixels": add_hot_pixels,
    "dead_pixels": add_dead_pixels,
    "cosmic_rays": add_cosmic_rays,
    "motion_blur": add_motion_blur,
    "gaussian_hot_pixels": add_gaussian_hot_pixels,
    "motion_blur_gaussian": add_motion_blur_gaussian,
    "cosmic_rays_gaussian": add_cosmic_rays_gaussian,
}


def _safe_noise_name(noise_type):
    return noise_type.replace("+", "_").replace(" ", "_")


def generate_noisy_dataset(out_dir, cfg, ground_truth):
    rng = np.random.default_rng(cfg["seed"] + 101)
    noisy_dir = Path(out_dir) / "noisy"
    image_dir = noisy_dir / "images"
    ensure_dir(image_dir)
    rows = []

    for _, row in ground_truth.iterrows():
        base_image = load_image(row["image_path"])
        for noise_type in cfg["noise_types"]:
            noise_fn = NOISE_FUNCTIONS[noise_type]
            for level in cfg["noise_levels"]:
                noisy = noise_fn(base_image, float(level), rng, row.to_dict())
                noisy_id = "{}__{}__{:.2f}".format(row["image_id"], _safe_noise_name(noise_type), float(level))
                image_path = image_dir / "{}.png".format(noisy_id)
                save_image(image_path, noisy)
                rec = row.to_dict()
                rec.update(
                    {
                        "noisy_id": noisy_id,
                        "noisy_path": str(image_path),
                        "noise_type": noise_type,
                        "noise_level": float(level),
                    }
                )
                rows.append(rec)

    meta = pd.DataFrame(rows)
    meta.to_csv(noisy_dir / "metadata.csv", index=False)
    return meta
