from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from .benchmark import best_algorithm_table
from .utils import load_image


def extract_image_features(image):
    image = image.astype(np.float64)
    mean = float(np.mean(image))
    variance = float(np.var(image))
    background = float(np.percentile(image, 20))
    noise_std = float(np.std(image[image <= np.percentile(image, 50)]))
    peak = float(np.max(image))
    min_intensity = float(np.min(image))
    star_brightness = peak - background
    snr = star_brightness / (noise_std + 1e-9)
    hot_pixel_count = int(np.sum(image > max(0.90, background + 5 * (noise_std + 1e-9))))
    saturated_pixel_count = int(np.sum(image >= 0.995))

    threshold = background + 0.30 * max(star_brightness, 1e-9)
    labels, count = ndimage.label(image > threshold)
    component_areas = ndimage.sum(np.ones_like(image), labels, index=np.arange(1, count + 1))
    component_areas = np.asarray(component_areas, dtype=np.float64)
    if count:
        peak_label = labels[np.unravel_index(np.argmax(image), image.shape)]
        blob_size = int(np.sum(labels == peak_label))
        largest_component_area = float(component_areas.max())
        mean_component_area = float(component_areas.mean())
        coords = np.column_stack(np.nonzero(labels == peak_label))
        if coords.shape[0] >= 3:
            cov = np.cov(coords, rowvar=False)
            eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
            major = float(np.sqrt(max(eigvals[0], 1e-12)))
            minor = float(np.sqrt(max(eigvals[-1], 1e-12)))
            blob_elongation_ratio = major / (minor + 1e-9)
            blob_eccentricity = float(np.sqrt(max(0.0, 1.0 - (minor ** 2) / (major ** 2 + 1e-9))))
        else:
            blob_elongation_ratio = 1.0
            blob_eccentricity = 0.0
    else:
        blob_size = 0
        largest_component_area = 0.0
        mean_component_area = 0.0
        blob_elongation_ratio = 1.0
        blob_eccentricity = 0.0

    y_peak, x_peak = np.unravel_index(np.argmax(image), image.shape)
    yy, xx = np.indices(image.shape)
    distance = np.hypot(xx - x_peak, yy - y_peak)
    background_mask = (distance >= 8) | (image <= np.percentile(image, 40))
    if np.any(background_mask):
        local_background_std = float(np.std(image[background_mask]))
    else:
        local_background_std = noise_std

    return {
        "mean_intensity": mean,
        "variance": variance,
        "estimated_snr": float(snr),
        "hot_pixel_count": hot_pixel_count,
        "blob_size": blob_size,
        "star_brightness": float(star_brightness),
        "background_noise": noise_std,
        "background_level": background,
        "variance_of_laplacian": float(np.var(ndimage.laplace(image))),
        "image_contrast": float(np.std(image) / (mean + 1e-9)),
        "bright_pixel_ratio": float(np.mean(image > threshold)),
        "connected_component_count": int(count),
        "mean_component_area": mean_component_area,
        "largest_component_area": largest_component_area,
        "blob_eccentricity": blob_eccentricity,
        "blob_elongation_ratio": float(blob_elongation_ratio),
        "local_background_std": local_background_std,
        "peak_to_background_ratio": float(peak / (background + 1e-9)),
        "dynamic_range": float(peak - min_intensity),
        "saturated_pixel_count": saturated_pixel_count,
    }


def build_image_feature_table(out_dir, noisy_metadata):
    rows = []
    for _, row in noisy_metadata.iterrows():
        image = load_image(row["noisy_path"])
        rec = {
            "noisy_id": row["noisy_id"],
            "image_id": row["image_id"],
            "noise_type": row["noise_type"],
            "noise_level": row["noise_level"],
            "true_x": row["true_x"],
            "true_y": row["true_y"],
        }
        rec.update(extract_image_features(image))
        rows.append(rec)

    features = pd.DataFrame(rows)
    features.to_csv("{}/results/image_features.csv".format(out_dir), index=False)
    return features


def build_feature_dataset(out_dir, noisy_metadata, benchmark, image_features=None):
    if image_features is None:
        image_features = build_image_feature_table(out_dir, noisy_metadata)
    best = best_algorithm_table(benchmark)
    features = image_features.merge(best, on="noisy_id", how="left")
    features.to_csv("{}/results/features.csv".format(out_dir), index=False)
    return features
