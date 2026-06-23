from __future__ import annotations

import time

import numpy as np
from scipy.optimize import curve_fit


def _roi_around_peak(image, radius=7):
    h, w = image.shape
    y_peak, x_peak = np.unravel_index(np.argmax(image), image.shape)
    y0 = max(0, y_peak - radius)
    y1 = min(h, y_peak + radius + 1)
    x0 = max(0, x_peak - radius)
    x1 = min(w, x_peak + radius + 1)
    return image[y0:y1, x0:x1], x0, y0


def _background_subtract(roi):
    bg = np.percentile(roi, 20)
    weights = roi.astype(np.float64) - bg
    weights[weights < 0] = 0.0
    return weights


def _centroid_from_weights(weights, x_offset=0.0, y_offset=0.0):
    total = weights.sum()
    if total <= 0:
        y, x = np.unravel_index(np.argmax(weights), weights.shape)
        return x + x_offset, y + y_offset
    yy, xx = np.indices(weights.shape)
    cx = (xx * weights).sum() / total + x_offset
    cy = (yy * weights).sum() / total + y_offset
    return float(cx), float(cy)


def center_of_gravity(image):
    roi, x0, y0 = _roi_around_peak(image, radius=11)
    weights = _background_subtract(roi)
    return _centroid_from_weights(weights, x0, y0)


def weighted_centroid(image):
    roi, x0, y0 = _roi_around_peak(image, radius=6)
    weights = _background_subtract(roi)
    weights = weights ** 2
    return _centroid_from_weights(weights, x0, y0)


def _gaussian_2d(coords, amp, x0, y0, sigma_x, sigma_y, offset):
    x, y = coords
    sigma_x = np.maximum(sigma_x, 0.25)
    sigma_y = np.maximum(sigma_y, 0.25)
    g = offset + amp * np.exp(-(((x - x0) ** 2) / (2 * sigma_x ** 2) + ((y - y0) ** 2) / (2 * sigma_y ** 2)))
    return g.ravel()


def gaussian_fit_centroid(image):
    roi, xoff, yoff = _roi_around_peak(image, radius=6)
    yy, xx = np.indices(roi.shape)
    initial_x, initial_y = _centroid_from_weights(_background_subtract(roi))
    p0 = [float(roi.max() - np.median(roi)), initial_x, initial_y, 1.5, 1.5, float(np.median(roi))]
    lower = [0.0, 0.0, 0.0, 0.3, 0.3, 0.0]
    upper = [2.0, roi.shape[1] - 1, roi.shape[0] - 1, 6.0, 6.0, 1.0]
    try:
        popt, _ = curve_fit(
            _gaussian_2d,
            (xx, yy),
            roi.ravel(),
            p0=p0,
            bounds=(lower, upper),
            maxfev=300,
        )
        return float(popt[1] + xoff), float(popt[2] + yoff)
    except Exception:
        cx, cy = center_of_gravity(image)
        return cx, cy


def iterative_refinement(image, iterations=4):
    cx, cy = center_of_gravity(image)
    for _ in range(iterations):
        h, w = image.shape
        radius = 5
        x0 = max(0, int(round(cx)) - radius)
        x1 = min(w, int(round(cx)) + radius + 1)
        y0 = max(0, int(round(cy)) - radius)
        y1 = min(h, int(round(cy)) + radius + 1)
        roi = image[y0:y1, x0:x1]
        weights = _background_subtract(roi)
        yy, xx = np.indices(roi.shape)
        distance2 = (xx + x0 - cx) ** 2 + (yy + y0 - cy) ** 2
        weights = weights * np.exp(-distance2 / (2 * 3.0 ** 2))
        cx, cy = _centroid_from_weights(weights, x0, y0)
    return cx, cy


ALGORITHMS = {
    "cog": center_of_gravity,
    "weighted": weighted_centroid,
    "gaussian_fit": gaussian_fit_centroid,
    "iterative": iterative_refinement,
}


def run_algorithm(name, image):
    start = time.perf_counter()
    x, y = ALGORITHMS[name](image)
    elapsed = time.perf_counter() - start
    return x, y, elapsed
