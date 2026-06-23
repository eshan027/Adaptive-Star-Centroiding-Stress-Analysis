from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import convolve, gaussian_filter

from startracker.centroid import run_algorithm
from startracker.synthetic import gaussian_star
from startracker.utils import ensure_dir, load_config


DEFAULT_OUT = Path("stress_results")
DEFAULT_ALGORITHMS = ["cog", "weighted", "iterative"]
OPTIONAL_ALGORITHMS = ["gaussian_fit"]


def enabled_algorithms(cfg: dict, fast_mode: bool) -> list[str]:
    if fast_mode:
        return DEFAULT_ALGORITHMS.copy()
    configured = cfg.get("algorithms", {}).get("enabled", DEFAULT_ALGORITHMS)
    algorithms = [alg for alg in configured if alg in DEFAULT_ALGORITHMS + OPTIONAL_ALGORITHMS]
    return algorithms or DEFAULT_ALGORITHMS.copy()


def setup_dirs(out_dir: Path) -> tuple[Path, Path, Path]:
    results = ensure_dir(out_dir / "results")
    stress = ensure_dir(results / "stress_tests")
    figures = ensure_dir(results / "paper_figures")
    return results, stress, figures


def make_base_star(
    size: int,
    x: float,
    y: float,
    brightness: float,
    background: float,
    sigma: float = 1.4,
    ellipticity: float = 0.0,
    angle: float = 0.0,
) -> np.ndarray:
    # The project generator uses normalized intensities. Stress-test inputs are specified
    # in detector-like counts, so convert to the 0-1 range used by the centroid code.
    sigma_x = sigma * (1.0 + ellipticity)
    sigma_y = max(0.25, sigma * (1.0 - 0.5 * ellipticity))
    return gaussian_star(
        size=size,
        x0=x,
        y0=y,
        brightness=brightness / 255.0,
        sigma_x=sigma_x,
        sigma_y=sigma_y,
        angle=angle,
        background=background / 255.0,
    )


def add_gaussian_counts(image: np.ndarray, sigma_counts: float, rng: np.random.Generator) -> np.ndarray:
    noisy = image + rng.normal(0.0, sigma_counts / 255.0, image.shape)
    return np.clip(noisy, 0.0, 1.0)


def line_offsets(length: int, angle: float) -> list[tuple[int, int]]:
    radius = max(1, int(round(length / 2)))
    offsets = []
    for step in np.linspace(-radius, radius, max(3, 2 * radius + 1)):
        dx = int(round(step * np.cos(angle)))
        dy = int(round(step * np.sin(angle)))
        offsets.append((dy, dx))
    return list(dict.fromkeys(offsets))


def add_controlled_artifact(
    image: np.ndarray,
    x: float,
    y: float,
    artifact_type: str,
    distance_sigma: float,
    intensity_counts: float,
    rng: np.random.Generator,
    sigma_ref: float = 1.5,
) -> tuple[np.ndarray, float]:
    noisy = image.copy()
    angle = rng.uniform(0.0, 2.0 * np.pi)
    distance_px = distance_sigma * sigma_ref
    cx = x + distance_px * np.cos(angle)
    cy = y + distance_px * np.sin(angle)
    h, w = image.shape
    value = np.clip(intensity_counts / 255.0, 0.0, 1.0)
    if artifact_type == "hot_pixel":
        ix = int(round(cx))
        iy = int(round(cy))
        if 0 <= ix < w and 0 <= iy < h:
            noisy[iy, ix] = max(noisy[iy, ix], value)
            if intensity_counts >= 500:
                for oy, ox in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    yy, xx = iy + oy, ix + ox
                    if 0 <= yy < h and 0 <= xx < w:
                        noisy[yy, xx] = max(noisy[yy, xx], 0.6 * value)
    else:
        length = int(np.clip(5 + intensity_counts / 80.0, 5, 18))
        for oy, ox in line_offsets(length, angle + rng.uniform(-0.4, 0.4)):
            yy = int(round(cy)) + oy
            xx = int(round(cx)) + ox
            if 0 <= yy < h and 0 <= xx < w:
                noisy[yy, xx] = max(noisy[yy, xx], value)
    return np.clip(noisy, 0.0, 1.0), angle


def add_simple_noise(image: np.ndarray, noise_type: str, rng: np.random.Generator, x: float, y: float) -> np.ndarray:
    if noise_type == "gaussian":
        return add_gaussian_counts(image, 18.0, rng)
    if noise_type == "hot_pixels":
        noisy = add_gaussian_counts(image, 7.0, rng)
        for _ in range(5):
            noisy, _ = add_controlled_artifact(noisy, x, y, "hot_pixel", rng.choice([0.5, 1, 2, 3]), 500, rng)
        return noisy
    if noise_type == "cosmic_rays":
        noisy = add_gaussian_counts(image, 7.0, rng)
        for _ in range(2):
            noisy, _ = add_controlled_artifact(noisy, x, y, "cosmic_ray", rng.choice([0, 1, 2, 3, 5]), 800, rng)
        return noisy
    if noise_type == "motion_blur":
        angle = rng.uniform(0.0, np.pi)
        length = 13
        kernel = np.zeros((length, length), dtype=float)
        center = length // 2
        for oy, ox in line_offsets(length, angle):
            yy = center + oy
            xx = center + ox
            if 0 <= yy < length and 0 <= xx < length:
                kernel[yy, xx] = 1.0
        kernel /= max(kernel.sum(), 1.0)
        return np.clip(convolve(image, kernel, mode="nearest"), 0.0, 1.0)
    return image.copy()


def apply_saturation_and_blooming(image: np.ndarray, saturation_level: float, blooming_length: int, rng: np.random.Generator) -> np.ndarray:
    saturation = saturation_level / 255.0
    clipped = np.minimum(image, saturation)
    if blooming_length <= 0:
        return np.clip(clipped, 0.0, 1.0)
    y_peak, x_peak = np.unravel_index(np.argmax(clipped), clipped.shape)
    angle = rng.choice([0.0, np.pi / 2.0])
    for oy, ox in line_offsets(blooming_length, angle):
        yy = y_peak + oy
        xx = x_peak + ox
        if 0 <= yy < clipped.shape[0] and 0 <= xx < clipped.shape[1]:
            clipped[yy, xx] = saturation
    return np.clip(clipped, 0.0, 1.0)


def estimate_snr(image: np.ndarray) -> float:
    bg = np.percentile(image, 20)
    noise = np.std(image[image <= np.percentile(image, 50)])
    return float((image.max() - bg) / max(noise, 1e-6))


def local_window_algorithm(name: str, image: np.ndarray, window_size: int) -> tuple[float, float]:
    h, w = image.shape
    yp, xp = np.unravel_index(np.argmax(image), image.shape)
    radius = max(1, window_size // 2)
    y0 = max(0, yp - radius)
    y1 = min(h, yp + radius + 1)
    x0 = max(0, xp - radius)
    x1 = min(w, xp + radius + 1)
    roi = image[y0:y1, x0:x1].astype(float)
    bg = np.percentile(roi, 20)
    weights = np.maximum(roi - bg, 0.0)
    if name == "weighted":
        weights = weights**2
    elif name == "iterative":
        weights = weights.copy()
        for _ in range(3):
            yy, xx = np.indices(weights.shape)
            total = weights.sum()
            if total <= 0:
                break
            cx = (xx * weights).sum() / total
            cy = (yy * weights).sum() / total
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            weights = np.maximum(roi - bg, 0.0) * np.exp(-d2 / (2.0 * max(1.5, window_size / 4.0) ** 2))
    total = weights.sum()
    if total <= 0:
        return float(xp), float(yp)
    yy, xx = np.indices(weights.shape)
    return float((xx * weights).sum() / total + x0), float((yy * weights).sum() / total + y0)


def run_centroid_set(
    image: np.ndarray,
    true_x: float,
    true_y: float,
    algorithms: list[str],
    window_size: int | None = None,
) -> list[dict]:
    rows = []
    for alg in algorithms:
        start = time.perf_counter()
        try:
            if window_size is not None and alg in {"cog", "weighted", "iterative"}:
                pred_x, pred_y = local_window_algorithm(alg, image, window_size)
                elapsed = time.perf_counter() - start
            else:
                pred_x, pred_y, elapsed = run_algorithm(alg, image)
            failed = False
        except Exception:
            pred_x, pred_y = np.nan, np.nan
            elapsed = time.perf_counter() - start
            failed = True
        error = float(np.hypot(pred_x - true_x, pred_y - true_y)) if np.isfinite(pred_x) and np.isfinite(pred_y) else np.inf
        rows.append(
            {
                "algorithm": alg,
                "pred_x": pred_x,
                "pred_y": pred_y,
                "centroid_error": error,
                "runtime_s": elapsed,
                "algorithm_failed": failed,
            }
        )
    return rows


def add_best_algorithm(rows: list[dict]) -> list[dict]:
    df = pd.DataFrame(rows)
    best = df.loc[df["centroid_error"].idxmin(), "algorithm"] if not df.empty else None
    for row in rows:
        row["best_algorithm"] = best
        row["is_best_algorithm"] = row["algorithm"] == best
        row["failure_gt_1px"] = row["centroid_error"] > 1.0
        row["failure_gt_5px"] = row["centroid_error"] > 5.0
        row["failure_gt_10px"] = row["centroid_error"] > 10.0
    return rows


def random_position(size: int, rng: np.random.Generator) -> tuple[float, float]:
    return float(rng.uniform(18, size - 18)), float(rng.uniform(18, size - 18))


def stress_snr(cfg: dict, algorithms: list[str], samples: int, rng: np.random.Generator) -> pd.DataFrame:
    print("Running SNR threshold stress test")
    size = int(cfg.get("image_size", 64))
    rows = []
    for brightness in [30, 50, 75, 100, 150, 250, 400]:
        for background in [5, 10, 20, 40]:
            for sigma_noise in [2, 5, 10, 20, 40]:
                for sample in range(samples):
                    x, y = random_position(size, rng)
                    image = make_base_star(size, x, y, brightness, background, sigma=1.4, angle=rng.uniform(0, np.pi))
                    image = add_gaussian_counts(image, sigma_noise, rng)
                    result_rows = run_centroid_set(image, x, y, algorithms)
                    for row in add_best_algorithm(result_rows):
                        row.update(
                            {
                                "stress_test": "snr",
                                "sample_id": sample,
                                "star_brightness": brightness,
                                "background_level": background,
                                "gaussian_noise_sigma": sigma_noise,
                                "estimated_snr": estimate_snr(image),
                                "true_x": x,
                                "true_y": y,
                            }
                        )
                        rows.append(row)
    return pd.DataFrame(rows)


def stress_artifact(cfg: dict, algorithms: list[str], samples: int, rng: np.random.Generator) -> pd.DataFrame:
    print("Running artifact proximity stress test")
    size = int(cfg.get("image_size", 64))
    rows = []
    for artifact_type in ["hot_pixel", "cosmic_ray"]:
        for distance_sigma in [0, 0.5, 1, 2, 3, 5]:
            for intensity in [100, 200, 500, 1000]:
                for sample in range(samples):
                    x, y = random_position(size, rng)
                    image = make_base_star(size, x, y, 180, 12, sigma=1.5, angle=rng.uniform(0, np.pi))
                    image, artifact_angle = add_controlled_artifact(image, x, y, artifact_type, distance_sigma, intensity, rng)
                    result_rows = run_centroid_set(image, x, y, algorithms)
                    for row in add_best_algorithm(result_rows):
                        bias_angle = float(np.arctan2(row["pred_y"] - y, row["pred_x"] - x)) if np.isfinite(row["pred_x"]) else np.nan
                        row.update(
                            {
                                "stress_test": "artifact",
                                "sample_id": sample,
                                "artifact_type": artifact_type,
                                "artifact_distance_sigma": distance_sigma,
                                "artifact_intensity": intensity,
                                "artifact_angle": artifact_angle,
                                "bias_direction_rad": bias_angle,
                                "true_x": x,
                                "true_y": y,
                            }
                        )
                        rows.append(row)
    return pd.DataFrame(rows)


def stress_window(cfg: dict, algorithms: list[str], samples: int, rng: np.random.Generator) -> pd.DataFrame:
    print("Running centroid window-size stress test")
    size = int(cfg.get("image_size", 64))
    rows = []
    for window_size in [3, 5, 7, 9, 11, 15, 21]:
        for noise_type in ["gaussian", "hot_pixels", "cosmic_rays", "motion_blur"]:
            for sample in range(samples):
                x, y = random_position(size, rng)
                image = make_base_star(size, x, y, 180, 12, sigma=1.4, angle=rng.uniform(0, np.pi))
                image = add_simple_noise(image, noise_type, rng, x, y)
                result_rows = run_centroid_set(image, x, y, algorithms, window_size=window_size)
                for row in add_best_algorithm(result_rows):
                    row.update(
                        {
                            "stress_test": "window",
                            "sample_id": sample,
                            "window_size": window_size,
                            "noise_type": noise_type,
                            "error_runtime_product": row["centroid_error"] * row["runtime_s"] * 1000.0,
                            "true_x": x,
                            "true_y": y,
                        }
                    )
                    rows.append(row)
    return pd.DataFrame(rows)


def stress_psf(cfg: dict, algorithms: list[str], samples: int, rng: np.random.Generator) -> pd.DataFrame:
    print("Running PSF mismatch stress test")
    size = int(cfg.get("image_size", 64))
    rows = []
    for psf_sigma in [0.7, 1.0, 1.5, 2.0, 3.0]:
        for ellipticity in [0.0, 0.2, 0.4, 0.6]:
            for sample in range(samples):
                x, y = random_position(size, rng)
                image = make_base_star(size, x, y, 180, 12, sigma=psf_sigma, ellipticity=ellipticity, angle=rng.uniform(0, np.pi))
                image = add_gaussian_counts(image, 5.0, rng)
                result_rows = run_centroid_set(image, x, y, algorithms)
                for row in add_best_algorithm(result_rows):
                    row.update(
                        {
                            "stress_test": "psf",
                            "sample_id": sample,
                            "psf_sigma": psf_sigma,
                            "ellipticity": ellipticity,
                            "gaussian_fit_available": "gaussian_fit" in algorithms,
                            "true_x": x,
                            "true_y": y,
                        }
                    )
                    rows.append(row)
    return pd.DataFrame(rows)


def stress_saturation(cfg: dict, algorithms: list[str], samples: int, rng: np.random.Generator) -> pd.DataFrame:
    print("Running saturation and blooming stress test")
    size = int(cfg.get("image_size", 64))
    rows = []
    for saturation_level in [255, 200, 150, 100]:
        for blooming_length in [0, 2, 4, 8, 12]:
            for sample in range(samples):
                x, y = random_position(size, rng)
                image = make_base_star(size, x, y, 500, 10, sigma=1.4, angle=rng.uniform(0, np.pi))
                image = apply_saturation_and_blooming(image, saturation_level, blooming_length, rng)
                result_rows = run_centroid_set(image, x, y, algorithms)
                for row in add_best_algorithm(result_rows):
                    row.update(
                        {
                            "stress_test": "saturation",
                            "sample_id": sample,
                            "saturation_level": saturation_level,
                            "blooming_length": blooming_length,
                            "gaussian_fit_available": "gaussian_fit" in algorithms,
                            "true_x": x,
                            "true_y": y,
                        }
                    )
                    rows.append(row)
    return pd.DataFrame(rows)


def mean_by(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    return (
        df.groupby(group_cols + ["algorithm"])
        .agg(
            mean_error=("centroid_error", "mean"),
            median_error=("centroid_error", "median"),
            failure_rate_gt_1px=("failure_gt_1px", "mean"),
            failure_rate_gt_5px=("failure_gt_5px", "mean"),
            failure_rate_gt_10px=("failure_gt_10px", "mean"),
            mean_runtime_ms=("runtime_s", lambda x: x.mean() * 1000.0),
        )
        .reset_index()
    )


def best_by_condition(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    summary = mean_by(df, group_cols)
    idx = summary.groupby(group_cols)["mean_error"].idxmin()
    return summary.loc[idx, group_cols + ["algorithm", "mean_error"]].rename(columns={"algorithm": "best_algorithm"})


def save_heatmap(data: pd.DataFrame, index: str, columns: str, values: str, path: Path, title: str, xlabel: str, ylabel: str) -> None:
    pivot = data.pivot_table(index=index, columns=columns, values=values, aggfunc="mean")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=values.replace("_", " "))
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_best_algorithm_map(best: pd.DataFrame, x_col: str, y_col: str, path: Path, title: str) -> None:
    methods = sorted(best["best_algorithm"].dropna().unique())
    mapping = {method: i for i, method in enumerate(methods)}
    pivot = best.pivot_table(index=y_col, columns=x_col, values="best_algorithm", aggfunc="first").replace(mapping)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(pivot.values.astype(float), aspect="auto", cmap="tab10", vmin=-0.5, vmax=max(len(methods) - 0.5, 0.5))
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, ticks=list(mapping.values()))
    cbar.ax.set_yticklabels(methods)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_snr(df: pd.DataFrame, figures: Path) -> None:
    grouped = mean_by(df, ["star_brightness", "background_level", "gaussian_noise_sigma"])
    best = best_by_condition(df, ["star_brightness", "background_level", "gaussian_noise_sigma"])
    best["condition_axis"] = best["background_level"].astype(str) + "/" + best["gaussian_noise_sigma"].astype(str)
    save_heatmap(grouped, "star_brightness", "gaussian_noise_sigma", "mean_error", figures / "snr_error_heatmap.png", "SNR Stress: Mean Centroid Error", "Noise sigma (counts)", "Star brightness (counts)")
    failure = grouped.groupby(["star_brightness", "gaussian_noise_sigma"])["failure_rate_gt_5px"].mean().reset_index()
    save_heatmap(failure, "star_brightness", "gaussian_noise_sigma", "failure_rate_gt_5px", figures / "snr_failure_threshold.png", "SNR Stress: Failure Rate > 5 px", "Noise sigma (counts)", "Star brightness (counts)")
    save_best_algorithm_map(best, "star_brightness", "condition_axis", figures / "snr_best_algorithm_map.png", "SNR Stress: Best Algorithm Map")


def plot_artifact(df: pd.DataFrame, figures: Path) -> None:
    summary = mean_by(df, ["artifact_type", "artifact_distance_sigma", "artifact_intensity"])
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for (artifact_type, algorithm), group in summary.groupby(["artifact_type", "algorithm"]):
        reduced = group.groupby("artifact_distance_sigma")["mean_error"].mean().reset_index()
        ax.plot(reduced["artifact_distance_sigma"], reduced["mean_error"], marker="o", label="{} / {}".format(artifact_type, algorithm))
    ax.set_xlabel("Artifact distance from centroid (sigma)")
    ax.set_ylabel("Mean centroid error (px)")
    ax.set_title("Artifact Proximity: Distance vs Error")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "artifact_distance_vs_error.png", dpi=220)
    plt.close(fig)
    best = best_by_condition(df, ["artifact_type", "artifact_distance_sigma", "artifact_intensity"])
    save_best_algorithm_map(best[best["artifact_type"] == "hot_pixel"], "artifact_distance_sigma", "artifact_intensity", figures / "artifact_proximity_best_algorithm.png", "Hot Pixel Proximity: Best Algorithm")
    failure = summary.groupby(["artifact_distance_sigma", "artifact_intensity"])["failure_rate_gt_5px"].mean().reset_index()
    save_heatmap(failure, "artifact_distance_sigma", "artifact_intensity", "failure_rate_gt_5px", figures / "artifact_failure_rate.png", "Artifact Proximity: Failure Rate > 5 px", "Distance (sigma)", "Intensity (counts)")


def plot_window(df: pd.DataFrame, figures: Path) -> None:
    summary = mean_by(df, ["window_size", "noise_type"])
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for algorithm, group in summary.groupby("algorithm"):
        reduced = group.groupby("window_size")["mean_error"].mean().reset_index()
        ax.plot(reduced["window_size"], reduced["mean_error"], marker="o", label=algorithm)
    ax.set_xlabel("Centroid window size (pixels)")
    ax.set_ylabel("Mean centroid error (px)")
    ax.set_title("Window Size Stress: Error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "window_size_vs_error.png", dpi=220)
    plt.close(fig)
    trade = summary.copy()
    trade["error_runtime_product"] = trade["mean_error"] * trade["mean_runtime_ms"]
    save_heatmap(trade, "window_size", "noise_type", "error_runtime_product", figures / "window_size_tradeoff.png", "Window Size Error/Runtime Trade-Off", "Window size", "Noise type")
    best = best_by_condition(df, ["window_size", "noise_type"])
    save_best_algorithm_map(best, "window_size", "noise_type", figures / "window_size_best_algorithm.png", "Window Size Stress: Best Algorithm")


def plot_psf(df: pd.DataFrame, figures: Path) -> None:
    summary = mean_by(df, ["psf_sigma", "ellipticity"])
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for algorithm, group in summary.groupby("algorithm"):
        reduced = group.groupby("psf_sigma")["mean_error"].mean().reset_index()
        ax.plot(reduced["psf_sigma"], reduced["mean_error"], marker="o", label=algorithm)
    ax.set_xlabel("PSF sigma (pixels)")
    ax.set_ylabel("Mean centroid error (px)")
    ax.set_title("PSF Mismatch: Error vs Width")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "psf_mismatch_vs_error.png", dpi=220)
    plt.close(fig)
    best = best_by_condition(df, ["psf_sigma", "ellipticity"])
    save_best_algorithm_map(best, "psf_sigma", "ellipticity", figures / "psf_mismatch_best_algorithm.png", "PSF Mismatch: Best Algorithm")
    gf = summary[summary["algorithm"] == "gaussian_fit"]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    if gf.empty:
        ax.text(0.5, 0.5, "gaussian_fit not enabled", ha="center", va="center", fontsize=14)
        ax.axis("off")
    else:
        for ellipticity, group in gf.groupby("ellipticity"):
            ax.plot(group["psf_sigma"], group["failure_rate_gt_1px"], marker="o", label="ellipticity={}".format(ellipticity))
        ax.set_xlabel("PSF sigma (pixels)")
        ax.set_ylabel("Gaussian Fit failure rate > 1 px")
        ax.set_title("Gaussian Fit Degradation Under PSF Mismatch")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "psf_mismatch_gaussian_degradation.png", dpi=220)
    plt.close(fig)


def plot_saturation(df: pd.DataFrame, figures: Path) -> None:
    summary = mean_by(df, ["saturation_level", "blooming_length"])
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for algorithm, group in summary.groupby("algorithm"):
        reduced = group.groupby("saturation_level")["mean_error"].mean().reset_index()
        ax.plot(reduced["saturation_level"], reduced["mean_error"], marker="o", label=algorithm)
    ax.invert_xaxis()
    ax.set_xlabel("Saturation level (counts)")
    ax.set_ylabel("Mean centroid error (px)")
    ax.set_title("Saturation Stress: Error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "saturation_vs_error.png", dpi=220)
    plt.close(fig)
    best = best_by_condition(df, ["saturation_level", "blooming_length"])
    save_best_algorithm_map(best, "saturation_level", "blooming_length", figures / "blooming_best_algorithm.png", "Saturation/Blooming: Best Algorithm")
    failure = summary.groupby(["saturation_level", "blooming_length"])["failure_rate_gt_1px"].mean().reset_index()
    save_heatmap(failure, "saturation_level", "blooming_length", "failure_rate_gt_1px", figures / "saturation_failure_rate.png", "Saturation/Blooming Failure Rate > 1 px", "Saturation level", "Blooming length")


def discover_candidates(all_results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    candidates = []
    for test_name, df in all_results.items():
        if df.empty:
            continue
        param_cols = [c for c in df.columns if c not in {"stress_test", "sample_id", "algorithm", "pred_x", "pred_y", "centroid_error", "runtime_s", "algorithm_failed", "best_algorithm", "is_best_algorithm", "failure_gt_1px", "failure_gt_5px", "failure_gt_10px", "true_x", "true_y", "estimated_snr", "bias_direction_rad", "artifact_angle", "error_runtime_product", "gaussian_fit_available"}]
        grouped = mean_by(df, param_cols)
        # Failure rate crossing 50% and algorithms with high regret-like error.
        for _, row in grouped.iterrows():
            condition = ", ".join("{}={}".format(c, row[c]) for c in param_cols)
            if row["failure_rate_gt_5px"] >= 0.5:
                candidates.append(
                    {
                        "stress_test": test_name,
                        "parameter_condition": condition,
                        "observation": "Failure rate > 5 px crosses 50%",
                        "algorithm_affected": row["algorithm"],
                        "severity": "high",
                        "possible_paper_relevance": "Identifies a catastrophic boundary region for centroid accuracy.",
                    }
                )
        best = best_by_condition(df, param_cols)
        if len(param_cols) >= 1:
            for param in param_cols:
                if pd.api.types.is_numeric_dtype(best[param]):
                    other = [c for c in param_cols if c != param]
                    for _, sub in best.sort_values(param).groupby(other, dropna=False):
                        prev = None
                        for _, row in sub.iterrows():
                            if prev is not None and row["best_algorithm"] != prev["best_algorithm"]:
                                condition = ", ".join("{}={}".format(c, row[c]) for c in param_cols)
                                candidates.append(
                                    {
                                        "stress_test": test_name,
                                        "parameter_condition": condition,
                                        "observation": "Best algorithm switches across adjacent {} values".format(param),
                                        "algorithm_affected": "{} -> {}".format(prev["best_algorithm"], row["best_algorithm"]),
                                        "severity": "medium",
                                        "possible_paper_relevance": "Shows an algorithm dominance boundary.",
                                    }
                                )
                            prev = row
        # Sudden error jumps >2x between adjacent numeric parameter levels.
        for alg, alg_group in grouped.groupby("algorithm"):
            for param in param_cols:
                if not pd.api.types.is_numeric_dtype(alg_group[param]):
                    continue
                other = [c for c in param_cols if c != param]
                for _, sub in alg_group.sort_values(param).groupby(other, dropna=False):
                    prev = None
                    for _, row in sub.iterrows():
                        if prev is not None and prev["mean_error"] > 1e-9 and row["mean_error"] / prev["mean_error"] > 2.0:
                            condition = ", ".join("{}={}".format(c, row[c]) for c in param_cols)
                            candidates.append(
                                {
                                    "stress_test": test_name,
                                    "parameter_condition": condition,
                                    "observation": "Mean error jumped by >2x across adjacent {} values".format(param),
                                    "algorithm_affected": alg,
                                    "severity": "high",
                                    "possible_paper_relevance": "Suggests a nonlinear failure boundary.",
                                }
                            )
                        prev = row
        if "gaussian_fit" in set(df["algorithm"]):
            summary = mean_by(df, param_cols)
            for _, row in summary[summary["algorithm"] == "gaussian_fit"].iterrows():
                same_condition = summary.copy()
                for c in param_cols:
                    same_condition = same_condition[same_condition[c] == row[c]]
                better = same_condition[same_condition["algorithm"] != "gaussian_fit"]
                if not better.empty and row["mean_runtime_ms"] > better["mean_runtime_ms"].min() and row["mean_error"] > better["mean_error"].min():
                    candidates.append(
                        {
                            "stress_test": test_name,
                            "parameter_condition": ", ".join("{}={}".format(c, row[c]) for c in param_cols),
                            "observation": "Gaussian Fit is slower and not more accurate",
                            "algorithm_affected": "gaussian_fit",
                            "severity": "medium",
                            "possible_paper_relevance": "Supports resource-constrained algorithm selection.",
                        }
                    )
    return pd.DataFrame(candidates).drop_duplicates() if candidates else pd.DataFrame(
        columns=["stress_test", "parameter_condition", "observation", "algorithm_affected", "severity", "possible_paper_relevance"]
    )


def write_summary(stress_dir: Path, all_results: dict[str, pd.DataFrame], discoveries: pd.DataFrame, algorithms: list[str]) -> None:
    lines = [
        "# Stress Test Summary",
        "",
        "Enabled algorithms: {}".format(", ".join(algorithms)),
        "",
    ]
    snr = all_results.get("snr", pd.DataFrame())
    if not snr.empty:
        snr_summary = mean_by(snr, ["star_brightness", "background_level", "gaussian_noise_sigma"])
        fail = snr_summary.groupby("star_brightness")["failure_rate_gt_5px"].mean().reset_index()
        threshold = fail[fail["failure_rate_gt_5px"] >= 0.5]
        lines.append("## Critical SNR Test")
        if threshold.empty:
            lines.append("- No global >50% failure boundary was observed when grouped by brightness alone.")
        else:
            lines.append("- Candidate critical brightness threshold: <= {} counts for >50% mean failure rate.".format(threshold["star_brightness"].min()))
    artifact = all_results.get("artifact", pd.DataFrame())
    if not artifact.empty:
        art_summary = mean_by(artifact, ["artifact_type", "artifact_distance_sigma", "artifact_intensity"])
        worst = art_summary.sort_values("mean_error", ascending=False).iloc[0]
        lines.extend(
            [
                "",
                "## Artifact Proximity Test",
                "- Maximum mean centroid bias occurred for `{}` at distance {} sigma and intensity {} counts; affected algorithm `{}` with {:.3f} px mean error.".format(
                    worst["artifact_type"], worst["artifact_distance_sigma"], worst["artifact_intensity"], worst["algorithm"], worst["mean_error"]
                ),
            ]
        )
    window = all_results.get("window", pd.DataFrame())
    if not window.empty:
        win_summary = mean_by(window, ["window_size", "noise_type"])
        win_summary["tradeoff"] = win_summary["mean_error"] * win_summary["mean_runtime_ms"]
        best = win_summary.sort_values("tradeoff").iloc[0]
        lines.extend(
            [
                "",
                "## Window Size Test",
                "- Best accuracy/runtime trade-off: window_size={} under `{}` using `{}`.".format(best["window_size"], best["noise_type"], best["algorithm"]),
            ]
        )
    psf = all_results.get("psf", pd.DataFrame())
    if not psf.empty:
        psf_best = best_by_condition(psf, ["psf_sigma", "ellipticity"])
        lines.extend(
            [
                "",
                "## PSF Mismatch Test",
                "- Algorithm dominance counts: {}.".format(psf_best["best_algorithm"].value_counts().to_dict()),
            ]
        )
        if "gaussian_fit" in set(psf["algorithm"]):
            gf = psf[psf["algorithm"] == "gaussian_fit"]
            lines.append("- Gaussian Fit mean error under PSF mismatch: {:.3f} px.".format(gf["centroid_error"].mean()))
    saturation = all_results.get("saturation", pd.DataFrame())
    if not saturation.empty:
        sat_summary = mean_by(saturation, ["saturation_level", "blooming_length"])
        worst = sat_summary.sort_values("failure_rate_gt_1px", ascending=False).iloc[0]
        lines.extend(
            [
                "",
                "## Saturation and Blooming Test",
                "- Strongest saturation/blooming boundary: saturation={} counts, blooming_length={}, algorithm={}, failure_rate_gt_1px={:.2f}.".format(
                    worst["saturation_level"], worst["blooming_length"], worst["algorithm"], worst["failure_rate_gt_1px"]
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Discovery Candidates",
            "- Total candidates: {}".format(len(discoveries)),
        ]
    )
    for _, row in discoveries.head(12).iterrows():
        lines.append("- `{}`: {} [{}]".format(row["stress_test"], row["observation"], row["algorithm_affected"]))
    lines.extend(
        [
            "",
            "## Paper Relevance",
            "- These stress tests are discovery-oriented and separate from the validated main benchmark.",
            "- Strong candidates are useful for a discussion section on nonlinear failure boundaries and algorithm switching.",
        ]
    )
    summary_text = "\n".join(lines)
    (stress_dir / "stress_test_summary.md").write_text(summary_text, encoding="utf-8")
    # Convenience copy at the stress-results root to match the requested folder sketch.
    root_summary = stress_dir.parent.parent / "stress_test_summary.md"
    root_summary.write_text(summary_text, encoding="utf-8")


def run_selected(args: argparse.Namespace) -> tuple[dict[str, pd.DataFrame], list[Path], float]:
    start = time.perf_counter()
    cfg = load_config(args.config)
    rng = np.random.default_rng(args.seed if args.seed is not None else int(cfg.get("seed", 42)))
    algorithms = enabled_algorithms(cfg, args.fast_mode)
    _, stress_dir, figures = setup_dirs(Path(args.out))
    tests = ["snr", "artifact", "window", "psf", "saturation"] if args.stress_test == "all" else [args.stress_test]
    all_results: dict[str, pd.DataFrame] = {}
    generated: list[Path] = []
    for test in tests:
        if test == "snr":
            df = stress_snr(cfg, algorithms, args.samples_per_condition, rng)
            path = stress_dir / "snr_threshold_results.csv"
            df.to_csv(path, index=False)
            plot_snr(df, figures)
            generated.extend([path, figures / "snr_error_heatmap.png", figures / "snr_failure_threshold.png", figures / "snr_best_algorithm_map.png"])
        elif test == "artifact":
            df = stress_artifact(cfg, algorithms, args.samples_per_condition, rng)
            path = stress_dir / "artifact_proximity_results.csv"
            df.to_csv(path, index=False)
            plot_artifact(df, figures)
            generated.extend([path, figures / "artifact_distance_vs_error.png", figures / "artifact_proximity_best_algorithm.png", figures / "artifact_failure_rate.png"])
        elif test == "window":
            df = stress_window(cfg, algorithms, args.samples_per_condition, rng)
            path = stress_dir / "window_size_results.csv"
            df.to_csv(path, index=False)
            plot_window(df, figures)
            generated.extend([path, figures / "window_size_vs_error.png", figures / "window_size_tradeoff.png", figures / "window_size_best_algorithm.png"])
        elif test == "psf":
            df = stress_psf(cfg, algorithms, args.samples_per_condition, rng)
            path = stress_dir / "psf_mismatch_results.csv"
            df.to_csv(path, index=False)
            plot_psf(df, figures)
            generated.extend([path, figures / "psf_mismatch_vs_error.png", figures / "psf_mismatch_best_algorithm.png", figures / "psf_mismatch_gaussian_degradation.png"])
        elif test == "saturation":
            df = stress_saturation(cfg, algorithms, args.samples_per_condition, rng)
            path = stress_dir / "saturation_results.csv"
            df.to_csv(path, index=False)
            plot_saturation(df, figures)
            generated.extend([path, figures / "saturation_vs_error.png", figures / "blooming_best_algorithm.png", figures / "saturation_failure_rate.png"])
        else:
            raise ValueError("Unsupported stress test: {}".format(test))
        all_results[test] = df
        print("Completed {} stress test: {} algorithm evaluations".format(test, len(df)))
    discoveries = discover_candidates(all_results)
    discovery_path = stress_dir / "discovery_candidates.csv"
    discoveries.to_csv(discovery_path, index=False)
    write_summary(stress_dir, all_results, discoveries, algorithms)
    generated.extend([discovery_path, stress_dir / "stress_test_summary.md", Path(args.out) / "stress_test_summary.md"])
    elapsed = time.perf_counter() - start
    print("Stress tests completed in {:.2f} seconds".format(elapsed))
    print("Generated files:")
    for path in generated:
        print("  {} {}".format(path, "OK" if path.exists() and path.stat().st_size > 0 else "MISSING"))
    return all_results, generated, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run separate controlled StarTrackerBench stress tests.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--stress-test", choices=["snr", "artifact", "window", "psf", "saturation", "all"], default="snr")
    parser.add_argument("--samples-per-condition", type=int, default=20)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fast-mode", action="store_true", default=True, help="Use cog, weighted, iterative only; enabled by default.")
    parser.add_argument("--no-fast-mode", dest="fast_mode", action="store_false", help="Use algorithms.enabled from config, including gaussian_fit if configured.")
    args = parser.parse_args()
    run_selected(args)
    print("\nExample commands:")
    print(r"python scripts/run_stress_tests.py --config config/default_config.yaml --out outputs/stress_results --stress-test snr --samples-per-condition 20")
    print(r"python scripts/run_stress_tests.py --config config/default_config.yaml --out outputs/stress_results --stress-test artifact --samples-per-condition 20")
    print(r"python scripts/run_stress_tests.py --config config/default_config.yaml --out outputs/stress_results --stress-test all --samples-per-condition 20")


if __name__ == "__main__":
    main()
