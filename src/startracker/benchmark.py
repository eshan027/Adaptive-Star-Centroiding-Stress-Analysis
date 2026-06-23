from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .centroid import run_algorithm
from .utils import ensure_dir, load_image


def get_enabled_algorithms(cfg):
    algorithms = cfg.get("algorithms", ["cog", "weighted", "gaussian_fit", "iterative"])
    if isinstance(algorithms, dict):
        return list(algorithms.get("enabled", ["cog", "weighted", "gaussian_fit", "iterative"]))
    return list(algorithms)


def _selective_gaussian_mask(image_features):
    if image_features is None or image_features.empty:
        return {}
    snr_threshold = image_features["estimated_snr"].quantile(0.60)
    sharp_threshold = image_features["variance_of_laplacian"].quantile(0.60)
    hot_threshold = image_features["hot_pixel_count"].quantile(0.55)
    compact_threshold = image_features["blob_size"].quantile(0.60)
    eligible = (
        (image_features["estimated_snr"] >= snr_threshold)
        & (image_features["variance_of_laplacian"] >= sharp_threshold)
        & (image_features["hot_pixel_count"] <= hot_threshold)
        & (image_features["blob_size"] <= compact_threshold)
    )
    return dict(zip(image_features["noisy_id"], eligible))


def run_benchmark(out_dir, cfg, noisy_metadata, algorithms=None, selective_gaussian=False, image_features=None):
    results_dir = Path(out_dir) / "results"
    ensure_dir(results_dir)
    if algorithms is None:
        algorithms = get_enabled_algorithms(cfg)
    gaussian_eligible = _selective_gaussian_mask(image_features) if selective_gaussian else {}
    rows = []

    for _, row in noisy_metadata.iterrows():
        image = load_image(row["noisy_path"])
        for algorithm in algorithms:
            if algorithm == "gaussian_fit" and selective_gaussian and not gaussian_eligible.get(row["noisy_id"], False):
                rows.append(
                    {
                        "noisy_id": row["noisy_id"],
                        "image_id": row["image_id"],
                        "noise_type": row["noise_type"],
                        "noise_level": row["noise_level"],
                        "algorithm": algorithm,
                        "pred_x": np.nan,
                        "pred_y": np.nan,
                        "true_x": row["true_x"],
                        "true_y": row["true_y"],
                        "centroid_error": np.nan,
                        "execution_time_s": 0.0,
                        "skipped": True,
                        "skip_reason": "selective_gaussian_filter",
                    }
                )
                continue
            pred_x, pred_y, elapsed = run_algorithm(algorithm, image)
            error = float(np.hypot(pred_x - row["true_x"], pred_y - row["true_y"]))
            rows.append(
                {
                    "noisy_id": row["noisy_id"],
                    "image_id": row["image_id"],
                    "noise_type": row["noise_type"],
                    "noise_level": row["noise_level"],
                    "algorithm": algorithm,
                    "pred_x": pred_x,
                    "pred_y": pred_y,
                    "true_x": row["true_x"],
                    "true_y": row["true_y"],
                    "centroid_error": error,
                    "execution_time_s": elapsed,
                    "skipped": False,
                    "skip_reason": "",
                }
            )

    benchmark = pd.DataFrame(rows)
    benchmark.to_csv(results_dir / "benchmark.csv", index=False)
    benchmark.to_csv(results_dir / "benchmark_results.csv", index=False)
    if "skipped" in benchmark.columns:
        skip_summary = (
            benchmark.groupby("algorithm")
            .agg(
                total_rows=("noisy_id", "count"),
                completed_runs=("centroid_error", lambda value: int(value.notna().sum())),
                skipped_runs=("skipped", lambda value: int(value.fillna(False).sum())),
            )
            .reset_index()
        )
        skip_summary["completed_fraction"] = skip_summary["completed_runs"] / skip_summary["total_rows"].clip(lower=1)
        skip_summary.to_csv(results_dir / "benchmark_skip_summary.csv", index=False)
    return benchmark


def algorithm_runtime_summary(benchmark):
    benchmark = benchmark[benchmark["centroid_error"].notna()]
    return (
        benchmark.groupby("algorithm")["execution_time_s"]
        .agg(
            runs="count",
            average_runtime_s="mean",
            median_runtime_s="median",
            maximum_runtime_s="max",
        )
        .reset_index()
        .sort_values("average_runtime_s")
    )


def best_algorithm_table(benchmark):
    benchmark = benchmark[benchmark["centroid_error"].notna()]
    idx = benchmark.groupby("noisy_id")["centroid_error"].idxmin()
    return benchmark.loc[idx, ["noisy_id", "algorithm", "centroid_error"]].rename(
        columns={"algorithm": "best_algorithm", "centroid_error": "best_error"}
    )


def pairwise_algorithm_win_rates(benchmark, tolerance=1e-6):
    benchmark = benchmark[benchmark["centroid_error"].notna()]
    pivot = benchmark.pivot_table(index="noisy_id", columns="algorithm", values="centroid_error")
    algorithms = list(pivot.columns)
    rows = []
    for algorithm_a in algorithms:
        for algorithm_b in algorithms:
            if algorithm_a == algorithm_b:
                continue
            diff = pivot[algorithm_a] - pivot[algorithm_b]
            valid = diff.dropna()
            if valid.empty:
                continue
            rows.append(
                {
                    "algorithm_a": algorithm_a,
                    "algorithm_b": algorithm_b,
                    "a_win_rate": float((valid < -tolerance).mean()),
                    "b_win_rate": float((valid > tolerance).mean()),
                    "tie_rate": float((np.abs(valid) <= tolerance).mean()),
                    "mean_error_delta_a_minus_b": float(valid.mean()),
                    "sample_count": int(valid.shape[0]),
                }
            )
    return pd.DataFrame(rows)


def per_noise_type_ranking(benchmark):
    benchmark = benchmark[benchmark["centroid_error"].notna()]
    grouped = (
        benchmark.groupby(["noise_type", "algorithm"])
        .agg(
            mean_error=("centroid_error", "mean"),
            median_error=("centroid_error", "median"),
            max_error=("centroid_error", "max"),
            mean_runtime_s=("execution_time_s", "mean"),
        )
        .reset_index()
    )
    grouped["error_rank"] = grouped.groupby("noise_type")["mean_error"].rank(method="dense")
    grouped["runtime_rank"] = grouped.groupby("noise_type")["mean_runtime_s"].rank(method="dense")
    return grouped.sort_values(["noise_type", "error_rank", "runtime_rank"])


def oracle_performance_gap(benchmark):
    benchmark = benchmark[benchmark["centroid_error"].notna()]
    oracle_idx = benchmark.groupby("noisy_id")["centroid_error"].idxmin()
    oracle = benchmark.loc[oracle_idx, ["noisy_id", "centroid_error", "execution_time_s"]].rename(
        columns={"centroid_error": "oracle_error", "execution_time_s": "oracle_runtime_s"}
    )
    rows = [
        {
            "method": "oracle",
            "average_error": oracle["oracle_error"].mean(),
            "average_runtime_s": oracle["oracle_runtime_s"].mean(),
            "error_gap_vs_oracle": 0.0,
            "runtime_gap_vs_oracle_s": 0.0,
        }
    ]
    oracle_error = float(oracle["oracle_error"].mean())
    oracle_runtime = float(oracle["oracle_runtime_s"].mean())
    for algorithm in sorted(benchmark["algorithm"].unique()):
        sub = benchmark[benchmark["algorithm"] == algorithm]
        avg_error = float(sub["centroid_error"].mean())
        avg_runtime = float(sub["execution_time_s"].mean())
        rows.append(
            {
                "method": "static_{}".format(algorithm),
                "average_error": avg_error,
                "average_runtime_s": avg_runtime,
                "error_gap_vs_oracle": avg_error - oracle_error,
                "runtime_gap_vs_oracle_s": avg_runtime - oracle_runtime,
            }
        )
    return pd.DataFrame(rows)


def save_benchmark_analysis(out_dir, benchmark):
    results_dir = Path(out_dir) / "results"
    ensure_dir(results_dir)
    pairwise = pairwise_algorithm_win_rates(benchmark)
    ranking = per_noise_type_ranking(benchmark)
    oracle_gap = oracle_performance_gap(benchmark)
    pairwise.to_csv(results_dir / "pairwise_algorithm_win_rates.csv", index=False)
    ranking.to_csv(results_dir / "per_noise_type_algorithm_ranking.csv", index=False)
    oracle_gap.to_csv(results_dir / "oracle_performance_gap.csv", index=False)
    return pairwise, ranking, oracle_gap
