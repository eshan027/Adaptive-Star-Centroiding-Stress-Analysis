from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .benchmark import algorithm_runtime_summary, get_enabled_algorithms, run_benchmark, save_benchmark_analysis
from .features import build_feature_dataset, build_image_feature_table
from .ml_selector import run_selector_study
from .noise import generate_noisy_dataset
from .research_reports import generate_research_reports
from .synthetic import generate_star_dataset
from .utils import ensure_dir, load_config, write_json


DEFAULT_OUTPUT_DIR = "outputs"


def run_all(
    config_path,
    out_dir,
    num_images=None,
    quick_selector=False,
    reuse_benchmark=False,
    fast_mode=False,
    selective_gaussian=False,
    skip_plots=False,
    cv_folds=5,
    lambda_values=None,
    no_gaussian_fit=False,
    output_summary=True,
):
    cfg = load_config(config_path)
    if num_images is not None:
        cfg["num_images"] = int(num_images)
    if lambda_values is not None:
        cfg.setdefault("ml", {})
        cfg["ml"]["utility_lambdas"] = lambda_values
        if lambda_values:
            cfg["ml"]["primary_lambda"] = float(lambda_values[0] if 0.25 not in lambda_values else 0.25)
    if quick_selector:
        cfg.setdefault("ml", {})
        cfg["ml"]["quick_selector"] = True
        cfg["ml"]["utility_lambdas"] = [float(cfg["ml"].get("primary_lambda", 0.25))]
        cfg["ml"]["classifier_trees"] = int(cfg["ml"].get("quick_classifier_trees", 50))
        cfg["ml"]["regressor_trees"] = int(cfg["ml"].get("quick_regressor_trees", 60))
    if fast_mode:
        cfg["algorithms"] = {"enabled": ["cog", "weighted", "iterative"]}
    if no_gaussian_fit:
        enabled = [alg for alg in get_enabled_algorithms(cfg) if alg != "gaussian_fit"]
        cfg["algorithms"] = {"enabled": enabled}
    if selective_gaussian:
        enabled = get_enabled_algorithms(cfg)
        if "gaussian_fit" not in enabled:
            enabled.append("gaussian_fit")
        cfg["algorithms"] = {"enabled": enabled}
        cfg["selective_gaussian"] = True
    cfg["fast_mode"] = bool(fast_mode)
    cfg["skip_plots"] = bool(skip_plots)
    cfg["cv_folds"] = int(cv_folds)
    out_dir = Path(out_dir)
    ensure_dir(out_dir)
    ensure_dir(out_dir / "results" / "plots")
    write_json(out_dir / "run_config.json", cfg)

    print("Phase 1: generating synthetic stars")
    gt = generate_star_dataset(out_dir, cfg)

    print("Phase 2: injecting spaceborne noise")
    noisy = generate_noisy_dataset(out_dir, cfg, gt)

    print("Phases 3-4: running centroid benchmark")
    benchmark_path = out_dir / "results" / "benchmark_results.csv"
    metadata_path = out_dir / "results" / "benchmark_metadata.json"
    image_features = None
    metadata = benchmark_metadata(cfg)
    if reuse_benchmark and benchmark_path.exists() and metadata_path.exists() and benchmark_cache_matches(metadata_path, metadata):
        print("Benchmark cache reused: {}".format(benchmark_path))
        benchmark = pd.read_csv(benchmark_path)
    else:
        if reuse_benchmark and benchmark_path.exists():
            print("Benchmark cache metadata mismatch; recomputing Phase 3-4.")
        if selective_gaussian:
            print("Computing image features for selective gaussian_fit gating")
            image_features = build_image_feature_table(out_dir, noisy)
        benchmark = run_benchmark(
            out_dir,
            cfg,
            noisy,
            algorithms=get_enabled_algorithms(cfg),
            selective_gaussian=selective_gaussian,
            image_features=image_features,
        )
        write_json(metadata_path, metadata)
    print_phase3_timing(out_dir, benchmark)
    print_benchmark_analysis(out_dir, benchmark)

    print("Phase 5: extracting ML features")
    features = build_feature_dataset(out_dir, noisy, benchmark, image_features=image_features)

    print("Phase 6-7: training cost-aware selectors and comparing against static/oracle baselines")
    _, _, summary = run_selector_study(out_dir, cfg, features, benchmark)
    summary = generate_research_reports(
        out_dir,
        cfg,
        features,
        benchmark,
        cv_folds=cv_folds,
        lambda_value=float(cfg.get("ml", {}).get("primary_lambda", 0.25)),
        skip_plots=skip_plots,
    )

    if not skip_plots:
        make_plots(out_dir, benchmark)
    summarize(out_dir)
    return summary


def benchmark_metadata(cfg):
    relevant = {
        "num_base_images": int(cfg["num_images"]),
        "image_size": int(cfg["image_size"]),
        "enabled_algorithms": get_enabled_algorithms(cfg),
        "noise_types": list(cfg["noise_types"]),
        "noise_levels": [float(v) for v in cfg["noise_levels"]],
        "random_seed": int(cfg["seed"]),
        "fast_mode": bool(cfg.get("fast_mode", False)),
        "selective_gaussian": bool(cfg.get("selective_gaussian", False)),
    }
    digest = hashlib.sha256(json.dumps(relevant, sort_keys=True).encode("utf-8")).hexdigest()
    relevant["config_hash"] = digest
    return relevant


def benchmark_cache_matches(metadata_path, expected):
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            actual = json.load(f)
    except Exception:
        return False
    return actual.get("config_hash") == expected.get("config_hash")


def print_phase3_timing(out_dir, benchmark):
    timing = algorithm_runtime_summary(benchmark)
    timing_path = Path(out_dir) / "results" / "algorithm_runtime_summary.csv"
    timing.to_csv(timing_path, index=False)
    timing_report = timing.copy()
    timing_report["average_runtime_ms"] = timing_report["average_runtime_s"] * 1000.0
    timing_report["median_runtime_ms"] = timing_report["median_runtime_s"] * 1000.0
    timing_report["maximum_runtime_ms"] = timing_report["maximum_runtime_s"] * 1000.0
    timing_report.to_csv(Path(out_dir) / "results" / "centroid_timing.csv", index=False)
    display = timing.copy()
    display["average_runtime_ms"] = display["average_runtime_s"] * 1000.0
    display["median_runtime_ms"] = display["median_runtime_s"] * 1000.0
    display["maximum_runtime_ms"] = display["maximum_runtime_s"] * 1000.0
    display = display[
        [
            "algorithm",
            "runs",
            "average_runtime_ms",
            "median_runtime_ms",
            "maximum_runtime_ms",
        ]
    ]
    print("\nPhase 3 timing: average centroid runtime per algorithm")
    print(display.to_string(index=False, float_format=lambda value: "{:.4f}".format(value)))


def print_benchmark_analysis(out_dir, benchmark):
    _, ranking, oracle_gap = save_benchmark_analysis(out_dir, benchmark)
    print("\nBenchmark specialization: per-noise-type ranking")
    print(
        ranking[["noise_type", "algorithm", "mean_error", "mean_runtime_s", "error_rank"]]
        .to_string(index=False, float_format=lambda value: "{:.6f}".format(value))
    )
    print("\nOracle performance gap:")
    print(oracle_gap.to_string(index=False, float_format=lambda value: "{:.6f}".format(value)))


def make_plots(out_dir, benchmark):
    benchmark = benchmark[benchmark["centroid_error"].notna()]
    plot_path = Path(out_dir) / "results" / "plots" / "error_by_noise.png"
    grouped = (
        benchmark.groupby(["noise_type", "noise_level", "algorithm"])["centroid_error"]
        .mean()
        .reset_index()
    )
    fig, axes = plt.subplots(1, grouped["noise_type"].nunique(), figsize=(18, 4), sharey=True)
    if not hasattr(axes, "__len__"):
        axes = [axes]
    for ax, noise_type in zip(axes, sorted(grouped["noise_type"].unique())):
        sub = grouped[grouped["noise_type"] == noise_type]
        for algorithm in sorted(sub["algorithm"].unique()):
            alg = sub[sub["algorithm"] == algorithm]
            ax.plot(alg["noise_level"], alg["centroid_error"], marker="o", label=algorithm)
        ax.set_title(noise_type)
        ax.set_xlabel("noise level")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("mean centroid error (pixels)")
    axes[-1].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)


def summarize(run_dir):
    run_dir = Path(run_dir)
    benchmark = pd.read_csv(run_dir / "results" / "benchmark.csv")
    benchmark = benchmark[benchmark["centroid_error"].notna()]
    winners = (
        benchmark.groupby(["noise_type", "noise_level", "algorithm"])["centroid_error"]
        .mean()
        .reset_index()
        .sort_values(["noise_type", "noise_level", "centroid_error"])
        .groupby(["noise_type", "noise_level"])
        .first()
        .reset_index()
        .rename(columns={"algorithm": "best_algorithm", "centroid_error": "mean_error"})
    )
    winners.to_csv(run_dir / "results" / "winner_by_condition.csv", index=False)
    print("\nBest algorithm by condition:")
    print(winners.to_string(index=False))
    return winners


def markdown_table(df):
    if df.empty:
        return "_No rows generated._"
    text_df = df.copy()
    for col in text_df.columns:
        if pd.api.types.is_float_dtype(text_df[col]):
            text_df[col] = text_df[col].map(lambda value: "{:.6g}".format(value))
        else:
            text_df[col] = text_df[col].astype(str)
    header = "| " + " | ".join(text_df.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(text_df.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in text_df.to_numpy(dtype=str)]
    return "\n".join([header, sep] + rows)


def write_experiment_summary(out_dir, cfg, ground_truth, noisy_metadata, benchmark, comparison):
    out_dir = Path(out_dir)
    results_dir = out_dir / "results"
    runtime = algorithm_runtime_summary(benchmark)
    valid_benchmark = benchmark[benchmark["centroid_error"].notna()]
    total_evaluations = int(valid_benchmark.shape[0])
    comparison = comparison.copy()
    best_error = comparison.loc[comparison["average_error"].idxmin()] if not comparison.empty else None
    best_runtime = comparison.loc[comparison["average_runtime_s"].idxmin()] if not comparison.empty else None
    tradeoff_candidates = comparison[comparison["method"] != "oracle"].copy()
    best_tradeoff = (
        tradeoff_candidates.loc[tradeoff_candidates["average_utility_score"].idxmin()]
        if not tradeoff_candidates.empty and "average_utility_score" in tradeoff_candidates
        else None
    )
    lines = [
        "# StarTrackerBench Experiment Summary",
        "",
        "## Dataset",
        "",
        "- Base synthetic images: {}".format(len(ground_truth)),
        "- Noisy images: {}".format(len(noisy_metadata)),
        "- Centroid evaluations completed: {}".format(total_evaluations),
        "- Algorithms enabled: {}".format(", ".join(get_enabled_algorithms(cfg))),
        "- Selective gaussian_fit: {}".format(bool(cfg.get("selective_gaussian", False))),
        "",
        "## Runtime Per Algorithm",
        "",
        markdown_table(runtime),
        "",
        "## Method Summary",
        "",
        markdown_table(comparison),
        "",
        "## Highlights",
        "",
    ]
    if best_error is not None:
        lines.append("- Best method by average error: `{}` ({:.4f} px).".format(best_error["method"], best_error["average_error"]))
    if best_runtime is not None:
        lines.append("- Best method by average runtime: `{}` ({:.6f} s).".format(best_runtime["method"], best_runtime["average_runtime_s"]))
    if best_tradeoff is not None:
        lines.append(
            "- Best non-oracle utility trade-off: `{}` (utility {:.4f}).".format(
                best_tradeoff["method"], best_tradeoff["average_utility_score"]
            )
        )
    if "gaussian_fit" in valid_benchmark["algorithm"].unique():
        g = runtime[runtime["algorithm"] == "gaussian_fit"]
        fastest = runtime.sort_values("average_runtime_s").head(1)
        if not g.empty and not fastest.empty:
            ratio = float(g["average_runtime_s"].iloc[0] / max(fastest["average_runtime_s"].iloc[0], 1e-12))
            lines.append("- `gaussian_fit` was {:.1f}x slower than the fastest centroid method on average.".format(ratio))
    lines.append("- Use `--reuse-benchmark` to skip Phase 3-4 when rerunning ML and analysis on the same output directory.")
    lines.append("- Use `--fast-mode` to omit `gaussian_fit` for faster iteration.")
    lines.append("- Use `--selective-gaussian` to run `gaussian_fit` only on high-quality compact star images.")
    with open(results_dir / "experiment_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Adaptive star tracker centroiding pipeline")
    sub = parser.add_subparsers(dest="command")

    run_parser = sub.add_parser("run", help="run every roadmap phase")
    run_parser.add_argument("--config", default="config.yaml")
    run_parser.add_argument("--out", default=DEFAULT_OUTPUT_DIR)
    run_parser.add_argument("--num-images", type=int, default=None)
    run_parser.add_argument(
        "--quick-selector",
        action="store_true",
        help="train only the primary selector with fewer trees; useful while iterating",
    )
    run_parser.add_argument("--reuse-benchmark", action="store_true", help="reuse results/benchmark_results.csv when present")
    run_parser.add_argument("--fast-mode", action="store_true", help="run only cog, weighted, and iterative centroiding")
    run_parser.add_argument("--selective-gaussian", action="store_true", help="run gaussian_fit only for high-quality candidate images")
    run_parser.add_argument("--skip-plots", action="store_true", help="skip plot generation")
    run_parser.add_argument("--cv-folds", type=int, default=5, help="number of cross-validation folds")
    run_parser.add_argument("--lambda-values", default=None, help="comma-separated utility lambdas, e.g. 0,0.1,0.25,0.5,1.0")
    run_parser.add_argument("--no-gaussian-fit", action="store_true", help="disable gaussian_fit while preserving other configured algorithms")
    run_parser.add_argument("--output-summary", action="store_true", default=True, help="write results/experiment_summary.md")

    sum_parser = sub.add_parser("summarize", help="summarize a completed run")
    sum_parser.add_argument("--run-dir", required=True)

    args = parser.parse_args(argv)
    if args.command in (None, "run"):
        lambda_values = None
        if args.lambda_values:
            lambda_values = [float(value.strip()) for value in args.lambda_values.split(",") if value.strip()]
        run_all(
            args.config,
            args.out,
            args.num_images,
            args.quick_selector,
            args.reuse_benchmark,
            args.fast_mode,
            args.selective_gaussian,
            args.skip_plots,
            args.cv_folds,
            lambda_values,
            args.no_gaussian_fit,
            args.output_summary,
        )
    elif args.command == "summarize":
        summarize(args.run_dir)


if __name__ == "__main__":
    main()
