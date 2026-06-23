from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PREFERRED_METHODS = [
    "adaptive_ml",
    "utility_regression_ml",
    "rule_based_adaptive",
    "static_cog",
    "static_weighted",
    "static_iterative",
    "static_gaussian_fit",
]

DISPLAY_NAMES = {
    "adaptive_ml": "Adaptive ML",
    "utility_regression_ml": "Utility Regression",
    "rule_based_adaptive": "Rule-Based",
    "static_cog": "Static COG",
    "static_weighted": "Static Weighted",
    "static_iterative": "Static Iterative",
    "static_gaussian_fit": "Static Gaussian Fit",
    "oracle": "Oracle",
}

NEAR_ORACLE_THRESHOLDS = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_columns(df: pd.DataFrame, columns: list[str], filename: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError("{} is missing required columns: {}".format(filename, ", ".join(missing)))


def read_required_csv(results_dir: Path, name: str, columns: list[str] | None = None) -> pd.DataFrame:
    path = results_dir / name
    if not path.exists():
        raise FileNotFoundError("Required file not found: {}".format(path))
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Required file is empty: {}".format(path))
    if columns:
        require_columns(df, columns, name)
    return df


def available_methods(detail: pd.DataFrame, include_oracle: bool = False) -> list[str]:
    present = set(detail["method"].dropna().unique())
    methods = [method for method in PREFERRED_METHODS if method in present]
    if include_oracle and "oracle" in present:
        return ["oracle"] + methods
    return methods


def method_label(method: str) -> str:
    return DISPLAY_NAMES.get(method, method)


def add_oracle_algorithm(detail: pd.DataFrame) -> pd.DataFrame:
    oracle = detail[detail["method"] == "oracle"][
        ["noisy_id", "algorithm", "centroid_error", "execution_time_s"]
    ].rename(
        columns={
            "algorithm": "oracle_algorithm",
            "centroid_error": "oracle_error_from_row",
            "execution_time_s": "oracle_runtime_from_row",
        }
    )
    merged = detail.merge(oracle, on="noisy_id", how="left")
    if "oracle_error" not in merged:
        merged["oracle_error"] = merged["oracle_error_from_row"]
    if "oracle_runtime_s" not in merged:
        merged["oracle_runtime_s"] = merged["oracle_runtime_from_row"]
    if "oracle_gap" not in merged:
        merged["oracle_gap"] = merged["centroid_error"] - merged["oracle_error"]
    return merged


def pct(series: pd.Series) -> float:
    return float(100.0 * series.mean()) if len(series) else 0.0


def save_oracle_selection_agreement(results_dir: Path, paper_dir: Path, detail: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    methods = available_methods(detail)
    rows = []
    by_noise_rows = []
    by_level_rows = []
    by_condition_rows = []

    selected = detail[detail["method"].isin(methods)].copy()
    selected["oracle_agreement"] = selected["algorithm"] == selected["oracle_algorithm"]

    for method, group in selected.groupby("method"):
        rows.append(
            {
                "method": method,
                "total_samples": len(group),
                "oracle_agreement_count": int(group["oracle_agreement"].sum()),
                "oracle_agreement_percent": pct(group["oracle_agreement"]),
            }
        )

    for (method, noise_type), group in selected.groupby(["method", "noise_type"]):
        by_noise_rows.append(
            {
                "method": method,
                "noise_type": noise_type,
                "total_samples": len(group),
                "oracle_agreement_count": int(group["oracle_agreement"].sum()),
                "oracle_agreement_percent": pct(group["oracle_agreement"]),
            }
        )

    for (method, noise_level), group in selected.groupby(["method", "noise_level"]):
        by_level_rows.append(
            {
                "method": method,
                "noise_level": noise_level,
                "total_samples": len(group),
                "oracle_agreement_count": int(group["oracle_agreement"].sum()),
                "oracle_agreement_percent": pct(group["oracle_agreement"]),
            }
        )

    for (method, noise_type, noise_level), group in selected.groupby(["method", "noise_type", "noise_level"]):
        by_condition_rows.append(
            {
                "method": method,
                "noise_type": noise_type,
                "noise_level": noise_level,
                "total_samples": len(group),
                "oracle_agreement_count": int(group["oracle_agreement"].sum()),
                "oracle_agreement_percent": pct(group["oracle_agreement"]),
            }
        )

    agreement = pd.DataFrame(rows).sort_values("oracle_agreement_percent", ascending=False)
    by_noise = pd.DataFrame(by_noise_rows).sort_values(["noise_type", "method"])
    by_level = pd.DataFrame(by_level_rows).sort_values(["noise_level", "method"])
    by_condition = pd.DataFrame(by_condition_rows).sort_values(["noise_type", "noise_level", "method"])

    agreement.to_csv(results_dir / "oracle_selection_agreement.csv", index=False)
    by_noise.to_csv(results_dir / "oracle_selection_agreement_by_noise.csv", index=False)
    by_level.to_csv(results_dir / "oracle_selection_agreement_by_noise_level.csv", index=False)
    by_condition.to_csv(results_dir / "oracle_selection_agreement_by_condition.csv", index=False)

    plot_df = agreement.sort_values("oracle_agreement_percent")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.barh([method_label(m) for m in plot_df["method"]], plot_df["oracle_agreement_percent"], color="#2f6f9f")
    ax.set_xlabel("Oracle selection agreement (%)")
    ax.set_title("Agreement with Oracle Algorithm Choice")
    ax.set_xlim(0, max(100.0, float(plot_df["oracle_agreement_percent"].max()) * 1.08))
    for i, value in enumerate(plot_df["oracle_agreement_percent"]):
        ax.text(value + 0.8, i, "{:.1f}%".format(value), va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(paper_dir / "oracle_selection_agreement.png", dpi=220)
    plt.close(fig)

    return agreement, by_noise, by_level, by_condition


def save_near_oracle_summary(results_dir: Path, paper_dir: Path, detail: pd.DataFrame) -> pd.DataFrame:
    methods = available_methods(detail)
    rows = []
    for method, group in detail[detail["method"].isin(methods)].groupby("method"):
        row = {"method": method, "total_samples": len(group)}
        for threshold in NEAR_ORACLE_THRESHOLDS:
            key = "within_{:g}px_percent".format(threshold).replace(".", "p")
            row[key] = pct(group["oracle_gap"] <= threshold)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["method_order"] = summary["method"].map({method: i for i, method in enumerate(PREFERRED_METHODS)})
    summary = summary.sort_values("method_order").drop(columns=["method_order"])
    summary.to_csv(results_dir / "near_oracle_threshold_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    for _, row in summary.iterrows():
        values = [row["within_{:g}px_percent".format(t).replace(".", "p")] for t in NEAR_ORACLE_THRESHOLDS]
        ax.plot(NEAR_ORACLE_THRESHOLDS, values, marker="o", linewidth=2, label=method_label(row["method"]))
    ax.set_xscale("log")
    ax.set_xlabel("Oracle gap threshold (pixels)")
    ax.set_ylabel("Samples within threshold (%)")
    ax.set_title("Near-Oracle Accuracy Across Error Thresholds")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(paper_dir / "near_oracle_threshold_plot.png", dpi=220)
    plt.close(fig)
    return summary


def save_oracle_regret(results_dir: Path, paper_dir: Path, detail: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    methods = available_methods(detail)
    regret_detail = detail[detail["method"].isin(methods)][
        [
            "method",
            "noisy_id",
            "image_id",
            "noise_type",
            "noise_level",
            "algorithm",
            "oracle_algorithm",
            "centroid_error",
            "oracle_error",
            "execution_time_s",
            "oracle_runtime_s",
            "oracle_gap",
        ]
    ].copy()
    regret_detail = regret_detail.rename(columns={"oracle_gap": "regret"})

    rows = []
    for method, group in regret_detail.groupby("method"):
        regret = group["regret"]
        rows.append(
            {
                "method": method,
                "samples": len(group),
                "mean_regret": regret.mean(),
                "median_regret": regret.median(),
                "std_regret": regret.std(ddof=0),
                "p75_regret": regret.quantile(0.75),
                "p90_regret": regret.quantile(0.90),
                "p95_regret": regret.quantile(0.95),
                "p99_regret": regret.quantile(0.99),
                "max_regret": regret.max(),
            }
        )

    summary = pd.DataFrame(rows)
    summary["method_order"] = summary["method"].map({method: i for i, method in enumerate(PREFERRED_METHODS)})
    summary = summary.sort_values("method_order").drop(columns=["method_order"])
    summary.to_csv(results_dir / "oracle_regret_summary.csv", index=False)
    regret_detail.to_csv(results_dir / "oracle_regret_detail.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    ordered = summary["method"].tolist()
    data = [regret_detail[regret_detail["method"] == method]["regret"].to_numpy() for method in ordered]
    ax.boxplot(data, labels=[method_label(method) for method in ordered], showfliers=False)
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylabel("Oracle regret (pixels)")
    ax.set_title("Oracle Regret Distribution by Method")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(paper_dir / "oracle_regret_boxplot.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    for method in ordered:
        values = np.sort(regret_detail[regret_detail["method"] == method]["regret"].to_numpy())
        y = np.arange(1, len(values) + 1) / max(len(values), 1)
        ax.plot(values, y, linewidth=2, label=method_label(method))
    ax.set_xlabel("Oracle regret (pixels)")
    ax.set_ylabel("Cumulative probability")
    ax.set_title("CDF of Oracle Regret")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(paper_dir / "oracle_regret_cdf.png", dpi=220)
    plt.close(fig)
    return summary, regret_detail


def save_practical_significance(results_dir: Path, paper_dir: Path, detail: pd.DataFrame) -> pd.DataFrame:
    comparisons = [
        ("adaptive_ml", "static_cog"),
        ("utility_regression_ml", "static_cog"),
        ("rule_based_adaptive", "static_cog"),
    ]
    pivot_error = detail.pivot_table(index="noisy_id", columns="method", values="centroid_error", aggfunc="first")
    pivot_runtime = detail.pivot_table(index="noisy_id", columns="method", values="execution_time_s", aggfunc="first")
    rows = []
    deltas_for_plot = []
    tolerance = 0.01

    for method, baseline in comparisons:
        if method not in pivot_error or baseline not in pivot_error:
            continue
        paired = pivot_error[[method, baseline]].dropna()
        runtime = pivot_runtime[[method, baseline]].dropna() if method in pivot_runtime and baseline in pivot_runtime else pd.DataFrame()
        if paired.empty:
            continue
        reduction = paired[baseline] - paired[method]
        improved = reduction > tolerance
        worsened = reduction < -tolerance
        unchanged = ~(improved | worsened)
        mean_runtime_increase = np.nan
        runtime_increase_pct = np.nan
        reduction_per_ms = np.nan
        if not runtime.empty:
            runtime_increase = runtime[method] - runtime[baseline]
            mean_runtime_increase = runtime_increase.mean()
            runtime_increase_pct = 100.0 * mean_runtime_increase / max(runtime[baseline].mean(), 1e-12)
            reduction_per_ms = reduction.mean() / max(mean_runtime_increase * 1000.0, 1e-12)
        rows.append(
            {
                "method": method,
                "baseline": baseline,
                "paired_samples": len(paired),
                "mean_error_reduction_px": reduction.mean(),
                "median_error_reduction_px": reduction.median(),
                "percentage_error_reduction": 100.0 * reduction.mean() / max(paired[baseline].mean(), 1e-12),
                "samples_improved": int(improved.sum()),
                "samples_worsened": int(worsened.sum()),
                "samples_unchanged_within_0p01_px": int(unchanged.sum()),
                "percentage_improved": pct(improved),
                "percentage_worsened": pct(worsened),
                "win_loss_ratio": float(improved.sum() / max(worsened.sum(), 1)),
                "mean_runtime_increase_s": mean_runtime_increase,
                "mean_runtime_increase_ms": mean_runtime_increase * 1000.0 if pd.notna(mean_runtime_increase) else np.nan,
                "runtime_increase_percentage": runtime_increase_pct,
                "error_reduction_per_additional_ms": reduction_per_ms,
            }
        )
        temp = pd.DataFrame({"method": method, "error_reduction_px": reduction})
        deltas_for_plot.append(temp)

    summary = pd.DataFrame(rows)
    summary.to_csv(results_dir / "practical_significance_summary.csv", index=False)

    if deltas_for_plot:
        delta_df = pd.concat(deltas_for_plot, ignore_index=True)
        fig, ax = plt.subplots(figsize=(8.8, 5.5))
        for method, group in delta_df.groupby("method"):
            ax.hist(group["error_reduction_px"], bins=60, alpha=0.45, label=method_label(method))
        ax.axvline(0.0, color="black", linewidth=1)
        ax.axvline(tolerance, color="gray", linestyle="--", linewidth=1)
        ax.axvline(-tolerance, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Error reduction vs static COG (pixels)")
        ax.set_ylabel("Sample count")
        ax.set_title("Adaptive vs Static COG Error Delta")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(paper_dir / "adaptive_vs_static_error_delta_histogram.png", dpi=220)
        plt.close(fig)
    return summary


def save_noise_wise_improvement(results_dir: Path, paper_dir: Path, detail: pd.DataFrame) -> pd.DataFrame:
    candidates = ["adaptive_ml", "utility_regression_ml"]
    rows = []
    for noise_type, group in detail.groupby("noise_type"):
        static = group[group["method"] == "static_cog"]
        oracle = group[group["method"] == "oracle"]
        if static.empty:
            continue
        static_error = static["centroid_error"].mean()
        static_gap = static["oracle_gap"].mean()
        row = {
            "noise_type": noise_type,
            "static_cog_mean_error": static_error,
            "static_cog_oracle_gap": static_gap,
            "oracle_mean_error": oracle["centroid_error"].mean() if not oracle.empty else np.nan,
        }
        for method in candidates:
            method_group = group[group["method"] == method]
            if method_group.empty:
                continue
            method_error = method_group["centroid_error"].mean()
            method_gap = method_group["oracle_gap"].mean()
            improvement = static_error - method_error
            row["{}_mean_error".format(method)] = method_error
            row["{}_improvement_px".format(method)] = improvement
            row["{}_percentage_improvement".format(method)] = 100.0 * improvement / max(static_error, 1e-12)
            row["{}_oracle_gap_reduction".format(method)] = static_gap - method_gap
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values("noise_type")
    summary.to_csv(results_dir / "noise_wise_adaptive_improvement.csv", index=False)

    plot_cols = [col for col in ["adaptive_ml_improvement_px", "utility_regression_ml_improvement_px"] if col in summary]
    if plot_cols:
        fig, ax = plt.subplots(figsize=(10.5, 5.6))
        x = np.arange(len(summary))
        width = 0.35
        for i, col in enumerate(plot_cols):
            offset = (i - (len(plot_cols) - 1) / 2) * width
            ax.bar(x + offset, summary[col], width=width, label=method_label(col.replace("_improvement_px", "")))
        ax.axhline(0.0, color="black", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(summary["noise_type"], rotation=30, ha="right")
        ax.set_ylabel("Mean error reduction vs static COG (pixels)")
        ax.set_title("Noise-Wise Adaptive Improvement")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(paper_dir / "noise_wise_adaptive_improvement.png", dpi=220)
        plt.close(fig)
    return summary


def summarize_methods(detail: pd.DataFrame) -> pd.DataFrame:
    methods = available_methods(detail, include_oracle=True)
    rows = []
    static_cog = detail[detail["method"] == "static_cog"]
    static_error = static_cog["centroid_error"].mean() if not static_cog.empty else np.nan
    static_runtime = static_cog["execution_time_s"].mean() if not static_cog.empty else np.nan
    for method, group in detail[detail["method"].isin(methods)].groupby("method"):
        avg_error = group["centroid_error"].mean()
        avg_runtime_ms = group["execution_time_s"].mean() * 1000.0
        row = {
            "method": method,
            "samples": len(group),
            "average_error": avg_error,
            "average_runtime_ms": avg_runtime_ms,
            "oracle_gap_mean": group["oracle_gap"].mean(),
            "near_oracle_0p5_percent": pct(group["oracle_gap"] <= 0.5),
            "near_oracle_1p0_percent": pct(group["oracle_gap"] <= 1.0),
        }
        row["error_runtime_product"] = avg_error * avg_runtime_ms
        row["error_per_millisecond"] = avg_error / max(avg_runtime_ms, 1e-12)
        row["improvement_vs_static_cog_percent"] = (
            100.0 * (static_error - avg_error) / max(static_error, 1e-12)
            if pd.notna(static_error)
            else np.nan
        )
        row["runtime_ratio_vs_static_cog"] = (
            avg_runtime_ms / max(static_runtime * 1000.0, 1e-12)
            if pd.notna(static_runtime)
            else np.nan
        )
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["method_order"] = summary["method"].map({method: i for i, method in enumerate(["oracle"] + PREFERRED_METHODS)})
    return summary.sort_values("method_order").drop(columns=["method_order"])


def save_runtime_normalized(results_dir: Path, paper_dir: Path, method_summary: pd.DataFrame) -> pd.DataFrame:
    runtime = method_summary[method_summary["method"] != "oracle"].copy()
    runtime.to_csv(results_dir / "runtime_normalized_performance.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    ax.scatter(runtime["average_runtime_ms"], runtime["average_error"], s=90, color="#1f77b4")
    for _, row in runtime.iterrows():
        ax.annotate(method_label(row["method"]), (row["average_runtime_ms"], row["average_error"]), fontsize=9)
    ax.set_xlabel("Average runtime (ms)")
    ax.set_ylabel("Average centroid error (pixels)")
    ax.set_title("Runtime-Normalized Accuracy Trade-Off")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(paper_dir / "runtime_normalized_tradeoff.png", dpi=220)
    plt.close(fig)
    return runtime


def save_method_ranking(results_dir: Path, method_summary: pd.DataFrame) -> pd.DataFrame:
    ranking = method_summary.copy()
    ranking["rank_average_error"] = ranking["average_error"].rank(method="min", ascending=True)
    ranking["rank_oracle_gap"] = ranking["oracle_gap_mean"].rank(method="min", ascending=True)
    ranking["rank_runtime"] = ranking["average_runtime_ms"].rank(method="min", ascending=True)
    ranking["rank_near_oracle_0p5"] = ranking["near_oracle_0p5_percent"].rank(method="min", ascending=False)
    ranking["rank_near_oracle_1p0"] = ranking["near_oracle_1p0_percent"].rank(method="min", ascending=False)
    ranking["rank_error_runtime_tradeoff"] = ranking["error_runtime_product"].rank(method="min", ascending=True)
    rank_cols = [
        "rank_average_error",
        "rank_oracle_gap",
        "rank_runtime",
        "rank_near_oracle_0p5",
        "rank_near_oracle_1p0",
        "rank_error_runtime_tradeoff",
    ]
    ranking["mean_rank"] = ranking[rank_cols].mean(axis=1)
    ranking = ranking.sort_values("mean_rank")
    ranking.to_csv(results_dir / "method_ranking_summary.csv", index=False)
    return ranking


def append_experiment_summary(
    results_dir: Path,
    agreement: pd.DataFrame,
    near_oracle: pd.DataFrame,
    regret: pd.DataFrame,
    practical: pd.DataFrame,
    runtime: pd.DataFrame,
    ranking: pd.DataFrame,
) -> None:
    path = results_dir / "experiment_summary.md"
    text = path.read_text(encoding="utf-8") if path.exists() else "# Experiment Summary\n"
    marker = "## Additional Oracle and Practical Significance Analysis"
    if marker in text:
        text = text.split(marker)[0].rstrip() + "\n"

    def top_row(df: pd.DataFrame, column: str, ascending: bool = False) -> pd.Series | None:
        if df.empty or column not in df:
            return None
        return df.sort_values(column, ascending=ascending).iloc[0]

    best_agreement = top_row(agreement, "oracle_agreement_percent", ascending=False)
    best_near = top_row(near_oracle, "within_0p5px_percent", ascending=False)
    best_regret = top_row(regret, "mean_regret", ascending=True)
    best_tradeoff = top_row(runtime, "error_runtime_product", ascending=True)
    best_rank = ranking.iloc[0] if not ranking.empty else None

    lines = [
        "",
        marker,
        "",
        "- Oracle selection agreement measures whether a method chose the same centroid algorithm as the oracle on each image.",
    ]
    if best_agreement is not None:
        lines.append(
            "- Highest oracle agreement: `{}` at {:.2f}%.".format(
                best_agreement["method"], best_agreement["oracle_agreement_percent"]
            )
        )
    if best_near is not None:
        lines.append(
            "- Best near-oracle rate within 0.5 px: `{}` at {:.2f}%.".format(
                best_near["method"], best_near["within_0p5px_percent"]
            )
        )
    if best_regret is not None:
        lines.append(
            "- Lowest non-oracle mean regret: `{}` at {:.4f} px.".format(
                best_regret["method"], best_regret["mean_regret"]
            )
        )
    if not practical.empty:
        for row in practical.itertuples(index=False):
            lines.append(
                "- `{}` vs `{}`: mean error reduction {:.4f} px, {:.2f}% samples improved, runtime change {:.2f}%.".format(
                    row.method,
                    row.baseline,
                    row.mean_error_reduction_px,
                    row.percentage_improved,
                    row.runtime_increase_percentage,
                )
            )
    if best_tradeoff is not None:
        lines.append(
            "- Best runtime-normalized non-oracle trade-off by error-runtime product: `{}`.".format(
                best_tradeoff["method"]
            )
        )
    if best_rank is not None:
        lines.append(
            "- Best overall average rank across error, oracle gap, runtime, near-oracle rate, and trade-off: `{}`.".format(
                best_rank["method"]
            )
        )
    lines.extend(
        [
            "- Paper-ready interpretation: the strongest result is near-oracle behavior and an accuracy/runtime trade-off, not a large accuracy-only improvement.",
            "",
        ]
    )
    path.write_text(text.rstrip() + "\n" + "\n".join(lines), encoding="utf-8")


def write_paper_ready_findings(
    results_dir: Path,
    agreement: pd.DataFrame,
    near_oracle: pd.DataFrame,
    regret: pd.DataFrame,
    practical: pd.DataFrame,
    runtime: pd.DataFrame,
    stats: pd.DataFrame | None,
) -> None:
    def get_row(df: pd.DataFrame, method: str) -> pd.Series | None:
        match = df[df["method"] == method] if "method" in df else pd.DataFrame()
        return match.iloc[0] if not match.empty else None

    lines = ["# Paper-Ready Findings", ""]
    for method in ["adaptive_ml", "utility_regression_ml", "rule_based_adaptive"]:
        agr = get_row(agreement, method)
        near = get_row(near_oracle, method)
        reg = get_row(regret, method)
        prac = practical[practical["method"] == method].iloc[0] if not practical[practical["method"] == method].empty else None
        run = get_row(runtime, method)
        if agr is not None:
            lines.append(
                "- {} achieved {:.2f}% agreement with the oracle selector.".format(
                    method_label(method), agr["oracle_agreement_percent"]
                )
            )
        if near is not None:
            lines.append(
                "- {} remained within 0.5 px of oracle in {:.2f}% of samples and within 1.0 px in {:.2f}% of samples.".format(
                    method_label(method),
                    near["within_0p5px_percent"],
                    near["within_1px_percent"],
                )
            )
        if reg is not None:
            lines.append(
                "- {} achieved mean oracle regret of {:.4f} px and median regret of {:.4f} px.".format(
                    method_label(method), reg["mean_regret"], reg["median_regret"]
                )
            )
        if prac is not None:
            p_text = ""
            if stats is not None and not stats.empty:
                stat = stats[(stats["method_a"] == method) & (stats["method_b"] == "static_cog")]
                if not stat.empty:
                    p_text = " Paired t-test p={:.3g}, Wilcoxon p={:.3g}.".format(
                        stat.iloc[0]["paired_ttest_pvalue"],
                        stat.iloc[0]["wilcoxon_pvalue"],
                    )
            lines.append(
                "- {} reduced centroid error relative to static COG by {:.4f} px on average ({:.3f}%).{}".format(
                    method_label(method),
                    prac["mean_error_reduction_px"],
                    prac["percentage_error_reduction"],
                    p_text,
                )
            )
        if run is not None:
            lines.append(
                "- {} used {:.3f} ms per sample on average, with runtime ratio {:.2f} relative to static COG.".format(
                    method_label(method),
                    run["average_runtime_ms"],
                    run["runtime_ratio_vs_static_cog"],
                )
            )
    lines.extend(
        [
            "- The practical effect size is small even when paired tests are statistically significant; this should be stated explicitly.",
            "- Adaptive methods reduce oracle gap relative to static COG while increasing runtime modestly.",
            "- The strongest claim is accuracy/runtime trade-off and near-oracle behavior under varied simulated spaceborne noise, not dramatic accuracy-only improvement.",
        ]
    )
    (results_dir / "paper_ready_findings.md").write_text("\n".join(lines), encoding="utf-8")


def run_analysis(out_dir: Path) -> list[Path]:
    results_dir = out_dir / "results"
    paper_dir = ensure_dir(results_dir / "paper_figures")
    detail = read_required_csv(
        results_dir,
        "oracle_gap_detail.csv",
        [
            "method",
            "noisy_id",
            "image_id",
            "noise_type",
            "noise_level",
            "algorithm",
            "centroid_error",
            "execution_time_s",
        ],
    )
    detail = add_oracle_algorithm(detail)
    methods = available_methods(detail)
    if not methods:
        raise ValueError("No supported methods found in oracle_gap_detail.csv")

    stats_path = results_dir / "statistical_significance.csv"
    stats = pd.read_csv(stats_path) if stats_path.exists() else None

    agreement, _, _, _ = save_oracle_selection_agreement(results_dir, paper_dir, detail)
    near_oracle = save_near_oracle_summary(results_dir, paper_dir, detail)
    regret, _ = save_oracle_regret(results_dir, paper_dir, detail)
    practical = save_practical_significance(results_dir, paper_dir, detail)
    save_noise_wise_improvement(results_dir, paper_dir, detail)
    method_summary = summarize_methods(detail)
    runtime = save_runtime_normalized(results_dir, paper_dir, method_summary)
    ranking = save_method_ranking(results_dir, method_summary)
    append_experiment_summary(results_dir, agreement, near_oracle, regret, practical, runtime, ranking)
    write_paper_ready_findings(results_dir, agreement, near_oracle, regret, practical, runtime, stats)

    generated = [
        results_dir / "oracle_selection_agreement.csv",
        results_dir / "oracle_selection_agreement_by_noise.csv",
        results_dir / "oracle_selection_agreement_by_noise_level.csv",
        results_dir / "oracle_selection_agreement_by_condition.csv",
        paper_dir / "oracle_selection_agreement.png",
        results_dir / "near_oracle_threshold_summary.csv",
        paper_dir / "near_oracle_threshold_plot.png",
        results_dir / "oracle_regret_summary.csv",
        results_dir / "oracle_regret_detail.csv",
        paper_dir / "oracle_regret_boxplot.png",
        paper_dir / "oracle_regret_cdf.png",
        results_dir / "practical_significance_summary.csv",
        paper_dir / "adaptive_vs_static_error_delta_histogram.png",
        results_dir / "noise_wise_adaptive_improvement.csv",
        paper_dir / "noise_wise_adaptive_improvement.png",
        results_dir / "runtime_normalized_performance.csv",
        paper_dir / "runtime_normalized_tradeoff.png",
        results_dir / "method_ranking_summary.csv",
        results_dir / "experiment_summary.md",
        results_dir / "paper_ready_findings.md",
    ]
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-process existing StarTrackerBench result CSVs only.")
    parser.add_argument("--out", required=True, help="Run output directory, e.g. outputs/data_fast_300_v2")
    args = parser.parse_args()

    out_dir = Path(args.out)
    if not out_dir.exists():
        raise FileNotFoundError("Output directory does not exist: {}".format(out_dir))
    generated = run_analysis(out_dir)
    print("\nPost-processing complete. Generated files:")
    for path in generated:
        status = "OK" if path.exists() and path.stat().st_size > 0 else "MISSING"
        print("{:<72} {}".format(str(path), status))


if __name__ == "__main__":
    main()
