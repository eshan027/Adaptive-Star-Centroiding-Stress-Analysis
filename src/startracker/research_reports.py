from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .benchmark import algorithm_runtime_summary, get_enabled_algorithms
from .ml_selector import (
    NUMERIC_FEATURES,
    STATIC_ALGORITHMS,
    _feature_columns,
    _make_model,
    _make_regressor,
    _regression_feature_columns,
    _regression_feature_names,
    _rule_based_choices,
    build_utility_regression_samples,
)
from .utils import ensure_dir


METHOD_ORDER = [
    "static_cog",
    "static_weighted",
    "static_iterative",
    "static_gaussian_fit",
    "rule_based_adaptive",
    "adaptive_ml",
    "utility_regression_ml",
    "oracle",
]

PARETO_METHODS = [
    "oracle",
    "adaptive_ml",
    "utility_regression_ml",
    "static_cog",
    "static_iterative",
    "static_weighted",
]


ABLATION_GROUPS = {
    "A_current_features": [],
    "B_remove_blur_features": [
        "variance_of_laplacian",
        "blob_eccentricity",
        "blob_elongation_ratio",
    ],
    "C_remove_snr_features": [
        "estimated_snr",
        "star_brightness",
        "background_noise",
        "local_background_std",
        "peak_to_background_ratio",
    ],
    "D_remove_connected_component_features": [
        "blob_size",
        "connected_component_count",
        "mean_component_area",
        "largest_component_area",
        "blob_eccentricity",
        "blob_elongation_ratio",
    ],
}


FEATURE_DISCUSSION = {
    "variance_of_laplacian": "Measures image sharpness. Motion blur lowers high-frequency content, so this feature helps identify elongated PSFs where weighted centroiding often becomes safer than plain COG.",
    "image_contrast": "Captures separation between bright star signal and background. Low contrast indicates faint stars or strong background variation, which makes centroid estimates less stable.",
    "bright_pixel_ratio": "Estimates how much of the window is dominated by bright pixels. Hot-pixel clusters and cosmic-ray streaks increase this ratio in ways that can bias center-of-gravity methods.",
    "connected_component_count": "Counts distinct bright regions. Multiple components often indicate hot pixels, cosmic rays, or fragmented PSFs from dead-pixel masks.",
    "mean_component_area": "Summarizes the typical size of bright components. It separates compact star blobs from sparse artifacts or distributed contamination.",
    "largest_component_area": "Measures the dominant blob size. Motion blur and cosmic rays can enlarge the main connected component, while dead pixels can truncate it.",
    "blob_eccentricity": "Measures departure from a circular star blob. Directional blur and streak artifacts create high eccentricity, which affects each centroiding algorithm differently.",
    "blob_elongation_ratio": "Quantifies the major-to-minor axis ratio of the detected blob. This directly reflects elongated PSFs from spacecraft motion.",
    "local_background_std": "Measures local background variability. Gaussian noise, gradients, and faint stars reduce confidence in intensity-weighted centroid estimates.",
    "peak_to_background_ratio": "Approximates local SNR using the brightest pixel relative to background. Gaussian fitting is usually more reliable when this ratio is high.",
    "dynamic_range": "Captures the spread between darkest and brightest pixels. Saturation, cosmic rays, and hot-pixel clusters often inflate this value.",
    "saturated_pixel_count": "Counts clipped pixels. Saturation changes the PSF shape and can bias COG and Gaussian fitting.",
    "estimated_snr": "Represents signal strength relative to background noise. It is physically tied to star brightness, sensor noise, and detection confidence.",
    "hot_pixel_count": "Counts extreme bright outliers. Radiation-induced hot pixels can create asymmetric contamination and shift COG.",
    "noise_level": "Encodes the simulated severity of the spaceborne disturbance. Higher levels generally increase centroid error and algorithm disagreement.",
}


def _valid_benchmark(benchmark):
    return benchmark[benchmark["centroid_error"].notna()].copy()


def _add_runtime_and_utility(benchmark, lambda_value):
    benchmark = _valid_benchmark(benchmark)
    runtime_min = float(benchmark["execution_time_s"].min())
    runtime_span = float(benchmark["execution_time_s"].max() - runtime_min) or 1.0
    benchmark["normalized_runtime"] = (benchmark["execution_time_s"] - runtime_min) / runtime_span
    benchmark["utility_score"] = benchmark["centroid_error"] + float(lambda_value) * benchmark["normalized_runtime"]
    return benchmark


def _oracle_labels(benchmark):
    idx = benchmark.groupby("noisy_id")["utility_score"].idxmin()
    return benchmark.loc[
        idx,
        ["noisy_id", "image_id", "noise_type", "noise_level", "algorithm", "centroid_error", "execution_time_s", "utility_score"],
    ].rename(
        columns={
            "algorithm": "oracle_algorithm",
            "centroid_error": "oracle_error",
            "execution_time_s": "oracle_runtime_s",
            "utility_score": "oracle_utility_score",
        }
    )


def _choice_detail(benchmark, choices, method):
    if choices.empty:
        return pd.DataFrame()
    chosen = benchmark.merge(
        choices[["noisy_id", "algorithm"]],
        on=["noisy_id", "algorithm"],
        how="inner",
    ).copy()
    chosen["method"] = method
    return chosen[
        [
            "method",
            "noisy_id",
            "image_id",
            "noise_type",
            "noise_level",
            "algorithm",
            "centroid_error",
            "execution_time_s",
            "normalized_runtime",
            "utility_score",
        ]
    ]


def _static_choices(benchmark, algorithm):
    if algorithm not in set(benchmark["algorithm"]):
        return pd.DataFrame(columns=["noisy_id", "algorithm"])
    return benchmark[benchmark["algorithm"] == algorithm][["noisy_id", "algorithm"]].copy()


def _summarize_details(details):
    oracle = details[details["method"] == "oracle"][
        ["noisy_id", "centroid_error", "execution_time_s", "utility_score"]
    ].rename(
        columns={
            "centroid_error": "oracle_error",
            "execution_time_s": "oracle_runtime_s",
            "utility_score": "oracle_utility_score",
        }
    )
    merged = details.merge(oracle, on="noisy_id", how="left")
    merged["oracle_gap"] = merged["centroid_error"] - merged["oracle_error"]
    static_cog = merged[merged["method"] == "static_cog"][["noisy_id", "centroid_error", "execution_time_s"]].rename(
        columns={"centroid_error": "static_cog_error", "execution_time_s": "static_cog_runtime_s"}
    )
    merged = merged.merge(static_cog, on="noisy_id", how="left")
    rows = []
    for method, group in merged.groupby("method"):
        avg_error = group["centroid_error"].mean()
        static_error = group["static_cog_error"].mean()
        static_runtime = group["static_cog_runtime_s"].mean()
        rows.append(
            {
                "method": method,
                "average_error": avg_error,
                "median_error": group["centroid_error"].median(),
                "maximum_error": group["centroid_error"].max(),
                "average_runtime_s": group["execution_time_s"].mean(),
                "average_runtime_ms": group["execution_time_s"].mean() * 1000.0,
                "maximum_runtime_s": group["execution_time_s"].max(),
                "average_utility_score": group["utility_score"].mean(),
                "oracle_gap_mean": group["oracle_gap"].mean(),
                "oracle_gap_median": group["oracle_gap"].median(),
                "oracle_gap_std": group["oracle_gap"].std(ddof=0),
                "oracle_gap_p90": group["oracle_gap"].quantile(0.90),
                "oracle_gap_p95": group["oracle_gap"].quantile(0.95),
                "oracle_gap_max": group["oracle_gap"].max(),
                "within_0p1_px_percent": 100.0 * (group["oracle_gap"] <= 0.1).mean(),
                "within_0p5_px_percent": 100.0 * (group["oracle_gap"] <= 0.5).mean(),
                "within_1p0_px_percent": 100.0 * (group["oracle_gap"] <= 1.0).mean(),
                "within_2p0_px_percent": 100.0 * (group["oracle_gap"] <= 2.0).mean(),
                "improvement_vs_static_cog_percent": 100.0 * (static_error - avg_error) / max(static_error, 1e-12),
                "runtime_vs_static_cog_ratio": group["execution_time_s"].mean() / max(static_runtime, 1e-12),
                "sample_count": len(group),
            }
        )
    summary = pd.DataFrame(rows)
    order = {method: i for i, method in enumerate(METHOD_ORDER)}
    summary["method_order"] = summary["method"].map(order).fillna(999)
    return summary.sort_values("method_order").drop(columns=["method_order"]), merged


def _train_full_diagnostics(out_dir, cfg, features, benchmark, labels, include_noise_type, lambda_value, skip_plots):
    results_dir = Path(out_dir) / "results"
    paper_dir = ensure_dir(results_dir / "paper_figures")
    data = features.merge(labels[["noisy_id", "oracle_algorithm"]], on="noisy_id", how="inner")
    x_cols = _feature_columns(include_noise_type)
    model = _make_model(cfg, include_noise_type)
    model.fit(data[x_cols], data["oracle_algorithm"])
    pred = model.predict(data[x_cols])
    report = classification_report(data["oracle_algorithm"], pred, zero_division=0)
    (results_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    classes = sorted(benchmark["algorithm"].unique())
    cm = confusion_matrix(data["oracle_algorithm"], pred, labels=classes)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(results_dir / "confusion_matrix.csv")
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    clf = model.named_steps["classifier"]
    names = x_cols
    if include_noise_type:
        cat_names = list(model.named_steps["preprocess"].named_transformers_["cat"].get_feature_names_out(["noise_type"]))
        names = cat_names + NUMERIC_FEATURES
    importance = pd.DataFrame({"feature": names, "importance": clf.feature_importances_}).sort_values("importance", ascending=False)
    importance.to_csv(results_dir / "feature_importance.csv", index=False)

    samples = build_utility_regression_samples(out_dir, features, benchmark, lambda_value)
    reg = _make_regressor(cfg, include_noise_type)
    reg_cols = _regression_feature_columns(include_noise_type)
    reg.fit(samples[reg_cols], samples["utility_score"])
    samples["predicted_utility"] = reg.predict(samples[reg_cols])
    residuals = samples["predicted_utility"] - samples["utility_score"]
    reg_metrics = pd.DataFrame(
        [
            {
                "lambda": lambda_value,
                "mae": mean_absolute_error(samples["utility_score"], samples["predicted_utility"]),
                "rmse": float(np.sqrt(np.mean(residuals ** 2))),
                "r2": r2_score(samples["utility_score"], samples["predicted_utility"]),
            }
        ]
    )
    reg_metrics.to_csv(results_dir / "utility_regression_metrics.csv", index=False)
    reg_importance = pd.DataFrame(
        {
            "feature": _regression_feature_names(reg, include_noise_type),
            "importance": reg.named_steps["regressor"].feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    reg_importance.to_csv(results_dir / "utility_regression_feature_importance.csv", index=False)

    if skip_plots:
        return
    _plot_matrix(cm, classes, paper_dir / "confusion_matrix.png", "Confusion matrix")
    _plot_matrix(cm_norm, classes, paper_dir / "confusion_matrix_normalized.png", "Normalized confusion matrix", fmt=".2f")
    _plot_bar(importance, paper_dir / "feature_importance.png", "Feature importance")
    fig, ax = plt.subplots(figsize=(7, 5))
    draw = samples.sample(min(len(samples), 6000), random_state=cfg["seed"])
    ax.scatter(draw["utility_score"], draw["predicted_utility"], s=10, alpha=0.35)
    lo = min(draw["utility_score"].min(), draw["predicted_utility"].min())
    hi = max(draw["utility_score"].max(), draw["predicted_utility"].max())
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    ax.set_xlabel("Actual utility")
    ax.set_ylabel("Predicted utility")
    ax.set_title("Predicted vs actual utility")
    fig.tight_layout()
    fig.savefig(paper_dir / "predicted_vs_actual_utility.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=40, color="#12805c", alpha=0.8)
    ax.set_xlabel("Predicted - actual utility")
    ax.set_ylabel("Count")
    ax.set_title("Utility regression residuals")
    fig.tight_layout()
    fig.savefig(paper_dir / "utility_residual_histogram.png", dpi=180)
    plt.close(fig)
    _plot_bar(reg_importance, paper_dir / "utility_regression_feature_importance.png", "Utility regression importance")


def _plot_matrix(matrix, labels, path, title, fmt="d"):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, format(matrix[i, j], fmt), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_bar(df, path, title):
    top = df.head(18).sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance"], color="#3b7ddd")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _method_choices_from_cv(cfg, features, benchmark, labels, folds, include_noise_type):
    y = labels["oracle_algorithm"]
    min_class = y.value_counts().min()
    if min_class >= 2:
        n_splits = max(2, min(int(folds), int(min_class)))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg["seed"])
        split_iter = splitter.split(labels, y)
    else:
        n_splits = max(2, min(int(folds), len(labels)))
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=cfg["seed"])
        split_iter = splitter.split(labels)
    classifier_choices = []
    regression_choices = []
    cv_rows = []
    all_reg_samples = build_utility_regression_samples("", features, benchmark, float(cfg["ml"].get("primary_lambda", 0.25)))

    for fold, (train_i, test_i) in enumerate(split_iter, start=1):
        train_labels = labels.iloc[train_i]
        test_labels = labels.iloc[test_i]
        train = features.merge(train_labels[["noisy_id", "oracle_algorithm"]], on="noisy_id", how="inner")
        test = features.merge(test_labels[["noisy_id", "oracle_algorithm"]], on="noisy_id", how="inner")
        model = _make_model(cfg, include_noise_type)
        cols = _feature_columns(include_noise_type)
        model.fit(train[cols], train["oracle_algorithm"])
        pred = model.predict(test[cols])
        classifier_choices.append(pd.DataFrame({"noisy_id": test["noisy_id"], "algorithm": pred}))

        train_ids = set(train_labels["noisy_id"])
        test_ids = set(test_labels["noisy_id"])
        reg_train = all_reg_samples[all_reg_samples["noisy_id"].isin(train_ids)]
        reg_test = all_reg_samples[all_reg_samples["noisy_id"].isin(test_ids)].copy()
        reg = _make_regressor(cfg, include_noise_type)
        reg_cols = _regression_feature_columns(include_noise_type)
        reg.fit(reg_train[reg_cols], reg_train["utility_score"])
        reg_test["predicted_utility"] = reg.predict(reg_test[reg_cols])
        idx = reg_test.groupby("noisy_id")["predicted_utility"].idxmin()
        reg_choice = reg_test.loc[idx, ["noisy_id", "algorithm"]]
        regression_choices.append(reg_choice)

        for method, choices in [
            ("adaptive_ml", pd.DataFrame({"noisy_id": test["noisy_id"], "algorithm": pred})),
            ("utility_regression_ml", reg_choice),
            ("rule_based_adaptive", _rule_based_choices(features, benchmark, list(test_ids)).rename(columns={"predicted_algorithm": "algorithm"})),
        ]:
            detail = _choice_detail(benchmark, choices, method)
            oracle = labels[labels["noisy_id"].isin(test_ids)][["noisy_id", "oracle_algorithm"]]
            true = oracle.merge(choices, on="noisy_id", how="left")
            p, r, f1, _ = precision_recall_fscore_support(true["oracle_algorithm"], true["algorithm"], average="weighted", zero_division=0)
            summary, merged = _summarize_details(pd.concat([_oracle_detail_from_labels(labels, test_ids), detail], ignore_index=True))
            row = summary[summary["method"] == method].iloc[0].to_dict()
            row.update(
                {
                    "fold": fold,
                    "accuracy": accuracy_score(true["oracle_algorithm"], true["algorithm"]),
                    "precision": p,
                    "recall": r,
                    "f1": f1,
                    "precision_weighted": p,
                    "recall_weighted": r,
                    "f1_weighted": f1,
                }
            )
            cv_rows.append(row)
    return pd.concat(classifier_choices, ignore_index=True), pd.concat(regression_choices, ignore_index=True), pd.DataFrame(cv_rows)


def _oracle_detail_from_labels(labels, test_ids=None):
    data = labels if test_ids is None else labels[labels["noisy_id"].isin(test_ids)]
    return data.rename(
        columns={
            "oracle_algorithm": "algorithm",
            "oracle_error": "centroid_error",
            "oracle_runtime_s": "execution_time_s",
            "oracle_utility_score": "utility_score",
        }
    ).assign(method="oracle", normalized_runtime=0.0)[
        ["method", "noisy_id", "image_id", "noise_type", "noise_level", "algorithm", "centroid_error", "execution_time_s", "normalized_runtime", "utility_score"]
    ]


def _significance(details):
    pivot = details.pivot_table(index="noisy_id", columns="method", values="centroid_error", aggfunc="first")
    runtime_pivot = details.pivot_table(index="noisy_id", columns="method", values="execution_time_s", aggfunc="first")
    pairs = [
        ("adaptive_ml", "static_cog"),
        ("utility_regression_ml", "static_cog"),
    ]
    rows = []
    for a, b in pairs:
        if a not in pivot or b not in pivot:
            continue
        data = pivot[[a, b]].dropna()
        if data.empty:
            continue
        diff = data[a] - data[b]
        try:
            t_p = ttest_rel(data[a], data[b]).pvalue
        except Exception:
            t_p = np.nan
        try:
            w_p = wilcoxon(data[a], data[b]).pvalue if np.any(diff != 0) else 1.0
        except Exception:
            w_p = np.nan
        runtime_data = runtime_pivot[[a, b]].dropna() if a in runtime_pivot and b in runtime_pivot else pd.DataFrame()
        mean_runtime_a = runtime_data[a].mean() if not runtime_data.empty else np.nan
        mean_runtime_b = runtime_data[b].mean() if not runtime_data.empty else np.nan
        runtime_improvement = (
            100.0 * (mean_runtime_b - mean_runtime_a) / max(mean_runtime_b, 1e-12)
            if not runtime_data.empty
            else np.nan
        )
        rows.append(
            {
                "method_a": a,
                "method_b": b,
                "paired_samples": len(data),
                "mean_error_method_a": data[a].mean(),
                "mean_error_method_b": data[b].mean(),
                "mean_difference": diff.mean(),
                "percentage_improvement": 100.0 * (data[b].mean() - data[a].mean()) / max(data[b].mean(), 1e-12),
                "mean_runtime_s_method_a": mean_runtime_a,
                "mean_runtime_s_method_b": mean_runtime_b,
                "percentage_runtime_improvement": runtime_improvement,
                "paired_ttest_pvalue": t_p,
                "wilcoxon_pvalue": w_p,
                "cohens_d": diff.mean() / max(diff.std(ddof=1), 1e-12),
            }
        )
    return pd.DataFrame(rows)


def _runtime_report(benchmark):
    b = _valid_benchmark(benchmark).copy()
    b["runtime_ms"] = b["execution_time_s"] * 1000.0
    return (
        b.groupby("algorithm")["runtime_ms"]
        .agg(
            runs="count",
            average_runtime_ms="mean",
            median_runtime_ms="median",
            std_runtime_ms="std",
            min_runtime_ms="min",
            max_runtime_ms="max",
            p90_runtime_ms=lambda x: x.quantile(0.90),
            p95_runtime_ms=lambda x: x.quantile(0.95),
            p99_runtime_ms=lambda x: x.quantile(0.99),
        )
        .reset_index()
    )


def _noise_wise(details):
    return (
        details.groupby(["noise_type", "noise_level", "method"])
        .agg(
            average_error=("centroid_error", "mean"),
            median_error=("centroid_error", "median"),
            maximum_error=("centroid_error", "max"),
            average_runtime_s=("execution_time_s", "mean"),
            average_utility_score=("utility_score", "mean"),
        )
        .reset_index()
    )


def _make_ablation_model(cfg, numeric_features, include_noise_type):
    transformers = [("num", "passthrough", numeric_features)]
    if include_noise_type:
        transformers.insert(0, ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES))
    preprocess = ColumnTransformer(transformers)
    if cfg.get("ml", {}).get("model", "random_forest") == "decision_tree":
        classifier = DecisionTreeClassifier(max_depth=6, random_state=cfg["seed"])
    else:
        classifier = RandomForestClassifier(
            n_estimators=int(cfg.get("ml", {}).get("classifier_trees", 160)),
            max_depth=10,
            min_samples_leaf=2,
            random_state=cfg["seed"],
            n_jobs=1,
        )
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def _ablation_columns(include_noise_type, numeric_features):
    cols = []
    if include_noise_type:
        cols.extend(CATEGORICAL_FEATURES)
    cols.extend(numeric_features)
    return cols


def _feature_ablation_study(out_dir, cfg, features, benchmark, labels, folds, include_noise_type, skip_plots):
    results = Path(out_dir) / "results"
    paper = ensure_dir(results / "paper_figures")
    y = labels["oracle_algorithm"]
    min_class = y.value_counts().min()
    if min_class >= 2:
        n_splits = max(2, min(int(folds), int(min_class)))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg["seed"])
        split_iter = splitter.split(labels, y)
    else:
        n_splits = max(2, min(int(folds), len(labels)))
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=cfg["seed"])
        split_iter = splitter.split(labels)

    rows = []
    split_list = list(split_iter)
    for variant, removed in ABLATION_GROUPS.items():
        numeric = [col for col in NUMERIC_FEATURES if col not in set(removed)]
        x_cols = _ablation_columns(include_noise_type, numeric)
        for fold, (train_i, test_i) in enumerate(split_list, start=1):
            train_labels = labels.iloc[train_i]
            test_labels = labels.iloc[test_i]
            train = features.merge(train_labels[["noisy_id", "oracle_algorithm"]], on="noisy_id", how="inner")
            test = features.merge(test_labels[["noisy_id", "oracle_algorithm"]], on="noisy_id", how="inner")
            model = _make_ablation_model(cfg, numeric, include_noise_type)
            model.fit(train[x_cols], train["oracle_algorithm"])
            pred = model.predict(test[x_cols])
            choices = pd.DataFrame({"noisy_id": test["noisy_id"], "algorithm": pred})
            detail = _choice_detail(benchmark, choices, "adaptive_ml")
            summary, _ = _summarize_details(
                pd.concat([_oracle_detail_from_labels(labels, set(test_labels["noisy_id"])), detail], ignore_index=True)
            )
            method_summary = summary[summary["method"] == "adaptive_ml"].iloc[0]
            rows.append(
                {
                    "variant": variant,
                    "removed_features": ", ".join(removed) if removed else "none",
                    "fold": fold,
                    "accuracy": accuracy_score(test["oracle_algorithm"], pred),
                    "oracle_gap_mean": method_summary["oracle_gap_mean"],
                    "oracle_gap_median": method_summary["oracle_gap_median"],
                    "average_error": method_summary["average_error"],
                }
            )
    fold_results = pd.DataFrame(rows)
    summary = (
        fold_results.groupby(["variant", "removed_features"])
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            oracle_gap_mean=("oracle_gap_mean", "mean"),
            oracle_gap_std=("oracle_gap_mean", "std"),
            oracle_gap_median_mean=("oracle_gap_median", "mean"),
            average_error_mean=("average_error", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(results / "feature_ablation_results.csv", index=False)

    if not skip_plots and not summary.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        plot_df = summary.sort_values("variant")
        axes[0].bar(plot_df["variant"], plot_df["accuracy_mean"], yerr=plot_df["accuracy_std"].fillna(0.0), color="#3b7ddd")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_title("Feature ablation: accuracy")
        axes[0].tick_params(axis="x", rotation=25)
        axes[1].bar(plot_df["variant"], plot_df["oracle_gap_mean"], yerr=plot_df["oracle_gap_std"].fillna(0.0), color="#c65f38")
        axes[1].set_ylabel("Mean oracle gap (px)")
        axes[1].set_title("Feature ablation: oracle gap")
        axes[1].tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(paper / "feature_ablation_plot.png", dpi=180)
        fig.savefig(results / "feature_ablation_plot.png", dpi=180)
        plt.close(fig)
    return summary


def _write_feature_analysis(out_dir):
    results = Path(out_dir) / "results"
    path = results / "feature_importance.csv"
    if not path.exists():
        return
    importance = pd.read_csv(path).sort_values("importance", ascending=False)
    top = importance.head(10)
    lines = [
        "# Feature Importance Analysis",
        "",
        "This report interprets the top image-quality features used by the adaptive centroid selector in physical star-tracker terms.",
        "",
        "## Top 10 Features",
        "",
    ]
    for i, row in enumerate(top.itertuples(index=False), start=1):
        feature = str(row.feature)
        explanation = FEATURE_DISCUSSION.get(
            feature,
            "This feature contributes empirical separation between image conditions that favor different centroiding algorithms.",
        )
        lines.append("{}. `{}`: importance {:.6f}. {}".format(i, feature, float(row.importance), explanation))
    lines.extend(
        [
            "",
            "## Physical Interpretation",
            "",
            "Blur features such as variance of Laplacian, blob eccentricity, and elongation ratio are physically tied to spacecraft motion and defocus. Directional blur spreads the point-spread function over multiple pixels, changing the bias and variance of COG, weighted centroiding, and iterative refinement.",
            "",
            "SNR-related features such as estimated SNR, peak-to-background ratio, star brightness, and local background standard deviation capture whether the star signal is strong relative to shot noise and sensor/background noise. Faint stars near the detection threshold produce less stable intensity moments and increase centroid error.",
            "",
            "Connected-component features separate a single compact stellar blob from fragmented or multi-source windows. Cosmic-ray streaks, clustered hot pixels, and dead-pixel masks can create additional components or distort the largest component, which explains why component count and component area can influence algorithm choice.",
            "",
            "Cosmic rays and hot pixels introduce sparse, high-intensity artifacts that can pull COG away from the true centroid. Dynamic range, saturated pixel count, bright pixel ratio, and hot pixel count are therefore useful indicators of asymmetric contamination.",
            "",
            "Background noise and illumination gradients alter the local baseline around the star. These effects degrade centroiding by changing the effective weights assigned to pixels, especially for algorithms that rely directly on image intensity.",
            "",
            "Overall, the feature ranking provides an explainable link between simulated spaceborne noise mechanisms and the measured centroid error of each algorithm.",
        ]
    )
    (results / "feature_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def _write_paper_results_summary(out_dir, comparison, oracle_gap, stats, cv_summary, ablation):
    results = Path(out_dir) / "results"
    static = comparison[comparison["method"].isin(["static_cog", "static_weighted", "static_iterative", "static_gaussian_fit"])]
    adaptive = comparison[comparison["method"].isin(["adaptive_ml", "utility_regression_ml", "rule_based_adaptive"])]
    oracle = comparison[comparison["method"] == "oracle"]
    best_static = static.sort_values("average_error").iloc[0] if not static.empty else None
    best_adaptive = adaptive.sort_values("average_error").iloc[0] if not adaptive.empty else None
    fastest = comparison.sort_values("average_runtime_ms").iloc[0] if not comparison.empty else None
    closest = oracle_gap[oracle_gap["method"] != "oracle"].sort_values("oracle_gap_mean").iloc[0] if not oracle_gap.empty else None

    def _sig_line(method):
        row = stats[(stats["method_a"] == method) & (stats["method_b"] == "static_cog")]
        if row.empty:
            return "- `{}` vs `static_cog`: not available.".format(method)
        r = row.iloc[0]
        return "- `{}` vs `static_cog`: mean-error improvement {:.2f}%, runtime improvement {:.2f}%, paired t-test p={:.3g}, Wilcoxon p={:.3g}, Cohen's d={:.3g}.".format(
            method,
            r["percentage_improvement"],
            r.get("percentage_runtime_improvement", np.nan),
            r["paired_ttest_pvalue"],
            r["wilcoxon_pvalue"],
            r["cohens_d"],
        )

    lines = [
        "# Paper Results Summary",
        "",
        "## Key Findings",
    ]
    if best_adaptive is not None:
        lines.append("- Best adaptive method by mean error: `{}` at {:.4f} px.".format(best_adaptive["method"], best_adaptive["average_error"]))
    if best_static is not None:
        lines.append("- Best static method by mean error: `{}` at {:.4f} px.".format(best_static["method"], best_static["average_error"]))
    if not oracle.empty:
        lines.append("- Oracle lower bound: {:.4f} px mean error.".format(oracle.iloc[0]["average_error"]))
    lines.extend(
        [
            "",
            "## Runtime Findings",
            "- Fastest evaluated method: `{}` at {:.4f} ms average runtime.".format(fastest["method"], fastest["average_runtime_ms"]) if fastest is not None else "- Runtime summary unavailable.",
            "- The error-runtime Pareto plot summarizes the cost of each method in milliseconds versus centroid accuracy in pixels.",
            "- For CubeSat-class processors, the preferred adaptive method is not necessarily the lowest-error point; it is the method that approaches oracle accuracy without excessive runtime.",
            "",
            "## Oracle Findings",
        ]
    )
    if closest is not None:
        lines.append("- Closest non-oracle method: `{}` with mean oracle gap {:.4f} px.".format(closest["method"], closest["oracle_gap_mean"]))
        lines.append("- `{}` is within 0.5 px of oracle for {:.2f}% of samples and within 1.0 px for {:.2f}%.".format(closest["method"], closest["within_0p5_px_percent"], closest["within_1p0_px_percent"]))
    lines.extend(
        [
            "",
            "## Adaptive vs Static Findings",
            _sig_line("adaptive_ml"),
            _sig_line("utility_regression_ml"),
            "",
            "## Cross-Validation Evidence",
        ]
    )
    if not cv_summary.empty:
        for row in cv_summary.itertuples(index=False):
            lines.append("- `{}`: accuracy {}, oracle gap mean {}.".format(row.method, getattr(row, "accuracy", "n/a"), getattr(row, "oracle_gap_mean", "n/a")))
    lines.extend(["", "## Feature Ablation"])
    if not ablation.empty:
        current = ablation[ablation["variant"] == "A_current_features"]
        if not current.empty:
            base_acc = float(current.iloc[0]["accuracy_mean"])
            base_gap = float(current.iloc[0]["oracle_gap_mean"])
            lines.append("- Full feature set: accuracy {:.4f}, mean oracle gap {:.4f} px.".format(base_acc, base_gap))
        for row in ablation[ablation["variant"] != "A_current_features"].itertuples(index=False):
            lines.append("- `{}`: accuracy {:.4f}, mean oracle gap {:.4f} px.".format(row.variant, row.accuracy_mean, row.oracle_gap_mean))
    lines.extend(
        [
            "",
            "## Limitations",
            "- Results are based on simulated star windows and should be validated against hardware-in-the-loop or flight-like imagery.",
            "- Oracle labels can be weak when algorithms have nearly identical centroid errors.",
            "- Runtime measurements depend on the local CPU and Python implementation.",
            "- Statistical significance indicates repeatability within this synthetic benchmark, not guaranteed flight performance.",
            "",
            "## Future Work",
            "- Validate on real detector data with calibrated radiation and motion-blur artifacts.",
            "- Evaluate embedded implementations with fixed-point arithmetic and flight processor timing.",
            "- Extend the study to multi-star fields and attitude-estimation-level error propagation.",
            "",
            "## Concise Conclusion",
            "The validation results quantify whether lightweight adaptive algorithm selection approaches oracle behavior while remaining computationally practical. The strongest evidence for the paper claim is the combination of paired statistical testing, oracle-gap analysis, and the error-runtime Pareto frontier, rather than classifier accuracy alone.",
        ]
    )
    (results / "paper_results_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _print_publication_terminal_summary(results, cv_summary, stats, oracle_gap, pareto_data, ablation):
    print("\n5-fold cross-validation summary:")
    cv_cols = [col for col in ["method", "accuracy", "precision", "recall", "f1", "average_error", "oracle_gap_mean"] if col in cv_summary]
    if cv_cols:
        print(cv_summary[cv_cols].to_string(index=False))

    print("\nStatistical significance summary:")
    stat_cols = [
        "method_a",
        "method_b",
        "paired_samples",
        "percentage_improvement",
        "percentage_runtime_improvement",
        "paired_ttest_pvalue",
        "wilcoxon_pvalue",
        "cohens_d",
    ]
    stat_cols = [col for col in stat_cols if col in stats]
    if stat_cols and not stats.empty:
        print(stats[stat_cols].to_string(index=False, float_format=lambda value: "{:.6g}".format(value)))
    else:
        print("No paired statistical comparisons were available.")

    print("\nOracle gap summary:")
    gap_cols = [col for col in ["method", "oracle_gap_mean", "oracle_gap_median", "oracle_gap_p90", "within_0p5_px_percent", "within_1p0_px_percent"] if col in oracle_gap]
    if gap_cols:
        print(oracle_gap[gap_cols].to_string(index=False, float_format=lambda value: "{:.6g}".format(value)))

    print("\nError-runtime Pareto data:")
    if not pareto_data.empty:
        print(pareto_data[["method", "average_runtime_ms", "average_error", "oracle_gap_mean"]].to_string(index=False, float_format=lambda value: "{:.6g}".format(value)))

    print("\nFeature ablation summary:")
    ablation_cols = [col for col in ["variant", "accuracy_mean", "average_error_mean", "oracle_gap_mean"] if col in ablation]
    if ablation_cols and not ablation.empty:
        print(ablation[ablation_cols].to_string(index=False, float_format=lambda value: "{:.6g}".format(value)))

    required = [
        "cross_validation_summary.csv",
        "statistical_significance.csv",
        "oracle_gap_analysis.csv",
        "oracle_gap_histogram.png",
        "oracle_gap_boxplot.png",
        "error_runtime_pareto.png",
        "error_runtime_pareto_data.csv",
        "feature_ablation_results.csv",
        "feature_ablation_plot.png",
        "feature_analysis.md",
        "paper_results_summary.md",
    ]
    print("\nPublication output checklist:")
    for name in required:
        path = Path(results) / name
        status = "OK" if path.exists() and path.stat().st_size > 0 else "MISSING"
        print("{:<36} {}".format(name, status))


def _plots(out_dir, details, comparison, runtime_report, noise_perf, skip_plots):
    if skip_plots:
        return
    paper = ensure_dir(Path(out_dir) / "results" / "paper_figures")
    results = paper.parent
    adaptive = details[details["method"].isin(["adaptive_ml", "utility_regression_ml", "rule_based_adaptive", "static_cog", "oracle"])]
    fig, ax = plt.subplots(figsize=(7, 5))
    for method, group in adaptive.groupby("method"):
        ax.hist(group["oracle_gap"], bins=35, alpha=0.45, label=method)
    ax.set_xlabel("Error gap to oracle (pixels)")
    ax.set_ylabel("Count")
    ax.set_title("Oracle gap distribution")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(paper / "oracle_gap_histogram.png", dpi=180)
    fig.savefig(results / "oracle_gap_histogram.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    box_methods = [m for m in METHOD_ORDER if m in set(details["method"])]
    ax.boxplot([details[details["method"] == m]["oracle_gap"].dropna() for m in box_methods], labels=box_methods, showfliers=False)
    ax.tick_params(axis="x", rotation=35)
    ax.set_ylabel("Error gap to oracle (pixels)")
    ax.set_title("Oracle gap by method")
    fig.tight_layout()
    fig.savefig(paper / "oracle_gap_boxplot.png", dpi=180)
    fig.savefig(results / "oracle_gap_boxplot.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    pareto = comparison[comparison["method"].isin(PARETO_METHODS)].copy()
    pareto["method_order"] = pareto["method"].map({method: i for i, method in enumerate(PARETO_METHODS)})
    pareto = pareto.sort_values("method_order").drop(columns=["method_order"])
    ax.scatter(pareto["average_runtime_ms"], pareto["average_error"], s=90, color="#1f77b4")
    for _, row in pareto.iterrows():
        ax.annotate(row["method"], (row["average_runtime_ms"], row["average_error"]))
    ax.set_xlabel("Average runtime (ms)")
    ax.set_ylabel("Average centroid error (pixels)")
    ax.set_title("Error/runtime Pareto frontier")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(paper / "error_runtime_pareto.png", dpi=180)
    fig.savefig(results / "error_runtime_pareto.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    runtime_report.sort_values("average_runtime_ms").plot.bar(x="algorithm", y="average_runtime_ms", ax=ax, legend=False, color="#6666aa")
    ax.set_ylabel("Average runtime (ms)")
    ax.set_title("Runtime by algorithm")
    fig.tight_layout()
    fig.savefig(paper / "runtime_by_algorithm.png", dpi=180)
    plt.close(fig)

    err_type = noise_perf.groupby(["noise_type", "method"])["average_error"].mean().reset_index()
    pivot = err_type.pivot(index="noise_type", columns="method", values="average_error")
    pivot.plot(kind="bar", figsize=(10, 5))
    plt.ylabel("Average error (pixels)")
    plt.title("Error by noise type")
    plt.tight_layout()
    plt.savefig(paper / "error_by_noise_type.png", dpi=180)
    plt.close()

    err_level = noise_perf.groupby(["noise_level", "method"])["average_error"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, group in err_level.groupby("method"):
        ax.plot(group["noise_level"], group["average_error"], marker="o", label=method)
    ax.set_xlabel("Noise level")
    ax.set_ylabel("Average error (pixels)")
    ax.set_title("Error by noise level")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(paper / "error_by_noise_level.png", dpi=180)
    plt.close(fig)

    best = noise_perf.sort_values("average_error").groupby("noise_type").first().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(best["noise_type"], best["average_error"], color="#448855")
    ax.set_xticklabels(best["noise_type"], rotation=35, ha="right")
    for i, row in best.iterrows():
        ax.text(i, row["average_error"], row["method"], ha="center", va="bottom", fontsize=8, rotation=90)
    ax.set_ylabel("Best average error")
    ax.set_title("Best method by noise type")
    fig.tight_layout()
    fig.savefig(paper / "best_algorithm_by_noise_type.png", dpi=180)
    plt.close(fig)

    heat = noise_perf.sort_values("average_error").groupby(["noise_type", "noise_level"]).first().reset_index()
    methods = {m: i for i, m in enumerate(sorted(heat["method"].unique()))}
    mat = heat.pivot(index="noise_type", columns="noise_level", values="method").replace(methods)
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(mat.values.astype(float), aspect="auto", cmap="tab20")
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns)
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index)
    ax.set_title("Best method heatmap")
    fig.colorbar(im, ax=ax, ticks=list(methods.values()), label="method id")
    fig.tight_layout()
    fig.savefig(paper / "best_algorithm_heatmap.png", dpi=180)
    plt.close(fig)


def _write_summary(out_dir, cfg, benchmark, comparison, oracle_gap, stats, runtime_report, cv_summary):
    results = Path(out_dir) / "results"
    b = _valid_benchmark(benchmark)
    base_images = b["image_id"].nunique()
    noisy_images = b["noisy_id"].nunique()
    noise_types = b["noise_type"].nunique()
    noise_levels = b["noise_level"].nunique()
    fastest = runtime_report.sort_values("average_runtime_ms").iloc[0]
    slowest = runtime_report.sort_values("average_runtime_ms").iloc[-1]
    static = comparison[comparison["method"].str.startswith("static_")]
    adaptive = comparison[comparison["method"].isin(["adaptive_ml", "utility_regression_ml", "rule_based_adaptive"])]
    best_static = static.sort_values("average_error").iloc[0] if not static.empty else None
    best_adaptive = adaptive.sort_values("average_error").iloc[0] if not adaptive.empty else None
    oracle = comparison[comparison["method"] == "oracle"].iloc[0]
    closest = oracle_gap[oracle_gap["method"] != "oracle"].sort_values("oracle_gap_mean").iloc[0]
    sig = stats[(stats["method_a"] == "adaptive_ml") & (stats["method_b"] == "static_cog")]
    p_text = "not available" if sig.empty else "t-test p={:.3g}, Wilcoxon p={:.3g}".format(sig.iloc[0]["paired_ttest_pvalue"], sig.iloc[0]["wilcoxon_pvalue"])
    gf = runtime_report[runtime_report["algorithm"] == "gaussian_fit"]
    cog = runtime_report[runtime_report["algorithm"] == "cog"]
    weighted = runtime_report[runtime_report["algorithm"] == "weighted"]
    slowdown = ""
    if not gf.empty:
        if not cog.empty:
            slowdown += "- gaussian_fit slowdown vs COG: {:.1f}x\n".format(gf.iloc[0]["average_runtime_ms"] / max(cog.iloc[0]["average_runtime_ms"], 1e-12))
        if not weighted.empty:
            slowdown += "- gaussian_fit slowdown vs Weighted: {:.1f}x\n".format(gf.iloc[0]["average_runtime_ms"] / max(weighted.iloc[0]["average_runtime_ms"], 1e-12))
    text = [
        "# StarTrackerBench Experiment Summary",
        "",
        "## A. Dataset Summary",
        "- Base images: {}".format(base_images),
        "- Noise types: {}".format(noise_types),
        "- Noise levels: {}".format(noise_levels),
        "- Noisy images: {}".format(noisy_images),
        "- Algorithms: {}".format(b["algorithm"].nunique()),
        "- Total centroid evaluations: {}".format(len(b)),
        "",
        "## B. Runtime Summary",
        "- Fastest algorithm: {} ({:.4f} ms)".format(fastest["algorithm"], fastest["average_runtime_ms"]),
        "- Slowest algorithm: {} ({:.4f} ms)".format(slowest["algorithm"], slowest["average_runtime_ms"]),
        slowdown.strip(),
        "",
        "## C. Accuracy Summary",
        "- Best static method: {} ({:.4f} px)".format(best_static["method"], best_static["average_error"]) if best_static is not None else "- Best static method: unavailable",
        "- Best adaptive method: {} ({:.4f} px)".format(best_adaptive["method"], best_adaptive["average_error"]) if best_adaptive is not None else "- Best adaptive method: unavailable",
        "- Oracle error: {:.4f} px".format(oracle["average_error"]),
        "- Adaptive-vs-static improvement: {:.2f}%".format(best_adaptive["improvement_vs_static_cog_percent"]) if best_adaptive is not None else "",
        "",
        "## D. Oracle Gap Summary",
        "- Closest non-oracle method: {} (mean gap {:.4f} px)".format(closest["method"], closest["oracle_gap_mean"]),
        "- Within 0.5 px of oracle: {:.2f}%".format(closest["within_0p5_px_percent"]),
        "- Within 1.0 px of oracle: {:.2f}%".format(closest["within_1p0_px_percent"]),
        "",
        "## E. Statistical Significance Summary",
        "- adaptive_ml vs static_cog: {}".format(p_text),
        "",
        "## F. Key Research Observations",
        "- Utility-aware and classifier-based adaptive selectors are evaluated against static and oracle baselines on identical samples.",
        "- Oracle gap metrics quantify how close each lightweight selector gets to the theoretical best algorithm choice.",
        "- Pareto plots expose whether accuracy gains justify runtime cost for resource-constrained CubeSat star trackers.",
        "- Fast and selective Gaussian modes support rapid iteration without repeatedly paying the full Gaussian-fit cost.",
    ]
    (results / "experiment_summary.md").write_text("\n".join([line for line in text if line is not None]), encoding="utf-8")


def generate_research_reports(out_dir, cfg, features, benchmark, cv_folds=5, lambda_value=0.25, skip_plots=False):
    out_dir = Path(out_dir)
    results = ensure_dir(out_dir / "results")
    paper = ensure_dir(results / "paper_figures")
    benchmark = _add_runtime_and_utility(benchmark, lambda_value)
    labels = _oracle_labels(benchmark)
    include_noise_type = cfg.get("ml", {}).get("primary_mode", "mode_b") == "mode_a"
    clf_choices, reg_choices, cv_results = _method_choices_from_cv(cfg, features, benchmark, labels, cv_folds, include_noise_type)
    cv_results.to_csv(results / "cross_validation_results.csv", index=False)
    metric_cols = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "average_error",
        "average_runtime_s",
        "average_utility_score",
        "oracle_gap_mean",
        "oracle_gap_median",
    ]
    summary_rows = []
    for method, group in cv_results.groupby("method"):
        row = {"method": method}
        for col in metric_cols:
            if col in group:
                row[col] = "{:.6g} +/- {:.6g}".format(group[col].mean(), group[col].std(ddof=0))
                continue
                row[col] = "{:.6g} ± {:.6g}".format(group[col].mean(), group[col].std(ddof=0))
        summary_rows.append(row)
    cv_summary = pd.DataFrame(summary_rows)
    cv_summary.to_csv(results / "cross_validation_summary.csv", index=False)

    details = [_oracle_detail_from_labels(labels)]
    for algorithm in STATIC_ALGORITHMS:
        choices = _static_choices(benchmark, algorithm)
        if not choices.empty:
            details.append(_choice_detail(benchmark, choices, "static_{}".format(algorithm)))
    details.append(_choice_detail(benchmark, _rule_based_choices(features, benchmark, list(labels["noisy_id"])).rename(columns={"predicted_algorithm": "algorithm"}), "rule_based_adaptive"))
    details.append(_choice_detail(benchmark, clf_choices, "adaptive_ml"))
    details.append(_choice_detail(benchmark, reg_choices, "utility_regression_ml"))
    detail = pd.concat([d for d in details if not d.empty], ignore_index=True)
    comparison, detailed = _summarize_details(detail)
    comparison.to_csv(results / "adaptive_selector_comparison.csv", index=False)
    pareto_data = comparison[comparison["method"].isin(PARETO_METHODS)][
        ["method", "average_runtime_ms", "average_runtime_s", "average_error", "oracle_gap_mean"]
    ].copy()
    pareto_data["method_order"] = pareto_data["method"].map({method: i for i, method in enumerate(PARETO_METHODS)})
    pareto_data = pareto_data.sort_values("method_order").drop(columns=["method_order"])
    pareto_data.to_csv(results / "error_runtime_pareto_data.csv", index=False)
    pareto_data.to_csv(results / "error_runtime_pareto.csv", index=False)
    detailed.to_csv(results / "oracle_gap_detail.csv", index=False)
    oracle_gap_cols = [
        "method",
        "oracle_gap_mean",
        "oracle_gap_median",
        "oracle_gap_std",
        "oracle_gap_p90",
        "oracle_gap_p95",
        "oracle_gap_max",
        "within_0p1_px_percent",
        "within_0p5_px_percent",
        "within_1p0_px_percent",
        "within_2p0_px_percent",
        "sample_count",
    ]
    comparison[oracle_gap_cols].to_csv(results / "oracle_gap_summary.csv", index=False)
    comparison[oracle_gap_cols].to_csv(results / "oracle_gap_analysis.csv", index=False)
    stats = _significance(detailed)
    stats.to_csv(results / "statistical_significance.csv", index=False)
    noise_perf = _noise_wise(detail)
    noise_perf.to_csv(results / "noise_wise_method_performance.csv", index=False)
    runtime_report = _runtime_report(benchmark)
    runtime_report.to_csv(results / "runtime_benchmark_report.csv", index=False)
    runtime_report.to_csv(results / "centroid_timing.csv", index=False)
    _train_full_diagnostics(out_dir, cfg, features, benchmark, labels, include_noise_type, lambda_value, skip_plots)
    _plots(out_dir, detailed, comparison, runtime_report, noise_perf, skip_plots)
    ablation = _feature_ablation_study(out_dir, cfg, features, benchmark, labels, cv_folds, include_noise_type, skip_plots)
    _write_feature_analysis(out_dir)
    _write_paper_results_summary(out_dir, comparison, comparison[oracle_gap_cols], stats, cv_summary, ablation)
    _write_summary(out_dir, cfg, benchmark, comparison, comparison[oracle_gap_cols], stats, runtime_report, cv_summary)
    _print_publication_terminal_summary(results, cv_summary, stats, comparison[oracle_gap_cols], pareto_data, ablation)
    return comparison
