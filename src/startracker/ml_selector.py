from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    r2_score,
    mean_absolute_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from .utils import ensure_dir


NUMERIC_FEATURES = [
    "noise_level",
    "mean_intensity",
    "variance",
    "estimated_snr",
    "hot_pixel_count",
    "blob_size",
    "star_brightness",
    "background_noise",
    "background_level",
    "variance_of_laplacian",
    "image_contrast",
    "bright_pixel_ratio",
    "connected_component_count",
    "mean_component_area",
    "largest_component_area",
    "blob_eccentricity",
    "blob_elongation_ratio",
    "local_background_std",
    "peak_to_background_ratio",
    "dynamic_range",
    "saturated_pixel_count",
]
CATEGORICAL_FEATURES = ["noise_type"]
STATIC_ALGORITHMS = ["cog", "weighted", "iterative", "gaussian_fit"]
ALGORITHM_FEATURES = ["algorithm"]


def _make_model(cfg, include_noise_type):
    model_name = cfg.get("ml", {}).get("model", "random_forest")
    if model_name == "decision_tree":
        classifier = DecisionTreeClassifier(max_depth=6, random_state=cfg["seed"])
    else:
        classifier = RandomForestClassifier(
            n_estimators=int(cfg.get("ml", {}).get("classifier_trees", 160)),
            max_depth=10,
            min_samples_leaf=2,
            random_state=cfg["seed"],
            n_jobs=1,
        )

    transformers = [("num", "passthrough", NUMERIC_FEATURES)]
    if include_noise_type:
        transformers.insert(0, ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES))
    preprocess = ColumnTransformer(transformers)
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def _feature_columns(include_noise_type):
    if include_noise_type:
        return CATEGORICAL_FEATURES + NUMERIC_FEATURES
    return NUMERIC_FEATURES


def _feature_names(model, include_noise_type):
    if include_noise_type:
        cat_names = list(
            model.named_steps["preprocess"]
            .named_transformers_["cat"]
            .get_feature_names_out(CATEGORICAL_FEATURES)
        )
        return cat_names + NUMERIC_FEATURES
    return NUMERIC_FEATURES


def build_utility_labels(out_dir, cfg, benchmark):
    lambdas = cfg.get("ml", {}).get("utility_lambdas", [0.0, 0.1, 0.25, 0.5, 1.0])
    rows = []
    runtime = benchmark["execution_time_s"]
    runtime_min = float(runtime.min())
    runtime_span = float(runtime.max() - runtime_min) or 1.0
    scored = benchmark.copy()
    scored["normalized_runtime"] = (scored["execution_time_s"] - runtime_min) / runtime_span

    for lambda_value in lambdas:
        temp = scored.copy()
        temp["lambda"] = float(lambda_value)
        temp["utility_score"] = temp["centroid_error"] + float(lambda_value) * temp["normalized_runtime"]
        idx = temp.groupby("noisy_id")["utility_score"].idxmin()
        best = temp.loc[
            idx,
            [
                "noisy_id",
                "lambda",
                "algorithm",
                "centroid_error",
                "execution_time_s",
                "normalized_runtime",
                "utility_score",
            ],
        ]
        best = best.rename(
            columns={
                "algorithm": "target_algorithm",
                "centroid_error": "target_error",
                "execution_time_s": "target_runtime_s",
            }
        )
        rows.append(best)

    labels = pd.concat(rows, ignore_index=True)
    labels.to_csv(Path(out_dir) / "results" / "utility_labels.csv", index=False)
    return labels


def _train_one_variant(cfg, features, labels_for_lambda, include_noise_type, mode_name):
    data = features.merge(labels_for_lambda, on="noisy_id", how="inner")
    x = data[_feature_columns(include_noise_type)]
    y = data["target_algorithm"]
    stratify = y if y.value_counts().min() >= 2 else None
    train_idx, test_idx = train_test_split(
        data.index,
        test_size=cfg.get("ml", {}).get("test_size", 0.30),
        random_state=cfg["seed"],
        stratify=stratify,
    )
    train = data.loc[train_idx]
    test = data.loc[test_idx]
    model = _make_model(cfg, include_noise_type)
    model.fit(train[_feature_columns(include_noise_type)], train["target_algorithm"])
    pred = model.predict(test[_feature_columns(include_noise_type)])

    precision, recall, f1, _ = precision_recall_fscore_support(
        test["target_algorithm"], pred, average="weighted", zero_division=0
    )
    metrics = {
        "mode": mode_name,
        "lambda": float(labels_for_lambda["lambda"].iloc[0]),
        "accuracy": accuracy_score(test["target_algorithm"], pred),
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "test_samples": len(test),
    }
    predictions = test.copy()
    predictions["predicted_algorithm"] = pred
    return model, metrics, predictions


def _rows_for_choices(benchmark, choice_df, choice_col, method_name, lambda_value, mode_name):
    chosen = benchmark.merge(
        choice_df[["noisy_id", choice_col]],
        left_on=["noisy_id", "algorithm"],
        right_on=["noisy_id", choice_col],
        how="inner",
    )
    return pd.DataFrame(
        [
            {
                "mode": mode_name,
                "lambda": lambda_value,
                "method": method_name,
                "average_error": chosen["centroid_error"].mean(),
                "maximum_error": chosen["centroid_error"].max(),
                "average_runtime_s": chosen["execution_time_s"].mean(),
                "maximum_runtime_s": chosen["execution_time_s"].max(),
                "average_utility_score": (
                    chosen["centroid_error"] + float(lambda_value) * chosen["normalized_runtime"]
                ).mean(),
                "sample_count": len(chosen),
            }
        ]
    )


def _oracle_row(labels_for_lambda, test_ids, mode_name, lambda_value):
    oracle = labels_for_lambda[labels_for_lambda["noisy_id"].isin(test_ids)]
    return {
        "mode": mode_name,
        "lambda": lambda_value,
        "method": "oracle",
        "average_error": oracle["target_error"].mean(),
        "maximum_error": oracle["target_error"].max(),
        "average_runtime_s": oracle["target_runtime_s"].mean(),
        "maximum_runtime_s": oracle["target_runtime_s"].max(),
        "average_utility_score": oracle["utility_score"].mean(),
        "sample_count": len(oracle),
    }


def _static_row(benchmark, test_ids, algorithm, mode_name, lambda_value):
    rows = benchmark[(benchmark["noisy_id"].isin(test_ids)) & (benchmark["algorithm"] == algorithm)]
    if rows.empty:
        return None
    return {
        "mode": mode_name,
        "lambda": lambda_value,
        "method": "static_{}".format(algorithm),
        "average_error": rows["centroid_error"].mean(),
        "maximum_error": rows["centroid_error"].max(),
        "average_runtime_s": rows["execution_time_s"].mean(),
        "maximum_runtime_s": rows["execution_time_s"].max(),
        "average_utility_score": (
            rows["centroid_error"] + float(lambda_value) * rows["normalized_runtime"]
        ).mean(),
        "sample_count": len(rows),
    }


def _rule_based_choices(features, benchmark, test_ids):
    subset = features[features["noisy_id"].isin(test_ids)].copy()
    if subset.empty:
        return pd.DataFrame(columns=["noisy_id", "predicted_algorithm"])
    blur_threshold = subset["variance_of_laplacian"].quantile(0.30)
    sharp_threshold = subset["variance_of_laplacian"].quantile(0.70)
    hot_threshold = subset["hot_pixel_count"].quantile(0.75)
    snr_threshold = subset["estimated_snr"].quantile(0.70)
    compact_threshold = subset["blob_size"].quantile(0.55)
    available = benchmark[benchmark["centroid_error"].notna()].groupby("noisy_id")["algorithm"].apply(set).to_dict()
    rows = []
    for _, row in subset.iterrows():
        algs = available.get(row["noisy_id"], set())
        if row["variance_of_laplacian"] <= blur_threshold and "weighted" in algs:
            choice = "weighted"
        elif row["hot_pixel_count"] >= hot_threshold and "iterative" in algs:
            choice = "iterative"
        elif (
            row["estimated_snr"] >= snr_threshold
            and row["variance_of_laplacian"] >= sharp_threshold
            and row["blob_size"] <= compact_threshold
            and "gaussian_fit" in algs
        ):
            choice = "gaussian_fit"
        elif "weighted" in algs:
            choice = "weighted"
        elif "cog" in algs:
            choice = "cog"
        else:
            choice = sorted(algs)[0] if algs else "cog"
        rows.append({"noisy_id": row["noisy_id"], "predicted_algorithm": choice})
    return pd.DataFrame(rows)


def build_utility_regression_samples(out_dir, features, benchmark, lambda_value):
    benchmark = benchmark[benchmark["centroid_error"].notna()].copy()
    cols = list(dict.fromkeys(["noisy_id", "image_id", "noise_type", "noise_level"] + NUMERIC_FEATURES))
    samples = benchmark.merge(features[cols], on=["noisy_id", "image_id", "noise_type", "noise_level"], how="inner")
    samples["lambda"] = float(lambda_value)
    samples["utility_score"] = samples["centroid_error"] + float(lambda_value) * samples["normalized_runtime"]
    samples = samples[
        cols
        + [
            "algorithm",
            "pred_x",
            "pred_y",
            "true_x",
            "true_y",
            "centroid_error",
            "execution_time_s",
            "normalized_runtime",
            "lambda",
            "utility_score",
        ]
    ]
    return samples


def _regression_feature_columns(include_noise_type):
    cols = []
    if include_noise_type:
        cols.extend(CATEGORICAL_FEATURES)
    cols.extend(ALGORITHM_FEATURES)
    cols.extend(NUMERIC_FEATURES)
    return cols


def _make_regressor(cfg, include_noise_type):
    categorical = list(ALGORITHM_FEATURES)
    if include_noise_type:
        categorical = CATEGORICAL_FEATURES + categorical
    preprocess = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    regressor = RandomForestRegressor(
        n_estimators=int(cfg.get("ml", {}).get("regressor_trees", 180)),
        max_depth=12,
        min_samples_leaf=2,
        random_state=cfg["seed"],
        n_jobs=1,
    )
    return Pipeline([("preprocess", preprocess), ("regressor", regressor)])


def _regression_feature_names(model, include_noise_type):
    categorical = list(ALGORITHM_FEATURES)
    if include_noise_type:
        categorical = CATEGORICAL_FEATURES + categorical
    cat_names = list(
        model.named_steps["preprocess"]
        .named_transformers_["cat"]
        .get_feature_names_out(categorical)
    )
    return cat_names + NUMERIC_FEATURES


def _save_regression_feature_importance(out_dir, model, include_noise_type, suffix="", make_plot=True):
    regressor = model.named_steps["regressor"]
    names = _regression_feature_names(model, include_noise_type)
    importance = pd.DataFrame(
        {"feature": names, "importance": regressor.feature_importances_}
    ).sort_values("importance", ascending=False)
    path = Path(out_dir) / "results" / "utility_regression_feature_importance{}.csv".format(suffix)
    importance.to_csv(path, index=False)
    if make_plot:
        top = importance.head(18).sort_values("importance")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top["feature"], top["importance"], color="#12805c")
        ax.set_xlabel("Random Forest regressor importance")
        ax.set_title("Utility regression feature importance")
        fig.tight_layout()
        fig.savefig(Path(out_dir) / "results" / "utility_regression_feature_importance{}.png".format(suffix), dpi=180)
        if suffix == "":
            fig.savefig(Path(out_dir) / "results" / "paper_figures" / "utility_regression_feature_importance.png", dpi=180)
        plt.close(fig)
    return importance


def _train_utility_regressor(cfg, features, benchmark, labels_for_lambda, test_ids, include_noise_type, mode_name):
    lambda_value = float(labels_for_lambda["lambda"].iloc[0])
    samples = build_utility_regression_samples("", features, benchmark, lambda_value)
    train = samples[~samples["noisy_id"].isin(test_ids)].copy()
    test = samples[samples["noisy_id"].isin(test_ids)].copy()
    model = _make_regressor(cfg, include_noise_type)
    x_cols = _regression_feature_columns(include_noise_type)
    model.fit(train[x_cols], train["utility_score"])
    test["predicted_utility"] = model.predict(test[x_cols])

    idx = test.groupby("noisy_id")["predicted_utility"].idxmin()
    selections = test.loc[idx].copy()
    selections = selections.rename(columns={"algorithm": "predicted_algorithm"})
    targets = labels_for_lambda[labels_for_lambda["noisy_id"].isin(test_ids)][
        ["noisy_id", "target_algorithm", "target_error", "target_runtime_s", "utility_score"]
    ].rename(columns={"utility_score": "oracle_utility_score"})
    selections = selections.merge(targets, on="noisy_id", how="left")
    metrics = {
        "mode": mode_name,
        "lambda": lambda_value,
        "regression_mae": mean_absolute_error(test["utility_score"], test["predicted_utility"]),
        "regression_r2": r2_score(test["utility_score"], test["predicted_utility"]),
        "selection_accuracy_vs_utility_oracle": accuracy_score(
            selections["target_algorithm"], selections["predicted_algorithm"]
        ),
        "test_images": selections["noisy_id"].nunique(),
        "test_algorithm_samples": len(test),
    }
    return model, metrics, selections, test


def _method_detail_from_choices(benchmark, choice_df, choice_col, method_name, lambda_value):
    chosen = benchmark.merge(
        choice_df[["noisy_id", choice_col]],
        left_on=["noisy_id", "algorithm"],
        right_on=["noisy_id", choice_col],
        how="inner",
    )
    chosen = chosen.rename(columns={"algorithm": "chosen_algorithm"})
    chosen["method"] = method_name
    chosen["lambda"] = float(lambda_value)
    chosen["actual_utility_score"] = chosen["centroid_error"] + float(lambda_value) * chosen["normalized_runtime"]
    return chosen[
        [
            "method",
            "lambda",
            "noisy_id",
            "chosen_algorithm",
            "centroid_error",
            "execution_time_s",
            "normalized_runtime",
            "actual_utility_score",
        ]
    ]


def _oracle_detail(labels_for_lambda, test_ids):
    oracle = labels_for_lambda[labels_for_lambda["noisy_id"].isin(test_ids)].copy()
    oracle["method"] = "oracle"
    oracle = oracle.rename(
        columns={
            "target_algorithm": "chosen_algorithm",
            "target_error": "centroid_error",
            "target_runtime_s": "execution_time_s",
            "utility_score": "actual_utility_score",
        }
    )
    return oracle[
        [
            "method",
            "lambda",
            "noisy_id",
            "chosen_algorithm",
            "centroid_error",
            "execution_time_s",
            "normalized_runtime",
            "actual_utility_score",
        ]
    ]


def _static_detail(benchmark, test_ids, algorithm, lambda_value):
    rows = benchmark[(benchmark["noisy_id"].isin(test_ids)) & (benchmark["algorithm"] == algorithm)].copy()
    rows["method"] = "static_{}".format(algorithm)
    rows["lambda"] = float(lambda_value)
    rows["chosen_algorithm"] = algorithm
    rows["actual_utility_score"] = rows["centroid_error"] + float(lambda_value) * rows["normalized_runtime"]
    return rows[
        [
            "method",
            "lambda",
            "noisy_id",
            "chosen_algorithm",
            "centroid_error",
            "execution_time_s",
            "normalized_runtime",
            "actual_utility_score",
        ]
    ]


def _summarize_method_details(details, oracle_detail):
    oracle = oracle_detail[["noisy_id", "centroid_error", "execution_time_s", "actual_utility_score"]].rename(
        columns={
            "centroid_error": "oracle_error",
            "execution_time_s": "oracle_runtime_s",
            "actual_utility_score": "oracle_utility_score",
        }
    )
    merged = details.merge(oracle, on="noisy_id", how="left")
    merged["oracle_error_gap"] = merged["centroid_error"] - merged["oracle_error"]
    merged["oracle_utility_gap"] = merged["actual_utility_score"] - merged["oracle_utility_score"]
    rows = []
    for method, group in merged.groupby("method"):
        rows.append(
            {
                "method": method,
                "lambda": float(group["lambda"].iloc[0]),
                "average_error": group["centroid_error"].mean(),
                "average_runtime_s": group["execution_time_s"].mean(),
                "average_utility_score": group["actual_utility_score"].mean(),
                "mean_oracle_gap_px": group["oracle_error_gap"].mean(),
                "median_oracle_gap_px": group["oracle_error_gap"].median(),
                "within_0p1_px_percent": 100.0 * (group["oracle_error_gap"] <= 0.1).mean(),
                "within_0p5_px_percent": 100.0 * (group["oracle_error_gap"] <= 0.5).mean(),
                "within_1p0_px_percent": 100.0 * (group["oracle_error_gap"] <= 1.0).mean(),
                "sample_count": len(group),
            }
        )
    return pd.DataFrame(rows), merged


def _plot_utility_regression_outputs(out_dir, regression_test, method_gaps, regression_choices, labels):
    results_dir = Path(out_dir) / "results"
    paper_dir = ensure_dir(results_dir / "paper_figures")

    fig, ax = plt.subplots(figsize=(7, 5))
    subset = regression_test.sample(min(len(regression_test), 5000), random_state=7) if len(regression_test) else regression_test
    ax.scatter(subset["utility_score"], subset["predicted_utility"], s=12, alpha=0.45)
    if len(subset):
        lo = min(subset["utility_score"].min(), subset["predicted_utility"].min())
        hi = max(subset["utility_score"].max(), subset["predicted_utility"].max())
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    ax.set_xlabel("Actual utility")
    ax.set_ylabel("Predicted utility")
    ax.set_title("Predicted vs actual utility")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "predicted_vs_actual_utility.png", dpi=180)
    fig.savefig(paper_dir / "predicted_vs_actual_utility.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for method in ["adaptive_ml", "utility_regression_ml", "rule_based_adaptive"]:
        sub = method_gaps[method_gaps["method"] == method]
        if not sub.empty:
            ax.hist(sub["oracle_error_gap"], bins=25, alpha=0.55, label=method)
    ax.set_xlabel("Error gap to oracle (pixels)")
    ax.set_ylabel("Count")
    ax.set_title("Oracle gap histogram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "oracle_gap_histogram.png", dpi=180)
    fig.savefig(paper_dir / "oracle_gap_histogram.png", dpi=180)
    plt.close(fig)

    if not regression_choices.empty:
        true = regression_choices["target_algorithm"]
        pred = regression_choices["predicted_algorithm"]
        cm = confusion_matrix(true, pred, labels=labels)
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(cm, cmap="Greens")
        ax.set_title("Utility regression selection confusion matrix")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Oracle utility target")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(results_dir / "utility_regression_confusion_matrix.png", dpi=180)
        fig.savefig(paper_dir / "utility_regression_confusion_matrix.png", dpi=180)
        plt.close(fig)

    frontier = (
        method_gaps.groupby("method")
        .agg(average_error=("centroid_error", "mean"), average_runtime_s=("execution_time_s", "mean"))
        .reset_index()
    )
    frontier.to_csv(results_dir / "pareto_frontier.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(frontier["average_runtime_s"] * 1000.0, frontier["average_error"], s=80)
    for _, row in frontier.iterrows():
        ax.annotate(row["method"], (row["average_runtime_s"] * 1000.0, row["average_error"]))
    ax.set_xlabel("Average runtime (ms)")
    ax.set_ylabel("Average centroid error (pixels)")
    ax.set_title("Pareto frontier: accuracy vs runtime")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "pareto_frontier.png", dpi=180)
    fig.savefig(paper_dir / "pareto_frontier.png", dpi=180)
    fig.savefig(paper_dir / "error_runtime_pareto.png", dpi=180)
    plt.close(fig)


def _save_feature_importance(out_dir, model, include_noise_type, suffix=""):
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "feature_importances_"):
        return pd.DataFrame()
    names = _feature_names(model, include_noise_type)
    importance = pd.DataFrame(
        {"feature": names, "importance": classifier.feature_importances_}
    ).sort_values("importance", ascending=False)
    path = Path(out_dir) / "results" / "feature_importance{}.csv".format(suffix)
    importance.to_csv(path, index=False)
    return importance


def _plot_feature_importance(out_dir, importance, suffix=""):
    # Plotting is controlled by run_selector_study before this function is called.
    if importance.empty:
        return
    top = importance.head(18).sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance"], color="#3b7ddd")
    ax.set_xlabel("Random Forest importance")
    ax.set_title("Ranked feature importance")
    fig.tight_layout()
    path = Path(out_dir) / "results" / "feature_importance{}.png".format(suffix)
    fig.savefig(path, dpi=180)
    paper_path = Path(out_dir) / "results" / "paper_figures" / "feature_importance.png"
    if suffix == "":
        fig.savefig(paper_path, dpi=180)
    plt.close(fig)


def _plot_confusion_matrices(out_dir, confusion_payloads, labels):
    if not confusion_payloads:
        return
    cols = 2
    rows = int(np.ceil(len(confusion_payloads) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 4.2 * rows))
    axes = np.asarray(axes).reshape(-1)
    for ax, payload in zip(axes, confusion_payloads):
        cm = confusion_matrix(payload["true"], payload["pred"], labels=labels)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title("{} lambda={}".format(payload["mode"], payload["lambda"]))
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes[len(confusion_payloads) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "results" / "confusion_matrix.png", dpi=180)
    fig.savefig(Path(out_dir) / "results" / "paper_figures" / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def _plot_paper_figures(out_dir, benchmark, labels, metrics_df, comparison_df):
    paper_dir = ensure_dir(Path(out_dir) / "results" / "paper_figures")

    grouped_error = (
        benchmark.groupby(["noise_level", "algorithm"])["centroid_error"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    for algorithm in sorted(grouped_error["algorithm"].unique()):
        sub = grouped_error[grouped_error["algorithm"] == algorithm]
        ax.plot(sub["noise_level"], sub["centroid_error"], marker="o", label=algorithm)
    ax.set_xlabel("Noise level")
    ax.set_ylabel("Mean centroid error (pixels)")
    ax.set_title("Error vs noise level")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(paper_dir / "error_vs_noise_level.png", dpi=180)
    plt.close(fig)

    grouped_runtime = (
        benchmark.groupby(["noise_level", "algorithm"])["execution_time_s"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    for algorithm in sorted(grouped_runtime["algorithm"].unique()):
        sub = grouped_runtime[grouped_runtime["algorithm"] == algorithm]
        ax.plot(sub["noise_level"], sub["execution_time_s"] * 1000, marker="o", label=algorithm)
    ax.set_xlabel("Noise level")
    ax.set_ylabel("Mean runtime (ms)")
    ax.set_title("Runtime vs noise level")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(paper_dir / "runtime_vs_noise_level.png", dpi=180)
    plt.close(fig)

    lambda0 = labels[labels["lambda"] == labels["lambda"].min()]
    counts = lambda0.merge(
        benchmark[["noisy_id", "noise_type"]].drop_duplicates(), on="noisy_id", how="left"
    )
    pivot = pd.crosstab(counts["noise_type"], counts["target_algorithm"])
    fig, ax = plt.subplots(figsize=(8, 5))
    pivot.plot(kind="bar", stacked=True, ax=ax)
    ax.set_xlabel("Noise type")
    ax.set_ylabel("Image count")
    ax.set_title("Best algorithm vs noise type")
    fig.tight_layout()
    fig.savefig(paper_dir / "best_algorithm_vs_noise_type.png", dpi=180)
    plt.close(fig)

    primary = comparison_df[
        (comparison_df["mode"] == "mode_b")
        & (np.isclose(comparison_df["lambda"], 0.25))
        & (
            comparison_df["method"].isin(
                ["adaptive_ml", "utility_regression_ml", "rule_based_adaptive", "oracle"]
                + ["static_{}".format(algorithm) for algorithm in STATIC_ALGORITHMS]
            )
        )
    ].copy()
    if not primary.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(primary["average_runtime_s"] * 1000, primary["average_error"], s=80)
        for _, row in primary.iterrows():
            ax.annotate(row["method"], (row["average_runtime_s"] * 1000, row["average_error"]))
        ax.set_xlabel("Average runtime (ms)")
        ax.set_ylabel("Average centroid error (pixels)")
        ax.set_title("Adaptive vs static accuracy/runtime trade-off")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(paper_dir / "adaptive_vs_static_comparison.png", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for mode in sorted(metrics_df["mode"].unique()):
        sub = metrics_df[metrics_df["mode"] == mode].sort_values("lambda")
        ax.plot(sub["lambda"], sub["accuracy"], marker="o", label=mode)
    ax.set_xlabel("Utility lambda")
    ax.set_ylabel("Selector accuracy")
    ax.set_title("Accuracy vs lambda")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(paper_dir / "accuracy_vs_lambda.png", dpi=180)
    plt.close(fig)


def run_selector_study(out_dir, cfg, features, benchmark):
    results_dir = ensure_dir(Path(out_dir) / "results")
    paper_dir = ensure_dir(results_dir / "paper_figures")
    model_dir = ensure_dir(results_dir / "models")
    benchmark = benchmark[benchmark["centroid_error"].notna()].copy()
    runtime_min = float(benchmark["execution_time_s"].min())
    runtime_span = float(benchmark["execution_time_s"].max() - runtime_min) or 1.0
    benchmark = benchmark.copy()
    benchmark["normalized_runtime"] = (benchmark["execution_time_s"] - runtime_min) / runtime_span
    labels = build_utility_labels(out_dir, cfg, benchmark)
    modes = [("mode_a", True), ("mode_b", False)]
    metrics_rows = []
    regression_metrics_rows = []
    comparison_rows = []
    utility_detail_frames = []
    primary_regression_test = pd.DataFrame()
    primary_regression_choices = pd.DataFrame()
    confusion_payloads = []
    misclassified_rows = []
    primary_model = None
    primary_report = ""
    primary_lambda = float(cfg.get("ml", {}).get("primary_lambda", 0.25))
    primary_mode = cfg.get("ml", {}).get("primary_mode", "mode_b")
    all_algorithms = sorted(benchmark["algorithm"].unique())
    skip_plots = bool(cfg.get("skip_plots", False))
    if cfg.get("ml", {}).get("quick_selector", False):
        lambda_values = [primary_lambda]
        modes = [(primary_mode, primary_mode == "mode_a")]
        make_variant_importance = False
    else:
        lambda_values = cfg.get("ml", {}).get("utility_lambdas", [0.0, 0.1, 0.25, 0.5, 1.0])
        make_variant_importance = True

    for lambda_value in lambda_values:
        labels_for_lambda = labels[np.isclose(labels["lambda"], float(lambda_value))]
        for mode_name, include_noise_type in modes:
            model, metrics, predictions = _train_one_variant(
                cfg, features, labels_for_lambda, include_noise_type, mode_name
            )
            metrics_rows.append(metrics)
            model_name = "{}_lambda_{}".format(mode_name, str(lambda_value).replace(".", "p"))
            joblib.dump(model, model_dir / "selector_{}.joblib".format(model_name))

            report = classification_report(
                predictions["target_algorithm"],
                predictions["predicted_algorithm"],
                zero_division=0,
            )
            with open(results_dir / "selector_report_{}.txt".format(model_name), "w", encoding="utf-8") as f:
                f.write(report)
            confusion_payloads.append(
                {
                    "mode": mode_name,
                    "lambda": lambda_value,
                    "true": predictions["target_algorithm"],
                    "pred": predictions["predicted_algorithm"],
                }
            )

            test_ids = predictions["noisy_id"].tolist()
            for algorithm in STATIC_ALGORITHMS:
                row = _static_row(benchmark, test_ids, algorithm, mode_name, lambda_value)
                if row is not None:
                    comparison_rows.append(row)
            comparison_rows.append(_oracle_row(labels_for_lambda, test_ids, mode_name, lambda_value))
            adaptive_choice = predictions[["noisy_id", "predicted_algorithm"]]
            comparison_rows.extend(
                _rows_for_choices(
                    benchmark,
                    adaptive_choice,
                    "predicted_algorithm",
                    "adaptive_ml",
                    float(lambda_value),
                    mode_name,
                ).to_dict("records")
            )
            rule_choice = _rule_based_choices(features, benchmark, test_ids)
            comparison_rows.extend(
                _rows_for_choices(
                    benchmark,
                    rule_choice,
                    "predicted_algorithm",
                    "rule_based_adaptive",
                    float(lambda_value),
                    mode_name,
                ).to_dict("records")
            )

            regressor, reg_metrics, reg_choices, reg_test = _train_utility_regressor(
                cfg, features, benchmark, labels_for_lambda, test_ids, include_noise_type, mode_name
            )
            regression_metrics_rows.append(reg_metrics)
            joblib.dump(regressor, model_dir / "utility_regressor_{}.joblib".format(model_name))
            regression_choice = reg_choices[["noisy_id", "predicted_algorithm"]]
            comparison_rows.extend(
                _rows_for_choices(
                    benchmark,
                    regression_choice,
                    "predicted_algorithm",
                    "utility_regression_ml",
                    float(lambda_value),
                    mode_name,
                ).to_dict("records")
            )

            misses = predictions[predictions["predicted_algorithm"] != predictions["target_algorithm"]].copy()
            if not misses.empty:
                misses["mode"] = mode_name
                misses["lambda"] = float(lambda_value)
                misses = misses.rename(columns={"target_algorithm": "true_algorithm"})
                keep_cols = (
                    ["mode", "lambda", "noisy_id", "image_id", "noise_type", "noise_level", "true_algorithm", "predicted_algorithm"]
                    + NUMERIC_FEATURES
                )
                misclassified_rows.append(misses[keep_cols])

            if mode_name == primary_mode and np.isclose(float(lambda_value), primary_lambda):
                primary_model = model
                primary_report = report
                primary_regression_test = reg_test.copy()
                primary_regression_choices = reg_choices.copy()
                importance = _save_feature_importance(out_dir, model, include_noise_type, suffix="")
                if not skip_plots:
                    _plot_feature_importance(out_dir, importance, suffix="")
                _save_regression_feature_importance(out_dir, regressor, include_noise_type, suffix="", make_plot=not skip_plots)

                primary_samples = build_utility_regression_samples(out_dir, features, benchmark, float(lambda_value))
                primary_samples.to_csv(results_dir / "utility_regression_training_samples.csv", index=False)
                oracle_detail = _oracle_detail(labels_for_lambda, test_ids)
                detail_frames = [oracle_detail]
                for algorithm in STATIC_ALGORITHMS:
                    detail = _static_detail(benchmark, test_ids, algorithm, float(lambda_value))
                    if not detail.empty:
                        detail_frames.append(detail)
                classifier_detail = _method_detail_from_choices(
                    benchmark,
                    adaptive_choice,
                    "predicted_algorithm",
                    "adaptive_ml",
                    float(lambda_value),
                )
                regression_detail = _method_detail_from_choices(
                    benchmark,
                    regression_choice,
                    "predicted_algorithm",
                    "utility_regression_ml",
                    float(lambda_value),
                )
                rule_detail = _method_detail_from_choices(
                    benchmark,
                    rule_choice,
                    "predicted_algorithm",
                    "rule_based_adaptive",
                    float(lambda_value),
                )
                detail_frames.extend([classifier_detail, regression_detail, rule_detail])
                primary_details = pd.concat(detail_frames, ignore_index=True)
                primary_summary, primary_gaps = _summarize_method_details(primary_details, oracle_detail)
                primary_summary.to_csv(results_dir / "utility_regression_oracle_gap_report.csv", index=False)
                primary_summary.to_csv(results_dir / "oracle_gap_summary.csv", index=False)
                primary_gaps.to_csv(results_dir / "utility_regression_method_details.csv", index=False)
                utility_detail_frames.append(primary_gaps)

            suffix = "_{}_lambda_{}".format(mode_name, str(lambda_value).replace(".", "p"))
            if make_variant_importance:
                importance_variant = _save_feature_importance(out_dir, model, include_noise_type, suffix=suffix)
                if not skip_plots:
                    _plot_feature_importance(out_dir, importance_variant, suffix=suffix)
                    _save_regression_feature_importance(out_dir, regressor, include_noise_type, suffix=suffix, make_plot=not skip_plots)

    metrics_df = pd.DataFrame(metrics_rows)
    regression_metrics_df = pd.DataFrame(regression_metrics_rows)
    metrics_df.to_csv(results_dir / "selector_metrics.csv", index=False)
    regression_metrics_df.to_csv(results_dir / "utility_regression_metrics.csv", index=False)
    with open(results_dir / "selector_comparison_report.txt", "w", encoding="utf-8") as f:
        f.write("Mode A includes noise_type. Mode B excludes noise_type.\n\n")
        f.write("Hard classification selector metrics:\n")
        f.write(metrics_df.to_string(index=False))
        f.write("\n\nUtility regression selector metrics:\n")
        f.write(regression_metrics_df.to_string(index=False))
        f.write("\n\nPrimary selector report:\n")
        f.write(primary_report)

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(results_dir / "oracle_static_adaptive_comparison.csv", index=False)
    comparison_df.to_csv(results_dir / "static_vs_adaptive.csv", index=False)

    if misclassified_rows:
        misclassified = pd.concat(misclassified_rows, ignore_index=True)
    else:
        misclassified = pd.DataFrame()
    misclassified.to_csv(results_dir / "misclassified_cases.csv", index=False)

    if not skip_plots:
        _plot_confusion_matrices(out_dir, confusion_payloads, all_algorithms)
    if utility_detail_frames:
        primary_gaps = utility_detail_frames[0]
        if not skip_plots:
            _plot_utility_regression_outputs(
                out_dir,
                primary_regression_test,
                primary_gaps,
                primary_regression_choices,
                all_algorithms,
            )
    if not skip_plots:
        _plot_paper_figures(out_dir, benchmark, labels, metrics_df, comparison_df)
    if (paper_dir / "feature_importance.png").exists():
        pass

    print("\nSelector comparison by mode and lambda:")
    print(metrics_df.to_string(index=False, float_format=lambda value: "{:.4f}".format(value)))
    print("\nUtility regression comparison by mode and lambda:")
    print(regression_metrics_df.to_string(index=False, float_format=lambda value: "{:.4f}".format(value)))
    print("\nOracle/static/adaptive trade-off summary:")
    primary_summary = comparison_df[
        (comparison_df["mode"] == primary_mode) & (np.isclose(comparison_df["lambda"], primary_lambda))
    ]
    print(primary_summary.to_string(index=False, float_format=lambda value: "{:.6f}".format(value)))

    return primary_model, primary_report, comparison_df


def train_selector(out_dir, cfg, features):
    raise RuntimeError("Use run_selector_study; the pipeline now trains Mode A/B cost-aware selectors.")


def compare_static_vs_adaptive(out_dir, features, benchmark, model, static_algorithm="cog"):
    raise RuntimeError("Use run_selector_study; static/adaptive/oracle comparison is now integrated.")
