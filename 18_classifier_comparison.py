"""Compare ten classifiers on the packaged AggluTopoNet feature arrays.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_FEATURE_FILE = PROJECT_DIR / "checkpoints" / "extracted_features.npz"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "classifier_comparison"

# Keep this order identical to CLASSES in 13_config.py.
CLASS_NAMES = [
    "A negative",
    "A positive",
    "AB negative",
    "AB positive",
    "B negative",
    "B positive",
    "O negative",
    "O positive",
]
CLASS_IDS = np.arange(len(CLASS_NAMES))
CNN_FEATURE_DIM = 576
TOPO_FEATURE_DIM = 44


class CNNTopoFeatureScaler(BaseEstimator, TransformerMixin):
    """Scale CNN and PH blocks separately, then apply the PH fusion weight.

    Input columns are [576 CNN features | 44 PH features]. Both scalers are
    fitted only on the data passed to fit(), which prevents CV/test leakage.
    """

    def __init__(self, cnn_dim: int = CNN_FEATURE_DIM, topology_weight: float = 3.0):
        self.cnn_dim = cnn_dim
        self.topology_weight = topology_weight

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        X = self._validate(X)
        self.cnn_scaler_ = StandardScaler().fit(X[:, : self.cnn_dim])
        self.topology_scaler_ = StandardScaler().fit(X[:, self.cnn_dim :])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = self._validate(X)
        cnn_scaled = self.cnn_scaler_.transform(X[:, : self.cnn_dim])
        topology_scaled = self.topology_scaler_.transform(X[:, self.cnn_dim :])
        return np.hstack([cnn_scaled, self.topology_weight * topology_scaled])

    def _validate(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        expected_dim = self.cnn_dim + TOPO_FEATURE_DIM
        if X.ndim != 2 or X.shape[1] != expected_dim:
            raise ValueError(
                f"Expected a 2-D feature matrix with {expected_dim} columns "
                f"({self.cnn_dim} CNN + {TOPO_FEATURE_DIM} PH); got {X.shape}."
            )
        if not np.isfinite(X).all():
            raise ValueError("Feature matrix contains NaN or infinite values.")
        return X


def build_classifiers(seed: int = 42) -> dict[str, Any]:
    """Return the ten fixed baseline classifiers used in this comparison."""
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Ridge Classifier": RidgeClassifier(alpha=10.0),
        "LDA": LinearDiscriminantAnalysis(),
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=seed),
        "RBF SVM": SVC(C=1.0, kernel="rbf", gamma="scale"),
        "KNN": KNeighborsClassifier(n_neighbors=3),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=500, random_state=seed, n_jobs=-1
        ),
        "Linear SVM": LinearSVC(C=1.0, random_state=seed, max_iter=20000),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, random_state=seed, n_jobs=-1
        ),
        "Gaussian Naive Bayes": GaussianNB(),
    }


def load_feature_data(feature_file: Path) -> dict[str, np.ndarray]:
    if not feature_file.exists():
        raise FileNotFoundError(
            f"Feature file not found: {feature_file}\n"
            "Expected checkpoints/extracted_features.npz in the project folder."
        )

    with np.load(feature_file, allow_pickle=False) as data:
        required = [
            "cnn_train", "topo_train", "y_train",
            "cnn_test", "topo_test", "y_test",
        ]
        missing = [key for key in required if key not in data.files]
        if missing:
            raise KeyError(f"Feature artifact is missing required arrays: {missing}")
        arrays = {key: np.asarray(data[key]) for key in required}
        # Optional paths are used to make the prediction CSV easier to inspect.
        arrays["paths_test"] = (
            np.asarray(data["paths_test"]).astype(str)
            if "paths_test" in data.files
            else np.asarray([f"test_sample_{i + 1}" for i in range(len(arrays["y_test"]))])
        )

    expected_shapes = {
        "cnn_train": (len(arrays["y_train"]), CNN_FEATURE_DIM),
        "topo_train": (len(arrays["y_train"]), TOPO_FEATURE_DIM),
        "cnn_test": (len(arrays["y_test"]), CNN_FEATURE_DIM),
        "topo_test": (len(arrays["y_test"]), TOPO_FEATURE_DIM),
    }
    for key, expected in expected_shapes.items():
        if arrays[key].shape != expected:
            raise ValueError(f"{key} has shape {arrays[key].shape}; expected {expected}.")

    if len(arrays["y_train"]) != len(arrays["cnn_train"]):
        raise ValueError("Training features and labels have different sample counts.")
    if len(arrays["y_test"]) != len(arrays["cnn_test"]):
        raise ValueError("Test features and labels have different sample counts.")
    if not set(np.unique(arrays["y_train"])).issubset(set(CLASS_IDS)):
        raise ValueError("Training labels contain class IDs outside the configured 0–7 range.")
    if not set(np.unique(arrays["y_test"])).issubset(set(CLASS_IDS)):
        raise ValueError("Test labels contain class IDs outside the configured 0–7 range.")

    return arrays


def combine_feature_blocks(cnn: np.ndarray, topology: np.ndarray) -> np.ndarray:
    if len(cnn) != len(topology):
        raise ValueError("CNN and PH feature blocks have different sample counts.")
    return np.hstack([cnn, topology])


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_IDS,
        average="macro",
        zero_division=0,
    )
    return {
        "Accuracy (%)": 100.0 * accuracy_score(y_true, y_pred),
        "Balanced Accuracy (%)": 100.0 * balanced_accuracy_score(y_true, y_pred),
        "Macro Precision (%)": 100.0 * precision,
        "Macro Recall (%)": 100.0 * recall,
        "Macro-F1 (%)": 100.0 * macro_f1,
    }


def cross_validate_one_model(
    model: Any,
    X_raw: np.ndarray,
    y: np.ndarray,
    cv: StratifiedKFold,
    topology_weight: float,
) -> list[dict[str, float]]:
    fold_rows: list[dict[str, float]] = []
    for fold_number, (train_idx, valid_idx) in enumerate(cv.split(X_raw, y), start=1):
        scaler = CNNTopoFeatureScaler(topology_weight=topology_weight)
        X_fold_train = scaler.fit_transform(X_raw[train_idx])
        X_fold_valid = scaler.transform(X_raw[valid_idx])

        fold_model = clone(model)
        with warnings.catch_warnings():
            warnings.simplefilter("always", ConvergenceWarning)
            fold_model.fit(X_fold_train, y[train_idx])
        predictions = fold_model.predict(X_fold_valid)
        metrics = calculate_metrics(y[valid_idx], predictions)
        fold_rows.append({"Fold": fold_number, **metrics})
    return fold_rows


def make_charts(summary: pd.DataFrame, output_dir: Path, show_plots: bool) -> None:
    """Write chart images; this function is run by the user's local script run."""
    model_names = summary["Classifier"].tolist()
    x = np.arange(len(model_names))
    width = 0.24

    fig, ax = plt.subplots(figsize=(15, 7))
    chart_metrics = [
        ("Test Accuracy (%)", "Test Accuracy"),
        ("Test Balanced Accuracy (%)", "Test Balanced Accuracy"),
        ("Test Macro-F1 (%)", "Test Macro-F1"),
    ]
    offsets = [-width, 0.0, width]
    for (column, label), offset in zip(chart_metrics, offsets):
        bars = ax.bar(x + offset, summary[column], width, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)

    ax.set_title("AggluTopoNet: Ten-Classifier Test-Set Comparison")
    ax.set_xlabel("Classifier")
    ax.set_ylabel("Performance (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=28, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "classifier_test_metrics_comparison.png", dpi=300, bbox_inches="tight")

    fig_cv, ax_cv = plt.subplots(figsize=(13, 6))
    cv_bars = ax_cv.bar(
        model_names,
        summary["CV Macro-F1 Mean (%)"],
        yerr=summary["CV Macro-F1 SD (%)"],
        capsize=4,
    )
    ax_cv.bar_label(cv_bars, fmt="%.1f", padding=3, fontsize=8)
    ax_cv.set_title("Training-Only Cross-Validation: Macro-F1 by Classifier")
    ax_cv.set_xlabel("Classifier")
    ax_cv.set_ylabel("Mean CV Macro-F1 (%) ± SD")
    ax_cv.set_ylim(0, 105)
    ax_cv.set_xticks(np.arange(len(model_names)))
    ax_cv.set_xticklabels(model_names, rotation=28, ha="right")
    ax_cv.grid(axis="y", linestyle="--", alpha=0.35)
    fig_cv.tight_layout()
    fig_cv.savefig(output_dir / "classifier_cv_macro_f1_comparison.png", dpi=300, bbox_inches="tight")

    if show_plots:
        plt.show()
    plt.close(fig)
    plt.close(fig_cv)


def run_comparison(
    feature_file: Path = DEFAULT_FEATURE_FILE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    cv_folds: int = 3,
    random_state: int = 42,
    topology_weight: float = 3.0,
    show_plots: bool = False,
) -> pd.DataFrame:
    feature_file = Path(feature_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays = load_feature_data(feature_file)
    X_train_raw = combine_feature_blocks(arrays["cnn_train"], arrays["topo_train"])
    X_test_raw = combine_feature_blocks(arrays["cnn_test"], arrays["topo_test"])
    y_train = arrays["y_train"].astype(int)
    y_test = arrays["y_test"].astype(int)

    class_counts = pd.Series(y_train).value_counts()
    minimum_class_count = int(class_counts.min())
    if cv_folds < 2:
        raise ValueError("cv_folds must be at least 2.")
    if cv_folds > minimum_class_count:
        raise ValueError(
            f"Cannot run {cv_folds}-fold Stratified CV: the least represented "
            f"training class has only {minimum_class_count} samples."
        )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    classifiers = build_classifiers(seed=random_state)
    summary_rows: list[dict[str, Any]] = []
    fold_rows_all: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []

    print("=" * 78)
    print("AGGLUTOPONET — TEN-CLASSIFIER COMPARISON")
    print(f"Training samples: {len(y_train)} | Test samples: {len(y_test)}")
    print(f"CV: {cv_folds}-fold stratified, training partition only | PH weight: {topology_weight}")
    print("=" * 78)

    for name, base_model in classifiers.items():
        print(f"\nRunning: {name}")
        fold_rows = cross_validate_one_model(
            base_model, X_train_raw, y_train, cv, topology_weight
        )
        for row in fold_rows:
            fold_rows_all.append({"Classifier": name, **row})

        cv_frame = pd.DataFrame(fold_rows)
        cv_summary = {
            "CV Accuracy Mean (%)": cv_frame["Accuracy (%)"].mean(),
            "CV Accuracy SD (%)": cv_frame["Accuracy (%)"].std(ddof=1),
            "CV Balanced Accuracy Mean (%)": cv_frame["Balanced Accuracy (%)"].mean(),
            "CV Balanced Accuracy SD (%)": cv_frame["Balanced Accuracy (%)"].std(ddof=1),
            "CV Macro-F1 Mean (%)": cv_frame["Macro-F1 (%)"].mean(),
            "CV Macro-F1 SD (%)": cv_frame["Macro-F1 (%)"].std(ddof=1),
        }

        # Refit preprocessing and classifier on all training data, then test once.
        final_scaler = CNNTopoFeatureScaler(topology_weight=topology_weight)
        X_train = final_scaler.fit_transform(X_train_raw)
        X_test = final_scaler.transform(X_test_raw)
        final_model = clone(base_model)
        with warnings.catch_warnings():
            warnings.simplefilter("always", ConvergenceWarning)
            final_model.fit(X_train, y_train)
        test_predictions = final_model.predict(X_test)
        test_metrics = calculate_metrics(y_test, test_predictions)

        summary_rows.append(
            {
                "Classifier": name,
                **cv_summary,
                "Test Accuracy (%)": test_metrics["Accuracy (%)"],
                "Test Balanced Accuracy (%)": test_metrics["Balanced Accuracy (%)"],
                "Test Macro Precision (%)": test_metrics["Macro Precision (%)"],
                "Test Macro Recall (%)": test_metrics["Macro Recall (%)"],
                "Test Macro-F1 (%)": test_metrics["Macro-F1 (%)"],
                "Correct Test Samples": int(np.sum(test_predictions == y_test)),
                "Total Test Samples": int(len(y_test)),
            }
        )

        for file_name, true_id, pred_id in zip(
            arrays["paths_test"], y_test, test_predictions
        ):
            prediction_rows.append(
                {
                    "Classifier": name,
                    "File": str(file_name),
                    "True Class": CLASS_NAMES[int(true_id)],
                    "Predicted Class": CLASS_NAMES[int(pred_id)],
                    "Correct": bool(true_id == pred_id),
                }
            )

        report = classification_report(
            y_test,
            test_predictions,
            labels=CLASS_IDS,
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )
        for class_name in CLASS_NAMES:
            per_class_rows.append(
                {
                    "Classifier": name,
                    "Class": class_name,
                    "Precision (%)": 100.0 * report[class_name]["precision"],
                    "Recall (%)": 100.0 * report[class_name]["recall"],
                    "F1-score (%)": 100.0 * report[class_name]["f1-score"],
                    "Support": int(report[class_name]["support"]),
                }
            )

        print(
            f"  CV Macro-F1: {cv_summary['CV Macro-F1 Mean (%)']:.2f}% "
            f"(SD {cv_summary['CV Macro-F1 SD (%)']:.2f}) | "
            f"Test Accuracy: {test_metrics['Accuracy (%)']:.2f}% | "
            f"Test Macro-F1: {test_metrics['Macro-F1 (%)']:.2f}%"
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "classifier_comparison_summary.csv", index=False)
    pd.DataFrame(fold_rows_all).to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(output_dir / "test_predictions_all_classifiers.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(output_dir / "per_class_test_metrics.csv", index=False)

    make_charts(summary, output_dir, show_plots)

    run_metadata = {
        "feature_file": str(feature_file),
        "training_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "cnn_feature_dimension": CNN_FEATURE_DIM,
        "topology_feature_dimension": TOPO_FEATURE_DIM,
        "fused_feature_dimension": CNN_FEATURE_DIM + TOPO_FEATURE_DIM,
        "topology_weight": float(topology_weight),
        "cv_folds": int(cv_folds),
        "cv_method": "StratifiedKFold(shuffle=True), applied to training partition only",
        "random_state": int(random_state),
        "class_order": CLASS_NAMES,
        "classifiers": list(classifiers.keys()),
        "note": (
            "Features are precomputed in the supplied NPZ. Each CNN and PH scaler "
            "is fitted only on the relevant training fold or full training partition. "
            "Test metrics are descriptive because the same small held-out test set "
            "is evaluated for every classifier."
        ),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print("COMPARISON COMPLETE")
    print(f"Results folder: {output_dir}")
    print("Main table: classifier_comparison_summary.csv")
    print("Charts (generated when you run this script):")
    print("  - classifier_test_metrics_comparison.png")
    print("  - classifier_cv_macro_f1_comparison.png")
    print("=" * 78)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and compare ten classifiers on AggluTopoNet's saved features."
    )
    parser.add_argument("--feature-file", type=Path, default=DEFAULT_FEATURE_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topology-weight", type=float, default=3.0)
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display the charts after saving them. Without this flag, only save PNG files.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_comparison(
        feature_file=args.feature_file,
        output_dir=args.output_dir,
        cv_folds=args.cv_folds,
        random_state=args.seed,
        topology_weight=args.topology_weight,
        show_plots=args.show_plots,
    )
