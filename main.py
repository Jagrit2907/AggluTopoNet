
"""AggluTopoNet main pipeline with Decision Tree as the primary classifier.

Loads the precomputed CNN and persistent-homology feature arrays,
fits scaling on the training partition only, compares CNN-only and
fused Decision Tree models, saves evaluation outputs, and can optionally
run the 10-classifier comparison (which retains Ridge Classifier).
"""

import argparse
import csv
import importlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import DecisionTreeClassifier


# Project modules use numeric filename prefixes, so import them dynamically.
config = importlib.import_module("13_config")
tracker_mod = importlib.import_module("14_experiment_tracking")
prep_mod = importlib.import_module("01_data_preprocessing")
analysis_mod = importlib.import_module("02_data_analysis")
tok_mod = importlib.import_module("03_tokenization")
fusion_mod = importlib.import_module("06_kg_embedding_fusion")
train_mod = importlib.import_module("09_model_training")
eval_mod = importlib.import_module("10_model_evaluation")
infer_mod = importlib.import_module("11_translation_inference")
vis_mod = importlib.import_module("12_visualization")


def _without_confusion_matrix(metrics):
    return {
        key: value
        for key, value in metrics.items()
        if key != "Confusion_Matrix"
    }


def _save_predictions(path, y_true, cnn_pred, fused_pred):
    """Write per-image predictions for the two Decision Tree models."""

    path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "Test Index",
        "True Class",
        "CNN-only Decision Tree Prediction",
        "AggluTopoNet Decision Tree Prediction",
        "CNN-only Correct",
        "AggluTopoNet Correct",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for i, (true_id, cnn_id, fused_id) in enumerate(
            zip(y_true, cnn_pred, fused_pred), start=1
        ):
            true_id = int(true_id)
            cnn_id = int(cnn_id)
            fused_id = int(fused_id)

            writer.writerow({
                "Test Index": i,
                "True Class": config.CLASSES[true_id],
                "CNN-only Decision Tree Prediction": config.CLASSES[cnn_id],
                "AggluTopoNet Decision Tree Prediction": config.CLASSES[fused_id],
                "CNN-only Correct": true_id == cnn_id,
                "AggluTopoNet Correct": true_id == fused_id,
            })


def _save_metric_chart(cnn_metrics, fused_metrics, output_path):
    """Generate a comparison chart for both Decision Tree models."""

    names = ["Accuracy", "Balanced Accuracy", "Macro-F1"]

    cnn = [
        cnn_metrics["Accuracy (%)"],
        cnn_metrics["Balanced_Accuracy (%)"],
        cnn_metrics["Macro_F1 (%)"],
    ]

    fused = [
        fused_metrics["Accuracy (%)"],
        fused_metrics["Balanced_Accuracy (%)"],
        fused_metrics["Macro_F1 (%)"],
    ]

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5.5))

    b1 = ax.bar(
        x - width / 2,
        cnn,
        width,
        label="CNN-only + Decision Tree"
    )

    b2 = ax.bar(
        x + width / 2,
        fused,
        width,
        label="AggluTopoNet + Decision Tree"
    )

    ax.bar_label(b1, fmt="%.2f", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.2f", padding=3, fontsize=9)

    ax.set_title("Decision Tree: CNN-only vs AggluTopoNet")
    ax.set_ylabel("Performance (%)")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_confusion_chart(cnn_cm, fused_cm, output_path):
    """Generate confusion matrices with correct dynamic titles."""

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, matrix, title in [
        (axes[0], cnn_cm, "CNN-only + Decision Tree"),
        (axes[1], fused_cm, "AggluTopoNet + Decision Tree"),
    ]:

        image = ax.imshow(matrix, cmap="Blues")

        ax.set_title(title)
        ax.set_xlabel("Predicted blood group")
        ax.set_ylabel("True blood group")

        ax.set_xticks(
            range(len(config.CLASSES)),
            config.CLASSES,
            rotation=45,
            ha="right"
        )

        ax.set_yticks(
            range(len(config.CLASSES)),
            config.CLASSES
        )

        threshold = matrix.max() / 2 if matrix.size else 0

        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                value = int(matrix[r, c])

                ax.text(
                    c,
                    r,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if value > threshold else "black",
                    fontsize=8
                )

        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "ABO-BTI Test Set — Decision Tree Confusion Matrices"
    )

    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(run_sample_inference=False, compare_classifiers=False):

    print("=" * 75)
    print("AGGLUTOPONET — PRIMARY CLASSIFIER: DECISION TREE")
    print("=" * 75)

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = config.BASE_DIR / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize experiment tracking.
    tracker = tracker_mod.ExperimentTracker(
        project_name=config.WANDB_PROJECT,
        use_wandb=config.USE_WANDB,
        log_dir=config.OUTPUT_DIR,
    )

    tracker.log_parameters({
        "dataset": "ABO-BTI",
        "cnn_backbone": "MobileNetV3-Small (precomputed features)",
        "cnn_feature_dim": config.CNN_FEATURE_DIM,
        "topological_feature_dim": config.TOTAL_TOPO_DIM,
        "fused_feature_dim": config.FUSED_FEATURE_DIM,
        "topological_weight": config.TOPOLOGICAL_WEIGHT,
        "primary_classifier": "DecisionTreeClassifier",
        "decision_tree_random_state": config.RANDOM_SEED,
        "decision_tree_max_depth": None,
        "decision_tree_min_samples_leaf": 1,
        "ridge_comparison_alpha": config.REGULARIZATION_ALPHA,
    })

    # 2. Dataset inventory, diagnostics, and ROI tokenization.
    records = prep_mod.load_data(
        config.DATA_DIR,
        config.CLASSES
    )

    unique_records = prep_mod.filter_pairs(records)

    if not unique_records:
        raise RuntimeError(
            f"No dataset images found under {config.DATA_DIR}"
        )

    prep_mod.save_clean_data(
        unique_records,
        config.OUTPUT_DIR / "cleaned_manifest.tsv"
    )

    analysis_mod.sentence_statistics(unique_records)
    analysis_mod.vocabulary_analysis(unique_records)

    analysis_mod.plot_length_distribution(
        unique_records,
        config.OUTPUT_DIR / "class_distribution.png"
    )

    tok_mod.build_vocabulary(config.ROI_BOXES)

    tokens = tok_mod.encode_sentence(
        unique_records[0]["path"],
        config.ROI_BOXES
    )

    tokens = tok_mod.pad_sequences(tokens)

    print(
        f"[Main] Tokenized one slide into "
        f"{len(tokens)} reaction wells."
    )

    # 3. Load the packaged feature arrays.
    feature_path = checkpoint_dir / "extracted_features.npz"

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Required feature file not found: {feature_path}"
        )

    with np.load(feature_path, allow_pickle=False) as data:

        required = [
            "cnn_train",
            "topo_train",
            "y_train",
            "cnn_test",
            "topo_test",
            "y_test",
        ]

        missing = [
            key for key in required
            if key not in data.files
        ]

        if missing:
            raise KeyError(
                f"Feature file is missing arrays: {missing}"
            )

        cnn_train = np.asarray(
            data["cnn_train"], dtype=float
        )

        topo_train = np.asarray(
            data["topo_train"], dtype=float
        )

        y_train = np.asarray(
            data["y_train"], dtype=int
        )

        cnn_test = np.asarray(
            data["cnn_test"], dtype=float
        )

        topo_test = np.asarray(
            data["topo_test"], dtype=float
        )

        y_test = np.asarray(
            data["y_test"], dtype=int
        )

    expected = {
        "cnn_train": (
            len(y_train),
            config.CNN_FEATURE_DIM
        ),

        "topo_train": (
            len(y_train),
            config.TOTAL_TOPO_DIM
        ),

        "cnn_test": (
            len(y_test),
            config.CNN_FEATURE_DIM
        ),

        "topo_test": (
            len(y_test),
            config.TOTAL_TOPO_DIM
        ),
    }

    actual = {
        "cnn_train": cnn_train.shape,
        "topo_train": topo_train.shape,
        "cnn_test": cnn_test.shape,
        "topo_test": topo_test.shape,
    }

    for key, shape in expected.items():

        if actual[key] != shape:
            raise ValueError(
                f"{key} has shape {actual[key]}; "
                f"expected {shape}"
            )

    valid_ids = set(range(len(config.CLASSES)))

    if (
        not set(np.unique(y_train)).issubset(valid_ids)
        or not set(np.unique(y_test)).issubset(valid_ids)
    ):
        raise ValueError(
            "Feature file contains class IDs outside the configured class range."
        )

    if not len(y_train) or not len(y_test):
        raise ValueError(
            "Training and test partitions must not be empty."
        )

    if len(y_train) != 86 or len(y_test) != 18:
        print(
            "[Warning] Feature arrays do not match "
            "the expected 86/18 sample counts."
        )

    print(
        f"[Main] Training: {len(y_train)} | "
        f"Test: {len(y_test)}"
    )

    # 4. Fit scalers on training features only.
    cnn_train_scaled, cnn_scaler = (
        fusion_mod.project_embeddings(cnn_train)
    )

    cnn_test_scaled, _ = (
        fusion_mod.project_embeddings(cnn_test, cnn_scaler)
    )

    topo_train_scaled, topo_scaler = (
        fusion_mod.project_embeddings(topo_train)
    )

    topo_test_scaled, _ = (
        fusion_mod.project_embeddings(topo_test, topo_scaler)
    )

    weight = float(config.TOPOLOGICAL_WEIGHT)

    fused_train = np.hstack([
        cnn_train_scaled,
        weight * topo_train_scaled
    ])

    fused_test = np.hstack([
        cnn_test_scaled,
        weight * topo_test_scaled
    ])

    # 5. CNN-only Decision Tree baseline.
    # Parameters match the Decision Tree in the 10-classifier benchmark.

    tree_args = {
        "random_state": config.RANDOM_SEED
    }

    print("\n--- CNN-only baseline: Decision Tree ---")

    cnn_model = DecisionTreeClassifier(**tree_args)

    cnn_train_accuracy = train_mod.train_epoch(
        cnn_model,
        cnn_train_scaled,
        y_train
    )

    cnn_validation = train_mod.validate_epoch(
        cnn_model,
        cnn_test_scaled,
        y_test
    )

    cnn_predictions = np.asarray(
        cnn_validation["predictions"],
        dtype=int
    )

    cnn_metrics = eval_mod.evaluate_all_metrics(
        y_test,
        cnn_predictions,
        config.CLASSES
    )

    print(
        f"[CNN-only + Decision Tree] Accuracy: "
        f"{cnn_metrics['Accuracy (%)']:.2f}% "
        f"({cnn_metrics['Correct_Samples']}) | "
        f"Macro-F1: {cnn_metrics['Macro_F1 (%)']:.2f}%"
    )

    # 6. Fused AggluTopoNet Decision Tree.

    print("\n--- AggluTopoNet fused model: Decision Tree ---")

    fused_model = DecisionTreeClassifier(**tree_args)

    fused_train_accuracy = train_mod.train_epoch(
        fused_model,
        fused_train,
        y_train
    )

    fused_validation = train_mod.validate_epoch(
        fused_model,
        fused_test,
        y_test
    )

    fused_predictions = np.asarray(
        fused_validation["predictions"],
        dtype=int
    )

    fused_metrics = eval_mod.evaluate_all_metrics(
        y_test,
        fused_predictions,
        config.CLASSES
    )

    print(
        f"[AggluTopoNet + Decision Tree] Accuracy: "
        f"{fused_metrics['Accuracy (%)']:.2f}% "
        f"({fused_metrics['Correct_Samples']}) | "
        f"Macro-F1: {fused_metrics['Macro_F1 (%)']:.2f}%"
    )

    # 7. Save both classifiers and the inference bundle.

    train_mod.save_checkpoint(
        cnn_model,
        config.OUTPUT_DIR / "cnn_only_decision_tree_model.joblib"
    )

    train_mod.save_checkpoint(
        fused_model,
        checkpoint_dir / "agglutoponet_decision_tree_model.joblib"
    )

    bundle = {
        "classifier_name": "DecisionTreeClassifier",
        "model": fused_model,
        "cnn_scaler": cnn_scaler,
        "topology_scaler": topo_scaler,
        "topology_weight": weight,
        "class_names": list(config.CLASSES),

        "feature_dimensions": {
            "cnn": config.CNN_FEATURE_DIM,
            "topology": config.TOTAL_TOPO_DIM,
            "fused": config.FUSED_FEATURE_DIM,
        },
    }

    joblib.dump(
        bundle,
        config.OUTPUT_DIR /
        "agglutoponet_decision_tree_pipeline.joblib"
    )

    _save_predictions(
        config.OUTPUT_DIR /
        "primary_model_test_predictions.csv",
        y_test,
        cnn_predictions,
        fused_predictions,
    )

    # 8. Save result tables and run details.

    import pandas as pd

    results_table = pd.DataFrame([
        {
            "Model": "CNN-only + Decision Tree",
            "Feature Dimensions": config.CNN_FEATURE_DIM,
            **_without_confusion_matrix(cnn_metrics),
        },
        {
            "Model": "AggluTopoNet + Decision Tree",
            "Feature Dimensions": config.FUSED_FEATURE_DIM,
            **_without_confusion_matrix(fused_metrics),
        },
    ])

    results_table.to_csv(
        config.OUTPUT_DIR /
        "primary_decision_tree_results.csv",
        index=False
    )

    run_results = {

        "primary_classifier": "DecisionTreeClassifier",

        "decision_tree_parameters": {
            "random_state": int(config.RANDOM_SEED),
            "max_depth": None,
            "min_samples_leaf": 1,
            "class_weight": None,
        },

        "feature_setup": {
            "training_samples": int(len(y_train)),
            "test_samples": int(len(y_test)),
            "cnn_features": int(config.CNN_FEATURE_DIM),
            "topological_features": int(config.TOTAL_TOPO_DIM),
            "fused_features": int(config.FUSED_FEATURE_DIM),
            "topology_weight": weight,
            "scalers_fit_on": "training partition only",
            "feature_file": feature_path.name,
        },

        "cnn_only": {
            "training_accuracy_percent": round(
                float(cnn_train_accuracy) * 100, 2
            ),
            **_without_confusion_matrix(cnn_metrics),
            "confusion_matrix": (
                cnn_metrics["Confusion_Matrix"].tolist()
            ),
        },

        "agglutoponet_fused": {
            "training_accuracy_percent": round(
                float(fused_train_accuracy) * 100, 2
            ),
            **_without_confusion_matrix(fused_metrics),
            "confusion_matrix": (
                fused_metrics["Confusion_Matrix"].tolist()
            ),
        },

        "model_selection_note": (
            "Decision Tree was selected after reviewing the shared "
            "18-image test-set comparison. Ridge achieved stronger "
            "training-only 3-fold CV Macro-F1. Because the shared "
            "test set informed model selection, these test scores "
            "are descriptive, not an untouched final estimate "
            "of generalization."
        ),
    }

    (config.OUTPUT_DIR / "primary_model_results.json").write_text(
        json.dumps(run_results, indent=2),
        encoding="utf-8"
    )

    # 9. Generate charts labelled for the Decision Tree experiment.

    _save_metric_chart(
        cnn_metrics,
        fused_metrics,
        config.OUTPUT_DIR /
        "decision_tree_metrics_comparison.png"
    )

    _save_confusion_chart(
        cnn_metrics["Confusion_Matrix"],
        fused_metrics["Confusion_Matrix"],
        config.OUTPUT_DIR /
        "decision_tree_confusion_matrices.png"
    )

    vis_mod.plot_embeddings(
        topo_train_scaled,
        config.OUTPUT_DIR / "embedding_distribution.png"
    )

    # 10. Log metrics and save experiment summary.

    tracker.log_metrics({

        "cnn_only_accuracy":
            cnn_metrics["Accuracy (%)"],

        "cnn_only_macro_f1":
            cnn_metrics["Macro_F1 (%)"],

        "agglutoponet_accuracy":
            fused_metrics["Accuracy (%)"],

        "agglutoponet_macro_f1":
            fused_metrics["Macro_F1 (%)"],

        "accuracy_gain_percentage_points":
            fused_metrics["Accuracy (%)"] -
            cnn_metrics["Accuracy (%)"],

        "macro_f1_gain_percentage_points":
            fused_metrics["Macro_F1 (%)"] -
            cnn_metrics["Macro_F1 (%)"],
    })

    tracker.compare_experiments(
        config.OUTPUT_DIR / "experiment_summary.json"
    )

    # 11. Optional raw-image inference.
    # Requires GUDHI and pretrained MobileNetV3 weights.

    if run_sample_inference:

        sample = unique_records[0]

        predicted = infer_mod.translate(
            sample["path"],
            fused_model,
            cnn_scaler,
            topo_scaler,
            config.ROI_BOXES,
            config.CLASSES,
            weight=weight,
        )

        print(
            f"[Inference] True: {sample['class_name']} | "
            f"Predicted: {predicted}"
        )

    else:
        print(
            "[Inference] Skipped; "
            "using the precomputed-feature experiment."
        )

    print("\n" + "=" * 75)

    print(
        f"PIPELINE COMPLETE | CNN-only Decision Tree: "
        f"{cnn_metrics['Accuracy (%)']:.2f}% "
        f"({cnn_metrics['Correct_Samples']}) -> "
        f"AggluTopoNet Decision Tree: "
        f"{fused_metrics['Accuracy (%)']:.2f}% "
        f"({fused_metrics['Correct_Samples']})"
    )

    print("=" * 75)

    # 12. Optional 10-classifier benchmark.
    # Ridge Classifier remains included in this comparison.

    if compare_classifiers:

        comparison_mod = importlib.import_module(
            "18_classifier_comparison"
        )

        print(
            "\n[Main] Running the 10-classifier comparison "
            "(Ridge included)."
        )

        comparison_mod.run_comparison()

    return run_results


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Run AggluTopoNet with Decision Tree "
            "as the primary classifier."
        )
    )

    parser.add_argument(
        "--compare-classifiers",
        action="store_true",
        help=(
            "Run the 10-classifier comparison "
            "after the main pipeline."
        ),
    )

    parser.add_argument(
        "--skip-sample-inference",
        action="store_true",
        help=(
            "Skip optional raw-image inference "
            "(requires GUDHI and pretrained weights)."
        ),
    )

    parser.add_argument(
        "--run-sample-inference",
        action="store_true",
        help=(
            "Run optional raw-image inference "
            "(requires GUDHI and pretrained weights)."
        ),
    )

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()

    run_inference = (
        args.run_sample_inference
        and not args.skip_sample_inference
    )

    main(
        run_sample_inference=run_inference,
        compare_classifiers=args.compare_classifiers,
    )
