import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier, Pool

from ddi_model_common import (
    FEATURE_COLUMNS,
    binary_metrics,
    load_dataset,
    split_by_document,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate a CatBoost classifier for no_effect labels in "
            "edges_clean.parquet, matched to the source interaction workbook."
        )
    )
    parser.add_argument("--input", type=Path, default=Path("edges_clean.parquet"))
    parser.add_argument(
        "--workbook", type=Path, default=Path("edges_reduced 1.xlsx")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("catboost_evaluation_edges_clean"),
    )
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--thread-count", type=int, default=4)
    args = parser.parse_args()

    rows, matched_rows, unknown_rows = load_dataset(args.input, args.workbook)
    train_rows, test_rows, document_count, test_document_count = split_by_document(
        rows, args.test_fraction, args.seed
    )
    x_train = pd.DataFrame(train_rows)[FEATURE_COLUMNS]
    x_test = pd.DataFrame(test_rows)[FEATURE_COLUMNS]
    y_train = [row["no_effect"] for row in train_rows]
    y_test = [row["no_effect"] for row in test_rows]

    model = CatBoostClassifier(
        iterations=args.iterations,
        depth=8,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=args.seed,
        thread_count=args.thread_count,
        verbose=100,
        allow_writing_files=False,
    )
    train_pool = Pool(
        x_train,
        label=y_train,
        cat_features=FEATURE_COLUMNS,
    )
    test_pool = Pool(
        x_test,
        label=y_test,
        cat_features=FEATURE_COLUMNS,
    )
    model.fit(train_pool)
    raw_predictions = model.predict(test_pool).reshape(-1).tolist()
    predicted_labels = [str(value) for value in raw_predictions]

    overall_metrics = binary_metrics(y_test, predicted_labels, positive_label="0")
    per_effect = {}
    effect_indices = defaultdict(list)
    for index, row in enumerate(test_rows):
        effect_indices[row["effect"]].append(index)
    for effect, indices in sorted(effect_indices.items()):
        per_effect[effect] = binary_metrics(
            [y_test[index] for index in indices],
            [predicted_labels[index] for index in indices],
            positive_label="0",
        )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "catboost_no_effect.cbm"
    model.save_model(str(model_path))

    feature_importance = [
        {"feature": feature, "importance": float(importance)}
        for feature, importance in zip(
            FEATURE_COLUMNS, model.get_feature_importance(train_pool)
        )
    ]
    feature_importance.sort(key=lambda row: row["importance"], reverse=True)

    summary = {
        "method": "CatBoost categorical binary classifier",
        "target": "no_effect",
        "positive_class": "no_effect=0 (recorded effect present)",
        "negative_class": "no_effect=1 (recorded effect absent)",
        "input": args.input.name,
        "label_source": (
            f"Exact-field match to {args.workbook.name} using drug CIDs, "
            "interaction label, effect, zip entry, and source interaction ID."
        ),
        "features": FEATURE_COLUMNS,
        "split_unit": "zip_entry source document",
        "test_fraction": args.test_fraction,
        "seed": args.seed,
        "catboost_parameters": {
            "iterations": args.iterations,
            "depth": 8,
            "learning_rate": 0.05,
            "auto_class_weights": "Balanced",
            "thread_count": args.thread_count,
        },
        "source_documents_total": document_count,
        "source_documents_test": test_document_count,
        "source_documents_train": document_count - test_document_count,
        "row_counts": {
            "parquet_rows": matched_rows + unknown_rows,
            "labeled_rows_used": matched_rows,
            "rows_excluded_unmatched_label": unknown_rows,
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "train_no_effect_0_rows": y_train.count("0"),
            "train_no_effect_1_rows": y_train.count("1"),
            "test_no_effect_0_rows": y_test.count("0"),
            "test_no_effect_1_rows": y_test.count("1"),
        },
        "metrics": overall_metrics,
        "per_effect": per_effect,
        "feature_importance": feature_importance,
        "limitations": [
            "Metrics cover only rows matched to a no_effect label and held-out "
            "documents.",
            "Unseen drug pairs may still occur in both train and test documents; "
            "this split evaluates document holdout, not cold-start drug pairs.",
            "Rows are evidence records and may not be independent clinical "
            "observations.",
            "This predicts recorded labels and is not a clinical safety verdict.",
        ],
        "model_file": model_path.name,
    }
    metrics_path = output_dir / "catboost_metrics.json"
    metrics_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    predictions_path = output_dir / "catboost_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "pair_cid_1",
                "pair_cid_2",
                "interaction_label",
                "effect",
                "actual_no_effect",
                "predicted_no_effect",
                "correct",
            ],
        )
        writer.writeheader()
        for row, prediction in zip(test_rows, predicted_labels):
            cid_1, cid_2 = sorted(
                (row["drug_pair_cid_1"], row["drug_pair_cid_2"])
            )
            writer.writerow(
                {
                    "pair_cid_1": cid_1,
                    "pair_cid_2": cid_2,
                    "interaction_label": row["interaction_label"],
                    "effect": row["effect"],
                    "actual_no_effect": row["no_effect"],
                    "predicted_no_effect": prediction,
                    "correct": row["no_effect"] == prediction,
                }
            )

    print(f"Labeled rows used: {matched_rows}")
    print(f"Rows excluded without matched labels: {unknown_rows}")
    print(f"Training rows: {len(train_rows)}; test rows: {len(test_rows)}")
    print(f"Test rows by no_effect: 0={y_test.count('0')}, 1={y_test.count('1')}")
    print(f"Accuracy: {overall_metrics['accuracy']:.4f}")
    print(f"Balanced accuracy: {overall_metrics['balanced_accuracy']:.4f}")
    print(
        "Positive-class precision / recall / F1: "
        f"{overall_metrics['precision']:.4f} / "
        f"{overall_metrics['recall']:.4f} / "
        f"{overall_metrics['f1']:.4f}"
    )
    print(f"Negative-class specificity: {overall_metrics['specificity']:.4f}")
    print(f"Metrics: {metrics_path.resolve()}")
    print(f"Predictions: {predictions_path.resolve()}")
    print(f"Model: {model_path.resolve()}")


if __name__ == "__main__":
    main()
