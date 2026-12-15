import random

import duckdb

from prepare_ddi_data import read_records


FEATURE_COLUMNS = [
    "drug_pair_cid_1",
    "drug_pair_cid_2",
    "interaction_label",
    "effect",
    "section",
]


def interaction_key(record):
    return tuple(
        record[name].strip()
        for name in (
            "drug1_cid",
            "drug2_cid",
            "interaction_label",
            "effect",
            "zip_entry",
            "source_interaction_id",
        )
    )


def load_labels(workbook_path):
    labels = {}
    for row_number, record in read_records(workbook_path):
        key = interaction_key(record)
        label = record["no_effect"].strip()
        if label not in {"0", "1"}:
            continue
        previous = labels.get(key)
        if previous is not None and previous != label:
            raise ValueError(
                f"Conflicting no_effect labels for the interaction at Excel row "
                f"{row_number}."
            )
        labels[key] = label
    return labels


def load_dataset(parquet_path, workbook_path):
    labels = load_labels(workbook_path)
    rows = []
    matched_rows = 0
    unknown_rows = 0

    with duckdb.connect() as connection:
        cursor = connection.execute(
            "SELECT drug1_cid, drug2_cid, interaction_label, effect, section, "
            "zip_entry, source_interaction_id FROM read_parquet(?)",
            [str(parquet_path.resolve())],
        )
        for values in cursor.fetchall():
            drug1, drug2, interaction_label, effect, section, document, source_id = (
                values
            )
            key = tuple(
                str(value).strip()
                for value in (
                    drug1,
                    drug2,
                    interaction_label,
                    effect,
                    document,
                    source_id,
                )
            )
            label = labels.get(key)
            if label is None:
                unknown_rows += 1
                continue
            if not all((drug1, drug2, interaction_label, effect, document)):
                raise ValueError("A labeled Parquet row is missing a required field.")

            cid_1, cid_2 = sorted((str(drug1), str(drug2)))
            rows.append(
                {
                    "drug_pair_cid_1": cid_1,
                    "drug_pair_cid_2": cid_2,
                    "interaction_label": str(interaction_label),
                    "effect": str(effect),
                    "section": str(section or ""),
                    "zip_entry": str(document),
                    "no_effect": label,
                }
            )
            matched_rows += 1

    if not rows:
        raise ValueError("No Parquet rows could be matched to no_effect labels.")
    if {row["no_effect"] for row in rows} != {"0", "1"}:
        raise ValueError("Both no_effect classes are required for binary training.")
    return rows, matched_rows, unknown_rows


def split_by_document(rows, test_fraction, seed):
    if not 0 < test_fraction < 1:
        raise ValueError("--test-fraction must be between 0 and 1.")

    documents = sorted({row["zip_entry"] for row in rows})
    if len(documents) < 2:
        raise ValueError("At least two source documents are required for a split.")

    random.Random(seed).shuffle(documents)
    test_document_count = round(len(documents) * test_fraction)
    test_document_count = min(max(test_document_count, 1), len(documents) - 1)
    test_documents = set(documents[:test_document_count])

    train_rows = [row for row in rows if row["zip_entry"] not in test_documents]
    test_rows = [row for row in rows if row["zip_entry"] in test_documents]
    return train_rows, test_rows, len(documents), test_document_count


def binary_metrics(actual, predicted, positive_label):
    true_positive = sum(
        observed == positive_label and estimate == positive_label
        for observed, estimate in zip(actual, predicted)
    )
    false_positive = sum(
        observed != positive_label and estimate == positive_label
        for observed, estimate in zip(actual, predicted)
    )
    true_negative = sum(
        observed != positive_label and estimate != positive_label
        for observed, estimate in zip(actual, predicted)
    )
    false_negative = sum(
        observed == positive_label and estimate != positive_label
        for observed, estimate in zip(actual, predicted)
    )
    positive_support = true_positive + false_negative
    negative_support = true_negative + false_positive
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = true_positive / positive_support if positive_support else 0.0
    specificity = true_negative / negative_support if negative_support else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    support = len(actual)
    return {
        "support": support,
        "positive_support": positive_support,
        "negative_support": negative_support,
        "predicted_positive": true_positive + false_positive,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "accuracy": (true_positive + true_negative) / support if support else 0.0,
        "balanced_accuracy": (recall + specificity) / 2,
    }
