#!/usr/bin/env python3
"""Train and use a standard-library logistic-regression model for the supplied XLSX."""

import argparse
import json
import math
import posixpath
import random
import re
import statistics
import zipfile
from pathlib import Path
from xml.etree import ElementTree


NUMERIC_FEATURES = (
    "age",
    "blood_pressure",
    "cholesterol",
    "bmi",
    "physical_activity",
    "stress_level",
)
CATEGORICAL_FEATURES = (
    "sex",
    "smoker",
    "diabetes",
    "family_history",
)
TARGET = "heart_disease"
SEED = 42
ITERATIONS = 4000
LEARNING_RATE = 0.1
L2_STRENGTH = 0.01
MODEL_VERSION = 1
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = SCRIPT_DIR.parents[1] / "hospital_synthetic_dataset (8).xlsx"
DEFAULT_MODEL = SCRIPT_DIR / "heart_disease_model.json"


def _column_index(cell_reference):
    letters = re.match(r"[A-Z]+", cell_reference)
    if not letters:
        raise ValueError("Invalid spreadsheet cell reference: " + cell_reference)
    value = 0
    for letter in letters.group(0):
        value = value * 26 + ord(letter) - ord("A") + 1
    return value - 1


def _local_name(tag):
    return tag.rsplit("}", 1)[-1]


def _excel_text(cell):
    inline = next((node for node in cell if _local_name(node.tag) == "is"), None)
    if inline is not None:
        return "".join(
            node.text or "" for node in inline.iter()
            if _local_name(node.tag) == "t"
        )
    value = next((node for node in cell if _local_name(node.tag) == "v"), None)
    return "" if value is None or value.text is None else value.text


def load_xlsx(path):
    """Read the first worksheet from an XLSX file without third-party packages."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Dataset not found: " + str(path))

    with zipfile.ZipFile(path) as workbook:
        names = set(workbook.namelist())
        shared_strings = []
        if "xl/sharedStrings.xml" in names:
            root = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
            shared_strings = [
                "".join(
                    node.text or "" for node in item.iter()
                    if _local_name(node.tag) == "t"
                )
                for item in root.iter() if _local_name(item.tag) == "si"
            ]

        book_root = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
        first_sheet = next(
            (node for node in book_root.iter() if _local_name(node.tag) == "sheet"),
            None,
        )
        if first_sheet is None:
            raise ValueError("The workbook does not contain a worksheet.")
        relation_id = next(
            (value for key, value in first_sheet.attrib.items()
             if key.endswith("}id")),
            None,
        )
        if relation_id is None:
            raise ValueError("Could not resolve the first worksheet.")

        rel_root = ElementTree.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
        target = next(
            (relation.attrib["Target"] for relation in rel_root.iter()
             if _local_name(relation.tag) == "Relationship"
             if relation.attrib.get("Id") == relation_id),
            None,
        )
        if target is None:
            raise ValueError("Could not find the first worksheet in workbook relationships.")
        sheet_path = posixpath.normpath(
            target.lstrip("/") if target.startswith("/") else posixpath.join("xl", target)
        )
        if sheet_path not in names:
            raise ValueError("Worksheet file is missing: " + sheet_path)

        sheet_root = ElementTree.fromstring(workbook.read(sheet_path))
        rows = []
        for row in sheet_root.iter():
            if _local_name(row.tag) != "row":
                continue
            values = {}
            for cell in row:
                if _local_name(cell.tag) != "c":
                    continue
                index = _column_index(cell.attrib.get("r", ""))
                value = _excel_text(cell)
                if cell.attrib.get("t") == "s" and value:
                    value = shared_strings[int(value)]
                values[index] = value
            if values:
                rows.append(values)

    if not rows:
        raise ValueError("The first worksheet is empty.")
    header_row = rows[0]
    headers = [header_row.get(i, "").strip() for i in range(max(header_row) + 1)]
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + (TARGET,))
    missing_columns = sorted(required.difference(headers))
    if missing_columns:
        raise ValueError("Workbook is missing required columns: " + ", ".join(missing_columns))

    records = []
    for row_number, row in enumerate(rows[1:], start=2):
        if not any(value.strip() for value in row.values()):
            continue
        record = {headers[index]: row.get(index, "").strip()
                  for index in range(len(headers)) if headers[index]}
        try:
            for feature in NUMERIC_FEATURES:
                record[feature] = float(record[feature])
                if not math.isfinite(record[feature]):
                    raise ValueError("must be finite")
            target_value = float(record[TARGET])
            if not math.isfinite(target_value) or target_value not in (0.0, 1.0):
                raise ValueError("must be 0 or 1")
            record[TARGET] = int(target_value)
            for feature in CATEGORICAL_FEATURES:
                if not record[feature]:
                    raise ValueError("must not be empty")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Invalid or missing value in worksheet row {}: {}".format(row_number, error)
            ) from error
        records.append(record)

    if len(records) < 4:
        raise ValueError("At least four valid data rows are required.")
    if {record[TARGET] for record in records} != {0, 1}:
        raise ValueError("The target column must contain both 0 and 1.")
    return records


def _fit_preprocessor(records):
    means = {}
    scales = {}
    for feature in NUMERIC_FEATURES:
        values = [record[feature] for record in records]
        means[feature] = statistics.mean(values)
        scales[feature] = statistics.pstdev(values)
        if scales[feature] == 0:
            scales[feature] = 1.0
    categories = {
        feature: sorted({record[feature] for record in records})
        for feature in CATEGORICAL_FEATURES
    }
    return {"means": means, "scales": scales, "categories": categories}


def _encode(record, preprocessor):
    values = []
    for feature in NUMERIC_FEATURES:
        try:
            raw = float(record[feature])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Missing or invalid numeric feature: " + feature) from error
        if not math.isfinite(raw):
            raise ValueError("Feature must be finite: " + feature)
        values.append((raw - preprocessor["means"][feature]) / preprocessor["scales"][feature])

    for feature in CATEGORICAL_FEATURES:
        category = str(record.get(feature, "")).strip()
        if category not in preprocessor["categories"][feature]:
            raise ValueError(
                "Unknown value {!r} for {}. Expected one of: {}".format(
                    category, feature, ", ".join(preprocessor["categories"][feature])
                )
            )
        values.extend(
            1.0 if category == known else 0.0
            for known in preprocessor["categories"][feature]
        )
    return values


def _sigmoid(value):
    value = max(-35.0, min(35.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def _fit_logistic(features, labels):
    weights = [0.0] * len(features[0])
    intercept = 0.0
    count = len(labels)
    for _ in range(ITERATIONS):
        gradients = [0.0] * len(weights)
        intercept_gradient = 0.0
        for row, label in zip(features, labels):
            probability = _sigmoid(intercept + sum(w * x for w, x in zip(weights, row)))
            error = probability - label
            intercept_gradient += error
            for index, value in enumerate(row):
                gradients[index] += error * value

        intercept -= LEARNING_RATE * intercept_gradient / count
        for index in range(len(weights)):
            gradient = gradients[index] / count + L2_STRENGTH * weights[index]
            weights[index] -= LEARNING_RATE * gradient
    return {"intercept": intercept, "weights": weights}


def _probability(encoded, model):
    score = model["intercept"] + sum(
        weight * value for weight, value in zip(model["weights"], encoded)
    )
    return _sigmoid(score)


def _metrics(labels, probabilities):
    predictions = [int(probability >= 0.5) for probability in probabilities]
    true_positive = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    true_negative = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    false_positive = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    false_negative = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    positives = [score for score, label in zip(probabilities, labels) if label == 1]
    negatives = [score for score, label in zip(probabilities, labels) if label == 0]
    auc = (
        sum(1.0 if positive > negative else 0.5 if positive == negative else 0.0
            for positive in positives for negative in negatives)
        / (len(positives) * len(negatives))
        if positives and negatives else 0.0
    )
    return {
        "accuracy": (true_positive + true_negative) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": {
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        },
        "test_rows": len(labels),
    }


def _stratified_split(records):
    grouped = {0: [], 1: []}
    for record in records:
        grouped[record[TARGET]].append(record)
    rng = random.Random(SEED)
    test_records = []
    train_records = []
    for label in (0, 1):
        group = grouped[label][:]
        rng.shuffle(group)
        test_count = max(1, round(len(group) * 0.2))
        if len(group) - test_count < 1:
            raise ValueError("Each target class needs at least two rows.")
        test_records.extend(group[:test_count])
        train_records.extend(group[test_count:])
    rng.shuffle(test_records)
    rng.shuffle(train_records)
    return train_records, test_records


def train(records):
    train_records, test_records = _stratified_split(records)
    evaluation_preprocessor = _fit_preprocessor(train_records)
    evaluation_features = [
        _encode(record, evaluation_preprocessor) for record in train_records
    ]
    evaluation_model = _fit_logistic(
        evaluation_features, [record[TARGET] for record in train_records]
    )
    test_features = [
        _encode(record, evaluation_preprocessor) for record in test_records
    ]
    metrics = _metrics(
        [record[TARGET] for record in test_records],
        [_probability(row, evaluation_model) for row in test_features],
    )

    final_preprocessor = _fit_preprocessor(records)
    final_features = [_encode(record, final_preprocessor) for record in records]
    final_model = _fit_logistic(final_features, [record[TARGET] for record in records])
    artifact = {
        "model_version": MODEL_VERSION,
        "algorithm": "logistic_regression",
        "threshold": 0.5,
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "target": TARGET,
        "preprocessor": final_preprocessor,
        "intercept": final_model["intercept"],
        "weights": final_model["weights"],
        "training_rows": len(records),
        "evaluation": {
            "method": "stratified 80/20 holdout; preprocessing fit on training split only",
            "seed": SEED,
            **metrics,
        },
        "warning": (
            "Trained on synthetic data for educational use only. "
            "Not validated for clinical decisions or future disease onset."
        ),
    }
    return artifact


def _load_model(path):
    with Path(path).open("r", encoding="utf-8") as file:
        artifact = json.load(file)
    if artifact.get("model_version") != MODEL_VERSION:
        raise ValueError("Unsupported or invalid model file: " + str(path))
    return artifact


def _save_model(path, artifact):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(artifact, file, indent=2)
        file.write("\n")


def _print_metrics(artifact):
    metrics = artifact["evaluation"]
    print("Training rows: {}".format(artifact["training_rows"]))
    print("Held-out test rows: {}".format(metrics["test_rows"]))
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print("{}: {:.3f}".format(key.replace("_", " ").title(), metrics[key]))
    print("Confusion matrix (TN, FP, FN, TP): {}".format(
        metrics["confusion_matrix"]
    ))


def _parser():
    parser = argparse.ArgumentParser(
        description="Train and use an educational heart-disease label classifier."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Train/evaluate and save the model.")
    train_parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)

    predict_parser = commands.add_parser("predict", help="Estimate the dataset label for one record.")
    predict_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    predict_parser.add_argument("--age", required=True, type=float)
    predict_parser.add_argument("--sex", required=True)
    predict_parser.add_argument("--blood-pressure", required=True, type=float, dest="blood_pressure")
    predict_parser.add_argument("--cholesterol", required=True, type=float)
    predict_parser.add_argument("--bmi", required=True, type=float)
    predict_parser.add_argument("--smoker", required=True)
    predict_parser.add_argument("--diabetes", required=True)
    predict_parser.add_argument("--physical-activity", required=True, type=float, dest="physical_activity")
    predict_parser.add_argument("--family-history", required=True, dest="family_history")
    predict_parser.add_argument("--stress-level", required=True, type=float, dest="stress_level")
    return parser


def main():
    args = _parser().parse_args()
    if args.command == "train":
        records = load_xlsx(args.data)
        artifact = train(records)
        _save_model(args.model, artifact)
        _print_metrics(artifact)
        print("Saved model: {}".format(args.model.resolve()))
        print("Warning: synthetic-data educational model; not for clinical use.")
    else:
        artifact = _load_model(args.model)
        record = {
            feature: getattr(args, feature)
            for feature in NUMERIC_FEATURES + CATEGORICAL_FEATURES
        }
        probability = _probability(
            _encode(record, artifact["preprocessor"]),
            {"intercept": artifact["intercept"], "weights": artifact["weights"]},
        )
        prediction = int(probability >= artifact["threshold"])
        print("Predicted heart_disease label: {}".format(prediction))
        print("Estimated probability of label 1: {:.1%}".format(probability))
        print("Warning: synthetic-data educational model; not a diagnosis or future-risk forecast.")


if __name__ == "__main__":
    main()
