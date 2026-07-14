"""OCR and structured-field evaluation with explicit failure diagnostics."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


def normalize(value: str | None) -> str:
    """Normalize punctuation and case for field-level comparisons."""

    return re.sub(r"[^a-z0-9]", "", (value or "").casefold())


def edit_distance(left: str, right: str) -> int:
    """Compute Levenshtein distance with linear memory."""

    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, start=1):
        current = [row]
        for column, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def ocr_metrics(predicted: str, expected: str) -> dict[str, float]:
    """Calculate case-insensitive word F1 and character error rate."""

    predicted_words = Counter(re.findall(r"[a-z0-9]+", predicted.casefold()))
    expected_words = Counter(re.findall(r"[a-z0-9]+", expected.casefold()))
    correct = sum((predicted_words & expected_words).values())
    precision = correct / sum(predicted_words.values()) if predicted_words else 0.0
    recall = correct / sum(expected_words.values()) if expected_words else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    compact_predicted = " ".join(predicted.casefold().split())
    compact_expected = " ".join(expected.casefold().split())
    cer = edit_distance(compact_predicted, compact_expected) / max(len(compact_expected), 1)
    return {"word_precision": precision, "word_recall": recall, "word_f1": f1, "cer": cer}


def evaluate_directory(predictions_dir: Path, ground_truth_path: Path) -> dict[str, Any]:
    """Compare pipeline JSON files with JSONL ground truth."""

    truth = {
        record["document_id"]: record
        for record in (
            json.loads(line)
            for line in ground_truth_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    documents: list[dict[str, Any]] = []
    field_hits = Counter()
    field_counts = Counter()
    extractors = Counter()

    for document_id, expected in truth.items():
        prediction_path = predictions_dir / f"{document_id}.json"
        if not prediction_path.exists():
            documents.append({"document_id": document_id, "failures": ["missing_prediction"]})
            continue
        predicted = json.loads(prediction_path.read_text(encoding="utf-8"))
        extractors[predicted.get("extractor", "unknown")] += 1
        ocr = ocr_metrics(predicted["ocr"]["raw_text"], expected["raw_text"])
        actual_receipt = predicted["receipt"]
        expected_receipt = expected["receipt"]
        fields: dict[str, bool] = {}
        for field in ("vendor", "date", "total"):
            fields[field] = normalize(actual_receipt.get(field)) == normalize(
                expected_receipt.get(field)
            )
            field_hits[field] += fields[field]
            field_counts[field] += 1

        expected_items = {normalize(item["name"]) for item in expected_receipt.get("items", [])}
        actual_items = {normalize(item["name"]) for item in actual_receipt.get("items", [])}
        expected_items.discard("")
        actual_items.discard("")
        item_precision = (
            len(actual_items & expected_items) / len(actual_items) if actual_items else 0.0
        )
        item_recall = (
            len(actual_items & expected_items) / len(expected_items) if expected_items else 1.0
        )
        failures = _classify_failures(
            ocr=ocr,
            confidence=float(predicted["ocr"].get("mean_confidence", 0)),
            fields=fields,
            item_recall=item_recall,
        )
        documents.append(
            {
                "document_id": document_id,
                "ocr": ocr,
                "fields": fields,
                "item_precision": item_precision,
                "item_recall": item_recall,
                "failures": failures,
            }
        )

    scored = [document for document in documents if "ocr" in document]
    report = {
        "documents_expected": len(truth),
        "documents_scored": len(scored),
        "extractors": dict(extractors),
        "ocr": {
            metric: _mean(document["ocr"][metric] for document in scored)
            for metric in ("word_precision", "word_recall", "word_f1", "cer")
        },
        "field_accuracy": {
            field: field_hits[field] / field_counts[field] if field_counts[field] else 0.0
            for field in ("vendor", "date", "total")
        },
        "item_precision": _mean(document["item_precision"] for document in scored),
        "item_recall": _mean(document["item_recall"] for document in scored),
        "failure_counts": dict(
            Counter(failure for document in documents for failure in document["failures"])
        ),
        "documents": documents,
    }
    return report


def report_markdown(report: dict[str, Any]) -> str:
    """Render a compact human-readable evaluation summary."""

    ocr = report["ocr"]
    fields = report["field_accuracy"]
    failure_rows = (
        "\n".join(
            f"| {name} | {count} |" for name, count in sorted(report["failure_counts"].items())
        )
        or "| none | 0 |"
    )
    extractor_summary = ", ".join(
        f"{name} ({count})" for name, count in report["extractors"].items()
    )
    return f"""# Receipt Extraction Evaluation

Scored {report["documents_scored"]} of {report["documents_expected"]} expected receipts.
Structured extractors: {extractor_summary}.

## Aggregate metrics

| Metric | Score |
| --- | ---: |
| OCR word precision | {ocr["word_precision"]:.3f} |
| OCR word recall | {ocr["word_recall"]:.3f} |
| OCR word F1 | {ocr["word_f1"]:.3f} |
| OCR character error rate (lower is better) | {ocr["cer"]:.3f} |
| Vendor exact-match accuracy | {fields["vendor"]:.3f} |
| Date exact-match accuracy | {fields["date"]:.3f} |
| Total exact-match accuracy | {fields["total"]:.3f} |
| Item precision | {report["item_precision"]:.3f} |
| Item recall | {report["item_recall"]:.3f} |

## Common failure signals

| Signal | Receipts |
| --- | ---: |
{failure_rows}
"""


def _classify_failures(
    *, ocr: dict[str, float], confidence: float, fields: dict[str, bool], item_recall: float
) -> list[str]:
    failures: list[str] = []
    if confidence < 0.6:
        failures.append("low_ocr_confidence")
    if ocr["cer"] > 0.25:
        failures.append("high_character_error_rate")
    failures.extend(f"incorrect_{field}" for field, matched in fields.items() if not matched)
    if item_recall < 0.8:
        failures.append("missed_line_items")
    return failures


def _mean(values: Any) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
