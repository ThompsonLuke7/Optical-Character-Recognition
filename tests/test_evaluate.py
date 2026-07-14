import json

import pytest

from receipt_extractor.evaluate import edit_distance, evaluate_directory, normalize, ocr_metrics


def test_normalize_ignores_case_spacing_and_punctuation() -> None:
    assert normalize("MR D.I.Y. (M) SDN BHD") == normalize("mr diy m sdn bhd")


def test_edit_distance_known_example() -> None:
    assert edit_distance("kitten", "sitting") == 3


def test_ocr_metrics_penalize_missing_words() -> None:
    metrics = ocr_metrics("ACME TOTAL 10.00", "ACME DATE 1/1/2025 TOTAL 10.00")
    assert metrics["word_precision"] == 1.0
    assert metrics["word_recall"] < 1.0
    assert 0.0 < metrics["cer"] < 1.0


def test_evaluate_directory_reports_field_and_item_accuracy(tmp_path) -> None:
    ground_truth = tmp_path / "truth.jsonl"
    ground_truth.write_text(
        json.dumps(
            {
                "document_id": "sample",
                "raw_text": "ACME\nDATE 1/1/2025\nAPPLE 2.00\nTOTAL 2.00",
                "receipt": {
                    "vendor": "ACME",
                    "date": "1/1/2025",
                    "items": [{"name": "APPLE"}],
                    "total": "2.00",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    (predictions / "sample.json").write_text(
        json.dumps(
            {
                "ocr": {
                    "raw_text": "ACME\nDATE 1/1/2025\nAPPLE 2.00\nTOTAL 2.00",
                    "mean_confidence": 0.95,
                },
                "receipt": {
                    "vendor": "Acme",
                    "date": "1-1-2025",
                    "items": [{"name": "apple"}],
                    "total": "$2.00",
                },
            }
        ),
        encoding="utf-8",
    )

    report = evaluate_directory(predictions, ground_truth)

    assert report["documents_scored"] == 1
    assert report["ocr"]["word_f1"] == pytest.approx(1.0)
    assert report["field_accuracy"] == {"vendor": 1.0, "date": 1.0, "total": 1.0}
    assert report["item_recall"] == 1.0
    assert report["failure_counts"] == {}
