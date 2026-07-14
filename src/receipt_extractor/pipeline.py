"""Orchestration and JSON persistence for receipt extraction."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from receipt_extractor.llm import ReceiptExtractor
from receipt_extractor.models import ExtractionResult
from receipt_extractor.ocr import EasyOCREngine

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def discover_images(path: Path) -> list[Path]:
    """Return one image or all supported images directly within a directory."""

    if path.is_file():
        if path.suffix.casefold() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image type: {path.suffix}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    return sorted(
        candidate
        for candidate in path.iterdir()
        if candidate.is_file() and candidate.suffix.casefold() in IMAGE_SUFFIXES
    )


def run_pipeline(
    images: Iterable[Path],
    output_dir: Path,
    ocr: EasyOCREngine,
    extractor: ReceiptExtractor,
) -> list[ExtractionResult]:
    """Extract each image and write inspectable text plus structured JSON."""

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[ExtractionResult] = []
    for image in images:
        ocr_result = ocr.recognize(image)
        receipt = extractor.extract(ocr_result.raw_text)
        result = ExtractionResult(
            document_id=image.stem,
            ocr=ocr_result,
            receipt=receipt,
            extractor=extractor.name,
        )
        (output_dir / f"{image.stem}.txt").write_text(ocr_result.raw_text + "\n", encoding="utf-8")
        (output_dir / f"{image.stem}.json").write_text(
            json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        results.append(result)
    return results


def restructure_results(
    input_dir: Path, output_dir: Path, extractor: ReceiptExtractor
) -> list[ExtractionResult]:
    """Re-run structured extraction from cached OCR without invoking EasyOCR again."""

    paths = sorted(input_dir.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No extraction JSON files found in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[ExtractionResult] = []
    for path in paths:
        previous = ExtractionResult.model_validate_json(path.read_text(encoding="utf-8"))
        result = ExtractionResult(
            document_id=previous.document_id,
            ocr=previous.ocr,
            receipt=extractor.extract(previous.ocr.raw_text),
            extractor=extractor.name,
        )
        (output_dir / f"{result.document_id}.txt").write_text(
            result.ocr.raw_text + "\n", encoding="utf-8"
        )
        (output_dir / f"{result.document_id}.json").write_text(
            json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        results.append(result)
    return results
