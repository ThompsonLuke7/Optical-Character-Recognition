"""EasyOCR adapter kept behind a small, testable interface."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from receipt_extractor.models import OCRLine, OCRResult


class EasyOCREngine:
    """Load EasyOCR once and recognize any number of English receipts."""

    def __init__(self, languages: list[str] | None = None, gpu: bool = False) -> None:
        try:
            import easyocr
        except ImportError as exc:  # pragma: no cover - depends on optional heavyweight package
            raise RuntimeError(
                "EasyOCR is not installed. Run: python -m pip install -e '.[ocr]'"
            ) from exc
        model_dir = Path(os.getenv("EASYOCR_MODEL_DIR", ".models/easyocr"))
        model_dir.mkdir(parents=True, exist_ok=True)
        self._reader = easyocr.Reader(
            languages or ["en"], gpu=gpu, model_storage_directory=str(model_dir)
        )

    def recognize(self, image_path: Path) -> OCRResult:
        if not image_path.is_file():
            raise FileNotFoundError(f"Receipt image not found: {image_path}")

        detections: list[Any] = self._reader.readtext(str(image_path), detail=1, paragraph=False)
        lines = [
            OCRLine(
                bbox=[[float(value) for value in point] for point in bbox],
                text=str(text).strip(),
                confidence=float(confidence),
            )
            for bbox, text, confidence in detections
            if str(text).strip()
        ]
        lines.sort(key=_reading_order_key)
        raw_text = "\n".join(line.text for line in lines)
        mean_confidence = sum(line.confidence for line in lines) / len(lines) if lines else 0.0
        return OCRResult(
            image=str(image_path),
            raw_text=raw_text,
            mean_confidence=mean_confidence,
            lines=lines,
        )


def _reading_order_key(line: OCRLine) -> tuple[float, float]:
    """Approximate top-to-bottom, left-to-right receipt reading order."""

    if not line.bbox:
        return (0.0, 0.0)
    return (min(point[1] for point in line.bbox), min(point[0] for point in line.bbox))
