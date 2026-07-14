from pathlib import Path

import pytest

from receipt_extractor.models import OCRResult, ReceiptData
from receipt_extractor.pipeline import discover_images, run_pipeline


class FakeOCR:
    def recognize(self, image_path: Path) -> OCRResult:
        return OCRResult(
            image=str(image_path), raw_text="ACME\nTOTAL 3.50", mean_confidence=0.9, lines=[]
        )


class FakeExtractor:
    name = "fake"

    def extract(self, raw_text: str) -> ReceiptData:
        assert "TOTAL" in raw_text
        return ReceiptData(vendor="ACME", total="3.50")


def test_pipeline_writes_raw_and_structured_outputs(tmp_path) -> None:
    image = tmp_path / "receipt.jpg"
    image.write_bytes(b"not decoded by the fake")
    output = tmp_path / "output"

    results = run_pipeline([image], output, FakeOCR(), FakeExtractor())

    assert len(results) == 1
    assert (output / "receipt.txt").read_text(encoding="utf-8") == "ACME\nTOTAL 3.50\n"
    assert '"total": "3.50"' in (output / "receipt.json").read_text(encoding="utf-8")


def test_discover_images_filters_and_sorts(tmp_path) -> None:
    (tmp_path / "b.png").write_bytes(b"")
    (tmp_path / "a.JPG").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    assert [path.name for path in discover_images(tmp_path)] == ["a.JPG", "b.png"]


def test_discover_images_rejects_unsupported_file(tmp_path) -> None:
    path = tmp_path / "receipt.pdf"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="Unsupported"):
        discover_images(path)
