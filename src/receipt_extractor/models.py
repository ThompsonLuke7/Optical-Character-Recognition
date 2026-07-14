"""Shared data contracts for extraction and evaluation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ReceiptItem(BaseModel):
    """One purchased line item, using strings to preserve printed precision."""

    name: str = Field(description="Item description exactly as supported by the OCR text")
    quantity: float | None = Field(default=None, description="Purchased quantity, if printed")
    unit_price: str | None = Field(default=None, description="Printed unit price without guessing")
    amount: str | None = Field(default=None, description="Printed line total without guessing")


class ReceiptData(BaseModel):
    """Normalized receipt fields returned by a structured extractor."""

    vendor: str | None = Field(default=None, description="Merchant or company name")
    date: str | None = Field(default=None, description="Date as printed on the receipt")
    items: list[ReceiptItem] = Field(default_factory=list)
    total: str | None = Field(
        default=None, description="Final amount paid, without currency symbol"
    )
    currency: str | None = Field(default=None, description="ISO 4217 code when it can be inferred")


class OCRLine(BaseModel):
    """One OCR detection with geometry and confidence."""

    text: str
    confidence: float
    bbox: list[list[float]]


class OCRResult(BaseModel):
    """Raw OCR output for one source image."""

    image: str
    raw_text: str
    mean_confidence: float
    lines: list[OCRLine]


class ExtractionResult(BaseModel):
    """Persisted output from both pipeline stages."""

    document_id: str
    ocr: OCRResult
    receipt: ReceiptData
    extractor: str
