import pytest

from receipt_extractor.llm import HeuristicReceiptExtractor


def test_heuristic_extractor_supports_offline_smoke_tests() -> None:
    receipt = HeuristicReceiptExtractor().extract(
        "ACME MARKET\nDATE 12/01/2025\nSUBTOTAL RM 10.00\nTOTAL RM 10.60"
    )

    assert receipt.vendor == "ACME MARKET"
    assert receipt.date == "12/01/2025"
    assert receipt.total == "10.60"
    assert receipt.currency == "MYR"


def test_heuristic_does_not_treat_subtotal_as_total() -> None:
    receipt = HeuristicReceiptExtractor().extract("SHOP\nSUBTOTAL 8.00")
    assert receipt.total is None


def test_heuristic_reads_split_line_total_before_cash() -> None:
    receipt = HeuristicReceiptExtractor().extract(
        "TAN WOON YANN\nACME TRADING\nTOTAL ROUNDED\nRM 30, 90\nCASH\nRM 50.00"
    )
    assert receipt.vendor == "ACME TRADING"
    assert receipt.total == "30.90"


def test_openai_extractor_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from receipt_extractor.llm import OpenAIReceiptExtractor

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIReceiptExtractor()
