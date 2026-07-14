# Receipt OCR and Document Extraction

A small, auditable pipeline that reads receipt images with EasyOCR, preserves the raw OCR
text, and converts it to typed JSON with an LLM. It includes ten attributed SROIE receipts,
ground truth, automated metrics, and failure-case reporting.

## Pipeline

```text
receipt image -> EasyOCR -> raw text + confidence -> OpenAI Structured Outputs -> receipt JSON
                                                        |
ground truth ---------------------------------------> evaluation report
```

The JSON schema contains `vendor`, `date`, `items`, `total`, and `currency`. OCR and semantic
extraction are evaluated separately: word precision/recall/F1 and character error rate (CER)
for OCR; normalized exact match and item precision/recall for structured fields.

## Setup

Python 3.10+ is required. EasyOCR downloads its English model weights into
`.models/easyocr/` on first use.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
# Linux CPU environments: avoid downloading an unused CUDA runtime
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[ocr,dev]'
python scripts/download_samples.py # idempotently restores the fixed 10-image subset
```

The OpenAI extractor uses the Responses API with a Pydantic Structured Outputs schema. Set
your key locally; `.env` files are ignored but are not loaded automatically.

```bash
export OPENAI_API_KEY='...'
export RECEIPT_LLM_MODEL='gpt-5.6-luna' # optional override
```

## Run

```bash
# Primary LLM pipeline (CPU OCR)
receipt-extractor extract data/samples/images --output-dir outputs/openai

# No-key smoke-test baseline; intentionally does not recover items
receipt-extractor extract data/samples/images --output-dir outputs/heuristic \
  --extractor heuristic

# Reuse cached OCR when changing the model or prompt
receipt-extractor structure outputs/heuristic --output-dir outputs/openai

receipt-extractor evaluate outputs/openai --report-dir reports/openai
pytest
ruff check .
```

Each run writes one `.txt` raw transcript and one `.json` document per image. Evaluation
writes machine-readable `evaluation.json` and a concise `evaluation.md` summary.

## Measured baseline

The checked-in [`reports/heuristic/evaluation.md`](reports/heuristic/evaluation.md) records a
CPU run over all ten samples. EasyOCR achieved **0.717 word F1** and **0.291 CER**. The
no-key heuristic recovered vendor/date/total at **40% / 70% / 60%** exact-match accuracy and
does not extract items. This deliberately modest baseline confirms the evaluator and exposes
why the LLM stage is useful; it is not presented as LLM accuracy. Run `structure` with an
API key, then evaluate `outputs/openai`, to create a directly comparable LLM report without
repeating OCR.

## Data and limitations

The ten samples come from the English-language ICDAR 2019 SROIE training split and are
redistributed under CC BY 4.0; full provenance is in [`data/samples/README.md`](data/samples/README.md).
They are Malaysian receipts, so this is a useful regression set, not evidence of broad
production readiness. Typical errors include faint or small print, incorrect reading order,
ambiguous totals after discounts/rounding, product descriptions split across lines, and
confusion between `0/O`, `1/I`, or punctuation. Never send sensitive receipts to an external
LLM without an appropriate privacy and retention review.

EasyOCR usage follows its [official documentation](https://github.com/JaidedAI/EasyOCR).
The LLM adapter follows OpenAI's [Structured Outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs).
