# Repository Guidelines

## Project Structure & Module Organization

Production code lives in `src/receipt_extractor/`. Keep OCR-provider details in `ocr.py`, structured extractors in `llm.py`, orchestration in `pipeline.py`, and metrics in `evaluate.py`. Tests mirror those modules under `tests/`. The fixed SROIE evaluation set is under `data/samples/`: `images/` contains ten receipts, `source/` preserves upstream annotations, and `ground_truth.jsonl` is the reviewed evaluation contract. `scripts/download_samples.py` restores that subset. Generated run output belongs in ignored `outputs/`; reports belong in `reports/`.

## Build, Test, and Development Commands

Create an isolated Python 3.10+ environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[ocr,dev]'
```

- `python scripts/download_samples.py` — idempotently download the ten CC BY 4.0 samples.
- `receipt-extractor extract data/samples/images --output-dir outputs/openai` — run EasyOCR and the OpenAI extractor. Requires `OPENAI_API_KEY`.
- `receipt-extractor evaluate outputs/openai --report-dir reports/openai` — calculate OCR and field metrics.
- `pytest` — run the unit suite without network access or model downloads.
- `ruff check .` and `ruff format --check .` — enforce linting and formatting.

## Coding Style & Naming Conventions

Use four-space indentation, UTF-8, type hints, and a 100-character line limit. Ruff configuration is in `pyproject.toml`. Name modules and functions `snake_case`, classes `PascalCase`, and tests `test_<observable_behavior>`. Keep external services behind small interfaces so tests can use fakes. Preserve printed monetary values as strings to avoid float rounding.

## Testing Guidelines

Add tests for normal, empty, and malformed inputs. Unit tests must not call EasyOCR downloads or the OpenAI API. Use injected fakes for pipeline tests and the heuristic extractor only for offline smoke tests. For extraction changes, run the ten-image evaluation and compare both OCR word F1/CER and structured-field accuracy; do not report one stage as end-to-end accuracy.

## Commit & Pull Request Guidelines

History has no established convention beyond `Initial commit`; use concise imperative subjects such as `Add receipt evaluation metrics`. Keep commits focused. Pull requests should explain behavior changes, list validation commands, link issues, and include before/after metrics when extraction changes. Document new datasets and licenses. Never commit API keys, `.env`, unlicensed receipts, model weights, or generated `outputs/`.
