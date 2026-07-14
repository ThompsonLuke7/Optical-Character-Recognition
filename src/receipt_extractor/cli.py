"""Command-line interface for extraction and evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from receipt_extractor.evaluate import evaluate_directory, report_markdown
from receipt_extractor.llm import HeuristicReceiptExtractor, OpenAIReceiptExtractor
from receipt_extractor.ocr import EasyOCREngine
from receipt_extractor.pipeline import discover_images, restructure_results, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="receipt-extractor")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="Run OCR and structured extraction")
    extract.add_argument("input", type=Path, help="A receipt image or a directory of images")
    extract.add_argument("--output-dir", type=Path, default=Path("outputs"))
    extract.add_argument("--extractor", choices=("openai", "heuristic"), default="openai")
    extract.add_argument("--model", help="OpenAI model override")
    extract.add_argument("--gpu", action="store_true", help="Use CUDA for EasyOCR")
    extract.add_argument("--limit", type=int, help="Process only the first N images")

    structure = subparsers.add_parser(
        "structure", help="Re-run JSON extraction from cached pipeline output"
    )
    structure.add_argument("input_dir", type=Path)
    structure.add_argument("--output-dir", type=Path, required=True)
    structure.add_argument("--extractor", choices=("openai", "heuristic"), default="openai")
    structure.add_argument("--model", help="OpenAI model override")

    evaluate = subparsers.add_parser("evaluate", help="Score a directory of pipeline JSON")
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument(
        "--ground-truth", type=Path, default=Path("data/samples/ground_truth.jsonl")
    )
    evaluate.add_argument("--report-dir", type=Path, default=Path("reports"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "extract":
        images = discover_images(args.input)
        if args.limit is not None:
            if args.limit < 1:
                raise SystemExit("--limit must be at least 1")
            images = images[: args.limit]
        if not images:
            raise SystemExit(f"No supported receipt images found in {args.input}")
        extractor = _extractor(args.extractor, args.model)
        results = run_pipeline(images, args.output_dir, EasyOCREngine(gpu=args.gpu), extractor)
        print(f"Extracted {len(results)} receipt(s) into {args.output_dir}")
        return 0

    if args.command == "structure":
        results = restructure_results(
            args.input_dir, args.output_dir, _extractor(args.extractor, args.model)
        )
        print(f"Structured {len(results)} cached receipt(s) into {args.output_dir}")
        return 0

    report = evaluate_directory(args.predictions, args.ground_truth)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.report_dir / "evaluation.json"
    markdown_path = args.report_dir / "evaluation.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(report_markdown(report), encoding="utf-8")
    print(f"Wrote {json_path} and {markdown_path}")
    return 0


def _extractor(name: str, model: str | None):
    return OpenAIReceiptExtractor(model) if name == "openai" else HeuristicReceiptExtractor()


if __name__ == "__main__":
    raise SystemExit(main())
