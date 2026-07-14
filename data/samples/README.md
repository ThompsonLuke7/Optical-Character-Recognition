# SROIE Evaluation Subset

This directory contains ten English-language Malaysian receipt images selected from the
ICDAR 2019 SROIE training split. The extended dataset is distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by the
[`jsdnrs/ICDAR2019-SROIE`](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE)
project. SROIE was introduced by Huang et al., “ICDAR2019 Competition on Scanned Receipt
OCR and Information Extraction.”

Run `python scripts/download_samples.py` to reproduce the fixed subset. `source/` contains
the original OCR-region transcripts and entity annotations. `ground_truth.jsonl` adapts
`company` to `vendor`. Because SROIE does not label line items, this ten-image subset adds
manually reviewed item names, quantities, unit prices, and amounts from the transcripts.
