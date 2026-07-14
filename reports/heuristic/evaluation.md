# Receipt Extraction Evaluation

Scored 10 of 10 expected receipts.
Structured extractors: heuristic (10).

## Aggregate metrics

| Metric | Score |
| --- | ---: |
| OCR word precision | 0.732 |
| OCR word recall | 0.704 |
| OCR word F1 | 0.717 |
| OCR character error rate (lower is better) | 0.291 |
| Vendor exact-match accuracy | 0.400 |
| Date exact-match accuracy | 0.700 |
| Total exact-match accuracy | 0.600 |
| Item precision | 0.000 |
| Item recall | 0.000 |

## Common failure signals

| Signal | Receipts |
| --- | ---: |
| high_character_error_rate | 6 |
| incorrect_date | 3 |
| incorrect_total | 4 |
| incorrect_vendor | 6 |
| low_ocr_confidence | 3 |
| missed_line_items | 10 |
