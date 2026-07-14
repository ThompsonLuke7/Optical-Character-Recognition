#!/usr/bin/env python3
"""Download the fixed ten-receipt SROIE evaluation subset and its annotations."""

from __future__ import annotations

import csv
import json
import urllib.request
from pathlib import Path

SAMPLE_IDS = (
    "X00016469612",
    "X00016469619",
    "X00016469620",
    "X00016469622",
    "X00016469623",
    "X00016469669",
    "X00016469672",
    "X00016469676",
    "X51005200938",
    "X51005230617",
)
CURATED_ITEMS = {
    "X00016469612": [
        {
            "name": "KF MODELLING CLAY KIDDY FISH",
            "quantity": 1,
            "unit_price": "9.00",
            "amount": "9.00",
        }
    ],
    "X00016469619": [
        {
            "name": "ST-PRIVILEGE CARD/GD INDAH",
            "quantity": 1,
            "unit_price": "10.00",
            "amount": "10.00",
        },
        {"name": "GF-TABLE LAMP/STITCH", "quantity": 1, "unit_price": "55.90", "amount": "55.90"},
    ],
    "X00016469620": [
        {
            "name": "CHOPPING BOARD 35.5X25.5CM",
            "quantity": 1,
            "unit_price": "19.00",
            "amount": "19.00",
        },
        {
            "name": "AIR PRESSURE SPRAYER SX-575-1 1.5L",
            "quantity": 1,
            "unit_price": "8.02",
            "amount": "8.02",
        },
        {
            "name": "WAXCO WINDSHILED CLEANER 120ML",
            "quantity": 1,
            "unit_price": "3.02",
            "amount": "3.02",
        },
        {
            "name": "BOPP TAPE 48MM*100M CLEAR",
            "quantity": 1,
            "unit_price": "3.88",
            "amount": "3.88",
        },
    ],
    "X00016469622": [
        {"name": "ELEGANT SCHTR BAG 15", "quantity": 1, "unit_price": "80.91", "amount": "80.91"}
    ],
    "X00016469623": [
        {
            "name": "KILAT AUTO ECO WASH & SHINE ES1000 1L",
            "quantity": 1,
            "unit_price": "3.11",
            "amount": "3.11",
        },
        {
            "name": "KILAT ECO AUTO WASH & WAX EW-1000-1L",
            "quantity": 1,
            "unit_price": "4.62",
            "amount": "4.62",
        },
        {"name": "WD40 27ML MOO 2572", "quantity": 1, "unit_price": "11.23", "amount": "11.23"},
        {
            "name": "KLEENSO AJAIB 99 SERAI WANYI 900G",
            "quantity": 1,
            "unit_price": "7.45",
            "amount": "7.45",
        },
        {"name": "HANDKERCHIEF 71386#2PCS", "quantity": 1, "unit_price": "4.50", "amount": "4.50"},
    ],
    "X00016469669": [{"name": "PLASTIC", "quantity": 2, "unit_price": "15.50", "amount": "31.00"}],
    "X00016469672": [
        {
            "name": "REPAIR ENGINE POWER SPRAYER (1UNIT) WORKMANSHIP & SERVICE",
            "quantity": 1,
            "unit_price": "80.00",
            "amount": "80.00",
        },
        {
            "name": "GIANT 606 OVERFLOW ASSY",
            "quantity": 1,
            "unit_price": "160.00",
            "amount": "160.00",
        },
        {"name": "ENGINE OIL", "quantity": 1, "unit_price": "17.00", "amount": "17.00"},
        {
            "name": "GREASE FOR TOOLS 40ML (AKODA)",
            "quantity": 1,
            "unit_price": "10.00",
            "amount": "10.00",
        },
        {"name": "EY20 PLUG CHAMPION", "quantity": 1, "unit_price": "6.00", "amount": "6.00"},
        {"name": "STARTER TALI", "quantity": 1, "unit_price": "8.00", "amount": "8.00"},
        {"name": "EY20 STARTER HANDLE", "quantity": 1, "unit_price": "10.00", "amount": "10.00"},
        {"name": "HD40 1L COTIN", "quantity": 2, "unit_price": "18.00", "amount": "36.00"},
    ],
    "X00016469676": [
        {"name": "CROCS 300X17 TUBES", "quantity": 1, "unit_price": "20.00", "amount": "20.00"}
    ],
    "X51005200938": [
        {
            "name": "11 PROWESS H/DUTY SILICONE GUN G-D2",
            "quantity": 1,
            "unit_price": "15.00",
            "amount": "15.00",
        },
        {
            "name": "XTRASEAL RTV ACETIC SILICONE SA-107",
            "quantity": 3,
            "unit_price": "7.00",
            "amount": "21.00",
        },
        {"name": "CENTRAL PUNCH SET 3PCS", "quantity": 1, "unit_price": "18.00", "amount": "18.00"},
        {
            "name": "24 MARKSMAN PIPE WRENCH",
            "quantity": 1,
            "unit_price": "50.00",
            "amount": "50.00",
        },
        {"name": "PVC WIRE TAPE 1PC X 7YD", "quantity": 3, "unit_price": "0.70", "amount": "2.10"},
    ],
    "X51005230617": [
        {"name": "CHICMCMUFFIN", "quantity": 2, "unit_price": "5.50", "amount": "11.00"},
        {"name": "M PORRIDGE", "quantity": 1, "unit_price": "5.60", "amount": "5.60"},
        {"name": "BM 2HOTCAKES", "quantity": 1, "unit_price": "10.00", "amount": "10.00"},
        {"name": "L COKE", "quantity": 1, "unit_price": None, "amount": None},
    ],
}
BASE_URL = "https://raw.githubusercontent.com/Losyash/SROIE-datasetv2/main/train"
ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "samples" / "images"
SOURCE = ROOT / "data" / "samples" / "source"


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    request = urllib.request.Request(url, headers={"User-Agent": "receipt-extractor/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        destination.write_bytes(response.read())


def read_transcript(path: Path) -> str:
    lines: list[str] = []
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) >= 9:
                lines.append(",".join(row[8:]).strip())
    return "\n".join(line for line in lines if line)


def main() -> None:
    records = []
    for document_id in SAMPLE_IDS:
        image = IMAGES / f"{document_id}.jpg"
        boxes = SOURCE / f"{document_id}.boxes.txt"
        entities = SOURCE / f"{document_id}.entities.txt"
        download(f"{BASE_URL}/img/{document_id}.jpg", image)
        download(f"{BASE_URL}/box/{document_id}.txt", boxes)
        download(f"{BASE_URL}/entities/{document_id}.txt", entities)
        source_entities = json.loads(entities.read_text(encoding="utf-8-sig"))
        records.append(
            {
                "document_id": document_id,
                "image": str(image.relative_to(ROOT)),
                "raw_text": read_transcript(boxes),
                "receipt": {
                    "vendor": source_entities.get("company"),
                    "date": source_entities.get("date"),
                    "items": CURATED_ITEMS[document_id],
                    "total": source_entities.get("total"),
                    "currency": "MYR",
                },
            }
        )
    ground_truth = ROOT / "data" / "samples" / "ground_truth.jsonl"
    ground_truth.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    print(f"Downloaded {len(records)} receipts and wrote {ground_truth.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
