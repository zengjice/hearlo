#!/usr/bin/env python3
"""Validate manual review without changing the review sheet or inventing missing labels."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

from review_schema import IMMUTABLE_FIELDS, REVIEW_FIELDS, immutable_digest, validate_reviews


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, default=Path("build/review/mandarin-pilot"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/baseline/alimeeting"))
    parser.add_argument("--output", type=Path, default=Path("build/reports/mandarin-reviewed.json"))
    args = parser.parse_args()
    source_path = args.review / "source.json"
    sheet = args.review / "review.csv"
    source = json.loads(source_path.read_text())
    with sheet.open(encoding="utf-8-sig", newline="") as data:
        reader = csv.DictReader(data)
        if reader.fieldnames != list(IMMUTABLE_FIELDS + REVIEW_FIELDS):
            raise ValueError("Unexpected review columns")
        rows = list(reader)
    if len(rows) != source["review_rows"] or immutable_digest(rows) != source["immutable_rows_sha256"]:
        raise ValueError("Source columns or candidate rows changed; edit only review fields")
    checked = {}
    for clip in source["clips"]:
        path = args.review / clip["file"]
        if digest(path) != clip["sha256"]:
            raise ValueError(f"Review audio changed: {clip['file']}")
        recording = clip["recording"]
        if recording not in checked:
            checked[recording] = digest(args.cache / (recording + ".wav"))
        if checked[recording] != clip["source_sha256"]:
            raise ValueError(f"Original audio changed: {recording}")
    reviewed, pending = validate_reviews(rows)
    result = {"schema_version": 1, "time": datetime.now().astimezone().isoformat(),
              "review_sheet_sha256": digest(sheet), "provenance_sha256": digest(source_path),
              "validator_sha256": digest(Path(__file__).with_name("review_schema.py")),
              "license": source["license"], "license_source": source["license_source"], "attribution": source["attribution"],
              "reviewed_count": len(reviewed), "pending_count": len(pending),
              "reviewed": reviewed, "pending": pending,
              "all_rows_reviewed": not pending, "blind_evaluation_verified": False,
              "notes": "Single review import for annotation work; not a complete training set or acceptance benchmark"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    partial.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    partial.replace(args.output)
    print(json.dumps({"output": str(args.output), "reviewed": len(reviewed), "pending": len(pending),
                      "all_rows_reviewed": not pending}))


if __name__ == "__main__":
    main()
