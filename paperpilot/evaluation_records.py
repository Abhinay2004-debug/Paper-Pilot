"""Standard-library helpers shared by answer evaluation and reporting.

Automatic refusal flags are behaviour observations, never correctness labels.
"""
import json
from pathlib import Path

MANUAL_JUDGMENTS = (
    "correct", "partial", "unsupported", "appropriate_refusal",
    "appropriate_correction", "false_refusal", "uncertain",
)


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON at {path}:{line_number}. Preserve the file and "
                "inspect/repair the incomplete line before resuming."
            ) from error
        if not isinstance(record, dict):
            raise ValueError(f"Expected an object at {path}:{line_number}")
        records.append(record)
    return records


def latest_attempts(records: list[dict]) -> dict[str, dict]:
    """Latest attempt wins, including errors; do not silently hide failures."""
    latest = {}
    for record in records:
        if record.get("record_type") == "run":
            continue
        if not record.get("id"):
            raise ValueError("Question record is missing its ID")
        latest[record["id"]] = record
    return latest


def successful(record: dict) -> bool:
    return (record.get("status", "success") == "success"
            and isinstance(record.get("answer"), str) and not record.get("error"))
