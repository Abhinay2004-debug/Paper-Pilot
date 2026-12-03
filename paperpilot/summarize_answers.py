import json
from pathlib import Path

path = Path(__file__).parent / "answer_evaluation.jsonl"
rows = [
    json.loads(line)
    for line in path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

# Keep only the latest attempt for each question.
latest = {}
for row in rows:
    latest[row["id"]] = row
rows = list(latest.values())

in_scope = [
    r for r in rows
    if r.get("scope") == "in_scope" and "answer" in r
]
oos = [
    r for r in rows
    if r.get("scope") == "out_of_scope" and "answer" in r
]

answered = sum(not r["exact_refusal"] for r in in_scope)
oos_end_to_end = sum(
    r["gate_refused"] or r["exact_refusal"] for r in oos
)
oos_gate_only = sum(r["gate_refused"] for r in oos)

print(f"In-scope answered: {answered}/{len(in_scope)}")
print(f"OOS gate refused: {oos_gate_only}/{len(oos)}")
print(f"OOS end-to-end refused: {oos_end_to_end}/{len(oos)}")