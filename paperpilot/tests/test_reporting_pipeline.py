"""The reporting path had a KeyError in production: retrieval_sweep.py wrote a
run manifest without `prompt_version` and final_report.py required it. Neither
file was ever exercised together. This test builds a synthetic sweep file in the
shape retrieval_sweep.py produces and asserts the report reads it.
"""
import json
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVIDENCE = {
    "Q1": {"id": "Q1", "paper_id": "1706.03762",
           "expected_answer": "attention is all you need",
           "evidence": {"page": 2, "quote": "attention"}},
}


def write_sweep(path, *, with_prompt):
    cfg = {"schema_version": 2, "mode": "retrieval_only", "k": 8,
           "chunk_size": 1200, "neighbour_radius": 1, "max_distance": 0.62,
           "dataset_sha256": "abc123", "runtime_source_sha256": "def456"}
    if with_prompt:
        cfg["prompt_version"] = "evidence_v2"
    rows = [
        {"record_type": "run", "run_id": "x" * 16, "created_at": "2026-01-01T00:00:00",
         "run_config": cfg},
        {"record_type": "question", "id": "Q1", "scope": "in_scope",
         "paper_id": "1706.03762", "question": "q",
         "expected_answer": "attention is all you need",
         "hits": [{"paper_id": "1706.03762", "page": 2, "distance": 0.4,
                   "text": "attention"}],
         "status": "retrieval_only"},
        {"record_type": "question", "id": "oos_001", "scope": "out_of_scope",
         "paper_id": None, "question": "q",
         "hits": [{"paper_id": "1706.03762", "page": 9, "distance": 0.5,
                   "text": "x"}],
         "status": "retrieval_only"},
    ]
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def run_report(sweep_path, evidence_path):
    return subprocess.run(
        [sys.executable, "final_report.py", "--runs", sweep_path,
         "--evidence", evidence_path],
        cwd=BASE, capture_output=True, text=True, timeout=120)


def test_report_reads_retrieval_sweep_without_prompt_fields(tmp_path):
    sweep = tmp_path / "sweep.jsonl"
    ev = tmp_path / "ev.json"
    write_sweep(sweep, with_prompt=False)
    ev.write_text(json.dumps({"questions": list(EVIDENCE.values())}), encoding="utf-8")

    proc = run_report(str(sweep), str(ev))
    assert proc.returncode == 0, proc.stderr
    assert "retrieval_only" in proc.stdout
    assert "PAGE-LEVEL RETRIEVAL" in proc.stdout
    assert "DISTANCE GATE" in proc.stdout


def test_report_still_reads_a_generation_run(tmp_path):
    sweep = tmp_path / "run.jsonl"
    ev = tmp_path / "ev.json"
    write_sweep(sweep, with_prompt=True)
    ev.write_text(json.dumps({"questions": list(EVIDENCE.values())}), encoding="utf-8")

    # add generation fields the way evaluate_answers.py does
    path = tmp_path / "gen.jsonl"
    rows = [json.loads(line) for line in sweep.read_text().splitlines()]
    for row in rows:
        if row.get("record_type") == "question":
            row["exact_refusal"] = False
            row["answer"] = "attention"
            row["gate_refused"] = False
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    proc = run_report(str(path), str(ev))
    assert proc.returncode == 0, proc.stderr
    assert "IN-SCOPE  answered" in proc.stdout
    assert "OOS       gate" in proc.stdout


def test_missing_run_manifest_is_not_fatal(tmp_path):
    sweep = tmp_path / "nomanifest.jsonl"
    ev = tmp_path / "ev.json"
    row = {"record_type": "question", "id": "Q1", "scope": "in_scope",
           "paper_id": "1706.03762", "question": "q",
           "expected_answer": "attention is all you need",
           "hits": [{"paper_id": "1706.03762", "page": 2, "distance": 0.4,
                     "text": "attention"}],
           "status": "retrieval_only"}
    sweep.write_text(json.dumps(row) + "\n", encoding="utf-8")
    ev.write_text(json.dumps({"questions": list(EVIDENCE.values())}), encoding="utf-8")

    proc = run_report(str(sweep), str(ev))
    assert proc.returncode == 0, proc.stderr
