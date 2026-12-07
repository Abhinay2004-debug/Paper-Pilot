"""The page row divided by 120 instead of 12.

Unlabelled questions score 0 under the page rule, so averaging across all
in-scope records reported 7/120 = 0.058 while the honest figure is 7/12 = 0.583.
This pins the denominator.
"""
import json
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build(tmp, n_labelled=2, n_total=6):
    rows = [{"record_type": "run", "run_id": "s", "created_at": "2026-01-01T00:00:00",
             "run_config": {"k": 4, "chunk_size": 1200, "neighbour_radius": 0,
                            "max_distance": 0.62, "mode": "retrieval_only"}}]
    evidence = []
    for i in range(1, n_total + 1):
        qid = f"Q{i}"
        hits = [{"paper_id": "p1", "page": 1, "distance": 0.4, "text": "shared word"}]
        rows.append({"record_type": "question", "id": qid, "scope": "in_scope",
                     "paper_id": "p1", "question": "q",
                     "expected_answer": "shared word here", "hits": hits,
                     "status": "retrieval_only"})
        if i <= n_labelled:
            evidence.append({"id": qid, "paper_id": "p1",
                             "expected_answer": "shared word here",
                             "evidence": {"page": 1, "quote": "shared word"}})
    sweep = tmp / "sweep.jsonl"
    ev = tmp / "ev.json"
    qs = tmp / "q.json"
    sweep.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ev.write_text(json.dumps({"questions": evidence}), encoding="utf-8")
    qs.write_text(json.dumps({"questions": [
        {"id": r["id"], "scope": "in_scope", "paper_id": "p1",
         "question": "q", "expected_answer": "shared word here"}
        for r in rows if r.get("record_type") == "question"]}), encoding="utf-8")
    return sweep, ev, qs


def test_page_row_uses_only_labelled_questions(tmp_path):
    sweep, ev, qs = build(tmp_path, n_labelled=2, n_total=6)
    proc = subprocess.run(
        [sys.executable, "final_report.py", "--runs", str(sweep),
         "--evidence", str(ev), "--questions", str(qs)],
        cwd=BASE, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    rows = {line.split("0.", 1)[0].strip(): line
            for line in proc.stdout.splitlines() if "0." in line}
    page_row = next(v for k, v in rows.items()
                    if "evidence page" in k)
    # 2/2 labelled questions hit at rank 1 -> R@4 must be 1.000, not 2/6
    assert "1.000" in page_row, page_row
    assert "page labels available: 2/6" in proc.stdout


def test_paper_row_covers_all_questions(tmp_path):
    sweep, ev, qs = build(tmp_path, n_labelled=2, n_total=6)
    proc = subprocess.run(
        [sys.executable, "final_report.py", "--runs", str(sweep),
         "--evidence", str(ev), "--questions", str(qs)],
        cwd=BASE, capture_output=True, text=True, timeout=60)
    paper_row = next(l for l in proc.stdout.splitlines() if "right paper only" in l)
    assert "1.000" in paper_row, paper_row
