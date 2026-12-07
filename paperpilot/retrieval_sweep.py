"""Retrieval measurements for the WHOLE benchmark, with no model calls.

`evaluate_answers.py` runs retrieval and generation together, so a full
120-question sweep costs Gemini quota and is rate-limited. Generation is only
needed to score answers. Retrieval alone needs the local index, so this script
sweeps every question and records the hits - which is what every retrieval
metric in this project is computed from.

Output has the same record shape as an `evaluate_answers.py` run file, so
`final_report.py` reads it unchanged. `hits` is populated; `answer` is null and
`status` is "retrieval_only".

Usage
    python retrieval_sweep.py --all --k 8 --neighbour-radius 1 --output retrieval_all.jsonl
    python retrieval_sweep.py --limit 12 --output retrieval_12.jsonl     # smoke test
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import config
from retrieve import retrieve

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def code_revision():
    """Best-effort git revision; absence is not an error."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=BASE_DIR, capture_output=True,
            text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def select(questions, args):
    ins = [q for q in questions if q["scope"] == "in_scope"]
    oos = [q for q in questions if q["scope"] == "out_of_scope"]
    if args.all:
        return questions
    if args.limit:
        return questions[: args.limit]
    if args.in_scope_only:
        return ins
    if args.per_scope:
        return ins[: args.per_scope] + oos[: args.per_scope]
    return ins[:12] + oos[:12]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--all", action="store_true", help="every question in the file")
    g.add_argument("--limit", type=int)
    g.add_argument("--per-scope", type=int)
    g.add_argument("--in-scope-only", action="store_true")
    ap.add_argument("--questions", default="eval_questions.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--chunk", type=int, default=config.DEFAULT_CHUNK_SIZE)
    ap.add_argument("--neighbour-radius", type=int, default=0)
    args = ap.parse_args()

    data = json.load(open(args.questions, encoding="utf-8"))
    chosen = select(data["questions"], args)

    # Same identity fields an evaluate_answers.py run carries, minus the ones
    # that only make sense when a prompt is sent to a model.
    with open(args.questions, "rb") as fh:
        dataset_bytes = fh.read()
    run_config = {
        "schema_version": 2,
        "mode": "retrieval_only",
        "embedding_model_configured": config.EMBED_MODEL,
        "chunk_size": args.chunk,
        "configured_overlap": config.CHUNK_OVERLAP,
        "k": args.k,
        "neighbour_radius": args.neighbour_radius,
        "max_distance": config.MAX_DISTANCE,
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "runtime_source_sha256": digest({
            name: hashlib.sha256(
                open(os.path.join(BASE_DIR, name), "rb").read()).hexdigest()
            for name in ("retrieve.py", "config.py", "chunking.py",
                         "retrieval_sweep.py")
        }),
        "selection": "all" if args.all else ("limit" if args.limit else "subset"),
        "question_count": len(chosen),
        "selected_question_ids": [q["id"] for q in chosen],
        "prompt_version": None,
        "prompt_sha256": None,
        "index_note": "Uses existing local index; model/overlap identity was "
                      "not stored by old ingestion.",
    }

    print(f"retrieval sweep: {len(chosen)} questions, k={args.k}, "
          f"radius={args.neighbour_radius}, chunk={args.chunk}")

    with open(args.output, "w", encoding="utf-8") as out:
        out.write(json.dumps({
            "record_type": "run",
            "run_id": digest(run_config),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "code_revision": code_revision(),
            "run_config": run_config,
        }) + "\n")

        for i, item in enumerate(chosen, 1):
            record = {
                "record_type": "question",
                "id": item["id"],
                "scope": item["scope"],
                "paper_id": item.get("paper_id"),
                "category": item.get("category"),
                "question": item["question"],
                "expected_answer": item.get("expected_answer"),
            }
            try:
                hits = retrieve(item["question"], chunk_size=args.chunk,
                                k=args.k,
                                neighbour_radius=args.neighbour_radius)
                record["hits"] = hits
                record["status"] = "retrieval_only"
            except Exception as exc:  # keep going; one bad query must not stop a sweep
                record["hits"] = []
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
                print(f"  [{i}/{len(chosen)}] {item['id']} ERROR {exc}")
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            if i % 20 == 0 or i == len(chosen):
                print(f"  [{i}/{len(chosen)}] done")

    print(f"saved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
