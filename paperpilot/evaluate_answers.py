"""Quota-conscious, versioned answer evaluation (benchmark labels are provisional).

Run from paperpilot, keeping the same model and index for both prompts:
    python evaluate_answers.py --pilot --prompt legacy_v1 --output baseline_answers.jsonl
    python evaluate_answers.py --pilot --prompt evidence_v2 --output grounded_answers.jsonl
    python evaluate_answers.py --pilot --prompt evidence_v2 --output grounded_answers.jsonl --resume

--pilot selects one positive per paper plus 8 hard, 2 adjacent, and 2 unrelated
negatives: 24 questions for the current corpus, not a held-out final evaluation.
Default without a selection flag: 5 positives + 5 negatives (10 questions).
No existing result file is overwritten. Gemini/provider retries may add API calls.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
import time
from pathlib import Path
import random
import subprocess
from time import perf_counter

import config
from ask import DEFAULT_PROMPT_VERSION, HUMAN_TEMPLATE, SYSTEM_PROMPTS, answer
from evaluation_records import latest_attempts, read_records, successful
from llm import MODEL_NAME
from retrieve import IndexNotFoundError

BASE_DIR = Path(__file__).resolve().parent


def stratified_sample(items, count, group_key, rng):
    """Seeded round-robin coverage, NOT a population-proportional estimate."""
    buckets = defaultdict(list)
    for item in sorted(items, key=lambda q: q["id"]):
        buckets[item.get(group_key) or "unspecified"].append(item)
    groups = sorted(buckets)
    rng.shuffle(groups)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    selected = []
    while len(selected) < count and groups:
        remaining = []
        for group in groups:
            selected.append(buckets[group].pop())
            if buckets[group]:
                remaining.append(group)
            if len(selected) == count:
                return selected
        groups = remaining
    return selected


def select_questions(questions, limit=None, per_scope=None, *, seed=42, pilot=False):
    if sum([limit is not None, per_scope is not None, pilot]) > 1:
        raise ValueError("Choose only one question-selection mode")
    if (limit is not None and limit <= 0) or (per_scope is not None and per_scope <= 0):
        raise ValueError("Question counts must be positive")
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Duplicate benchmark question IDs")
    if any(q["scope"] not in ("in_scope", "out_of_scope") for q in questions):
        raise ValueError("Unknown benchmark scope")
    positive = [q for q in questions if q["scope"] == "in_scope"]
    negative = [q for q in questions if q["scope"] == "out_of_scope"]
    rng = random.Random(seed)
    if pilot:
        paper_count = len({q["paper_id"] for q in positive})
        selected = stratified_sample(positive, paper_count, "paper_id", rng)
        for category, count in (("hard_negative", 8), ("adjacent_topic", 2), ("unrelated", 2)):
            candidates = [q for q in negative if q.get("category") == category]
            if len(candidates) < count:
                raise ValueError(f"Pilot needs at least {count} {category} questions")
            selected.extend(rng.sample(sorted(candidates, key=lambda q: q["id"]), count))
        return selected
    if per_scope is not None:
        if len(positive) < per_scope or len(negative) < per_scope:
            raise ValueError("Requested more questions than available in a scope")
        return (stratified_sample(positive, per_scope, "paper_id", rng)
                + stratified_sample(negative, per_scope, "category", rng))
    if limit is not None:
        return questions[:limit]  # Explicit legacy order; not the recommended pilot.
    return questions


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def build_run_config(questions, dataset_bytes, *, prompt_version, chunk_size, k,
                     seed, selection, neighbour_radius=0):
    return {
        "schema_version": 2,
        "model": MODEL_NAME,
        "temperature": config.DEFAULT_TEMPERATURE,
        "embedding_model_configured": config.EMBED_MODEL,
        "chunk_size": chunk_size,
        "configured_overlap": config.CHUNK_OVERLAP,
        "k": k,
        "neighbour_radius": neighbour_radius,
        "max_distance": config.MAX_DISTANCE,
        "prompt_version": prompt_version,
        "prompt_sha256": digest([SYSTEM_PROMPTS[prompt_version], HUMAN_TEMPLATE]),
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "runtime_source_sha256": digest({
            name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest()
            for name in ("ask.py", "retrieve.py", "llm.py", "config.py", "chunking.py",
                         "evaluate_answers.py", "evaluation_records.py")
        }),
        "seed": seed,
        "selection": selection,
        "selected_question_ids": [q["id"] for q in questions],
        "index_note": "Uses existing local index; model/overlap identity was not stored by old ingestion.",
    }


def code_revision():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=BASE_DIR,
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def validate_resume(records, run_config):
    manifests = [r for r in records if r.get("record_type") == "run"]
    run_id = digest(run_config)
    if (len(manifests) != 1 or manifests[0].get("run_id") != run_id
            or manifests[0].get("run_config") != run_config):
        raise ValueError(
            "Cannot resume: run settings/selection differ or the file is unversioned. "
            "Choose a new --output; old results will not be mixed with this run."
        )
    allowed_ids = set(run_config["selected_question_ids"])
    for record in records:
        if record.get("run_id") != run_id:
            raise ValueError("Mixed run IDs in output; choose a new --output")
        if record.get("record_type") != "run" and record.get("id") not in allowed_ids:
            raise ValueError("Unexpected question ID in output")
    return {key for key, row in latest_attempts(records).items() if successful(row)}


def is_rate_limit_error(error):
    text = f"{type(error).__name__}: {error}".lower()
    return "429" in text or "resource_exhausted" in text


def is_fatal_error(error):
    text = str(error).lower()
    return (isinstance(error, IndexNotFoundError) or is_rate_limit_error(error)
            or "gemini_api_key is missing" in text
            or any(term in text for term in (
                "401", "403", "404", "unauthenticated", "permission_denied",
                "api_key_invalid", "api key not valid", "invalid_argument",
            )))


def run_evaluation(questions, output_path, run_config, *, resume=False, pause=0.0):
    """Append attempts for exactly one run; fail closed on mismatched resume."""
    output_path = Path(output_path)
    run_id = digest(run_config)
    if output_path.exists():
        if not resume:
            raise ValueError("Output exists. Use --resume with identical settings or a new --output.")
        completed = validate_resume(read_records(output_path), run_config)
    else:
        if resume:
            raise ValueError("Cannot resume a missing output file; run without --resume first.")
        completed = set()
    remaining = [q for q in questions if q["id"] not in completed]
    if not remaining:
        print("Nothing to do; all selected questions have successful attempts.")
        return

    print(f"Prompt: {run_config['prompt_version']} | Model: {run_config['model']}")
    print(f"Selected: {len(questions)} | Already successful: {len(completed)} | Pending: {len(remaining)}")
    print("At most one initial generation per pending question; gate refusals use none.")
    print("Provider retries may add calls. Scores/labels require manual source review.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # A manually reviewed JSONL file may end in a complete record but no newline.
    needs_newline = resume and not output_path.read_bytes().endswith(b"\n")
    with output_path.open("a" if resume else "x", encoding="utf-8") as output:
        if needs_newline:
            output.write("\n")
        if not resume:
            manifest = {
                "record_type": "run", "run_id": run_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "code_revision": code_revision(), "run_config": run_config,
            }
            output.write(json.dumps(manifest, ensure_ascii=False) + "\n")
            output.flush()
        for index, item in enumerate(remaining, 1):
            if pause and (index > 1 or resume):
                # Free-tier quota is per minute; spacing calls avoids 429s,
                # which otherwise surface as recorded error attempts.
                time.sleep(pause)
            print(f"[{index}/{len(remaining)}] {item['id']} ({item['scope']})")
            record = {
                "record_type": "question", "run_id": run_id,
                "attempted_at": datetime.now(timezone.utc).isoformat(),
                "id": item["id"], "scope": item["scope"],
                "paper_id": item.get("paper_id"), "category": item.get("category"),
                "question": item["question"], "expected_answer": item.get("expected_answer"),
                "manual_judgment": None, "notes": None,
            }
            started = perf_counter()
            error = None
            try:
                result = answer(
                    item["question"], chunk_size=run_config["chunk_size"],
                    k=run_config["k"], prompt_version=run_config["prompt_version"],
                    neighbour_radius=run_config.get("neighbour_radius", 0),
                )
                record.update(result)
                record["status"] = "success"
            except Exception as caught:
                error = caught
                # Do not persist an API key even if a provider includes it in an error.
                text = f"{type(caught).__name__}: {caught}"
                if os.getenv("GEMINI_API_KEY"):
                    text = text.replace(os.environ["GEMINI_API_KEY"], "[REDACTED]")
                record.update(status="error", error=text)
            record["elapsed_seconds"] = round(perf_counter() - started, 4)
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            if error is not None:
                if is_fatal_error(error):
                    print(f"Stopped on {type(error).__name__}; inspect the saved error, fix it, then --resume.")
                    break
                print(f"Recorded {type(error).__name__}; continuing.")
    print(f"Saved {output_path}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pilot", action="store_true", help="Coverage-balanced 24-question pilot for this corpus.")
    selection.add_argument("--per-scope", type=int, help="Seeded, stratified N questions from each scope.")
    selection.add_argument("--limit", type=int, help="First N in file order (biased; for debugging only).")
    selection.add_argument("--all", action="store_true", dest="all_questions", help="All questions; may use substantial quota.")
    parser.add_argument("--prompt", choices=SYSTEM_PROMPTS, default=DEFAULT_PROMPT_VERSION)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk", type=int, default=config.DEFAULT_CHUNK_SIZE)
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--neighbour-radius", type=int, default=0, dest="neighbour_radius",
                        help="Widen each hit to N neighbouring chunks on the same page "
                             "(0 = off). Gate still uses the hit's own distance.")
    parser.add_argument("--output", type=Path, help="New JSONL output; default answer_evaluation_<prompt>.jsonl.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print selection/settings; no retrieval, generation, or output write.")
    parser.add_argument("--pause", type=float, default=0.0,
                        help="Seconds to wait between questions (use ~5 on the free tier to avoid 429s).")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.k <= 0 or args.chunk <= config.CHUNK_OVERLAP:
        parser.error("k must be positive and chunk must exceed CHUNK_OVERLAP")
    dataset_bytes = (BASE_DIR / "eval_questions.json").read_bytes()
    data = json.loads(dataset_bytes)
    per_scope = args.per_scope
    if not args.pilot and args.limit is None and per_scope is None and not args.all_questions:
        per_scope = 5
    try:
        questions = select_questions(data["questions"], args.limit, per_scope,
                                     seed=args.seed, pilot=args.pilot)
        selection = "pilot" if args.pilot else "per_scope" if per_scope else "first_n" if args.limit else "all"
        settings = build_run_config(
            questions, dataset_bytes, prompt_version=args.prompt, chunk_size=args.chunk,
            k=args.k, seed=args.seed, selection=selection,
            neighbour_radius=args.neighbour_radius,
        )
        if args.dry_run:
            print(json.dumps(settings, indent=2))
            return
        output = args.output or BASE_DIR / f"answer_evaluation_{args.prompt}.jsonl"
        run_evaluation(questions, output, settings, resume=args.resume, pause=args.pause)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
