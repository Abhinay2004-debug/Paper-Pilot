"""Save PaperPilot answers for manual evaluation without wasting API quota.

Usage:
    python evaluate_answers.py --per-scope 5      # 5 in-scope + 5 OOS = 10 calls
    python evaluate_answers.py --limit 20         # first 20 questions
    python evaluate_answers.py --resume           # skip already-successful IDs
    python evaluate_answers.py                    # all questions (uses quota!)

Safety behaviour:
- Defaults to a tiny balanced sample so a free-tier key is enough.
- Appends to answer_evaluation.jsonl instead of overwriting it.
- --resume skips question IDs that already have a successful answer.
- Stops immediately on HTTP 429 / RESOURCE_EXHAUSTED instead of recording
  the remaining questions as guaranteed failures.
"""

import argparse
import json
from pathlib import Path

import config
from ask import NOT_FOUND, answer
from llm import MODEL_NAME


def load_existing(path: Path) -> tuple[set[str], list[dict]]:
    """Load previous records, returning successful IDs and all records."""
    if not path.exists():
        return set(), []

    records = []
    successful_ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        records.append(record)
        if "answer" in record and "error" not in record:
            successful_ids.add(record.get("id"))
    return successful_ids, records


def select_questions(questions: list[dict], limit: int | None,
                     per_scope: int | None) -> list[dict]:
    """Select a small, scope-balanced sample or the first N questions."""
    if per_scope is not None:
        selected = []
        for scope in ("in_scope", "out_of_scope"):
            matching = [q for q in questions if q["scope"] == scope]
            selected.extend(matching[:per_scope])
        return selected

    if limit is not None:
        return questions[:limit]
    return questions


def is_rate_limit_error(error: Exception) -> bool:
    text = f"{type(error).__name__}: {error}".lower()
    return "429" in text or "resource_exhausted" in text


def main(limit: int | None, per_scope: int | None, resume: bool):
    base_dir = Path(__file__).parent
    data = json.loads(
        (base_dir / "eval_questions.json").read_text(encoding="utf-8")
    )
    questions = select_questions(data["questions"], limit, per_scope)

    output_path = base_dir / "answer_evaluation.jsonl"
    successful_ids, existing = load_existing(output_path)

    if resume:
        before = len(questions)
        questions = [q for q in questions if q.get("id") not in successful_ids]
        print(f"Resume: skipping {before - len(questions)} already-successful questions")

    if not questions:
        print("Nothing to do. All selected questions already have answers.")
        return

    print(f"Model: {MODEL_NAME} (override with PAPERPILOT_MODEL)")
    print(f"Will send at most {len(questions)} generation requests.")

    # Append new attempts; keep the history of earlier failures/successes.
    with output_path.open("a", encoding="utf-8") as output_file:
        for index, item in enumerate(questions, start=1):
            question = item["question"]
            print(f"[{index}/{len(questions)}] {item.get('id', '')} "
                  f"({item.get('scope', '')})")

            try:
                result = answer(
                    question,
                    chunk_size=config.DEFAULT_CHUNK_SIZE,
                    k=config.TOP_K,
                )
                hits = result["hits"]
                gate_refused = (
                    not hits
                    or hits[0]["distance"] > config.MAX_DISTANCE
                )
                record = {
                    "id": item.get("id"),
                    "scope": item.get("scope"),
                    "category": item.get("category"),
                    "question": question,
                    "expected_answer": item.get("expected_answer"),
                    "model": MODEL_NAME,
                    "gate_refused": gate_refused,
                    "exact_refusal": result["answer"].strip() == NOT_FOUND,
                    "answer": result["answer"],
                    "hits": hits,
                    "manual_judgment": None,
                    "notes": None,
                }

            except Exception as error:
                record = {
                    "id": item.get("id"),
                    "scope": item.get("scope"),
                    "category": item.get("category"),
                    "question": question,
                    "error": f"{type(error).__name__}: {error}",
                }
                output_file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                output_file.flush()

                if is_rate_limit_error(error):
                    print("\nRate limit reached. Stopping now so the remaining "
                          "questions are not wasted. Re-run later with --resume.")
                    break
                if "GEMINI_API_KEY is missing" in str(error):
                    print("\nNo API key configured. Add GEMINI_API_KEY to "
                          "paperpilot/.env and re-run with --resume.")
                    break
                print(f"Error (continuing): {type(error).__name__}: {error}")
                continue

            output_file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
            output_file.flush()

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Evaluate only the first N questions.",
    )
    parser.add_argument(
        "--per-scope", type=int, default=None,
        help="Evaluate N in-scope + N OOS questions. Default when neither "
             "option is given: 5 each (10 calls).",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip question IDs that already have successful answers.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.per_scope is not None and args.per_scope <= 0:
        parser.error("--per-scope must be positive")
    if args.limit is not None and args.per_scope is not None:
        parser.error("use either --limit or --per-scope, not both")
    if args.limit is None and args.per_scope is None:
        args.per_scope = 5  # safe default: 5 in-scope + 5 OOS = 10 calls

    main(args.limit, args.per_scope, args.resume)
