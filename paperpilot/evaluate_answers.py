"""Save full PaperPilot answers for manual evaluation.

Usage:
    python evaluate_answers.py --limit 30
    python evaluate_answers.py
"""

import argparse
import json
from pathlib import Path

import config
from ask import NOT_FOUND, answer


def main(limit: int | None):
    base_dir = Path(__file__).parent

    data = json.loads(
        (base_dir / "eval_questions.json").read_text(encoding="utf-8")
    )

    questions = data["questions"]

    if limit is not None:
        questions = questions[:limit]

    output_path = base_dir / "answer_evaluation.jsonl"

    with output_path.open("w", encoding="utf-8") as output_file:
        for index, item in enumerate(questions, start=1):
            question = item["question"]
            print(f"[{index}/{len(questions)}] {item.get('id', '')}")

            try:
                result = answer(
                    question,
                    chunk_size=config.DEFAULT_CHUNK_SIZE,
                    k=config.TOP_K,
                )

                hits = result["hits"]

                # Matches the gate currently implemented in ask.py.
                gate_refused = (
                    not hits
                    or hits[0]["distance"] > config.MAX_DISTANCE
                )

                record = {
                    "id": item.get("id"),
                    "scope": item.get("scope"),
                    "question": question,
                    "expected_answer": item.get("expected_answer"),
                    "gate_refused": gate_refused,
                    # This is only a rough automatic indicator.
                    # A final judgment still needs manual review.
                    "exact_refusal": (
                        result["answer"].strip() == NOT_FOUND
                    ),
                    "answer": result["answer"],
                    "hits": hits,
                    "manual_judgment": None,
                    "notes": None,
                }

            except Exception as error:
                # Preserve failures rather than counting them as refusals.
                record = {
                    "id": item.get("id"),
                    "scope": item.get("scope"),
                    "question": question,
                    "error": f"{type(error).__name__}: {error}",
                }

            output_file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
            output_file.flush()

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    main(args.limit)