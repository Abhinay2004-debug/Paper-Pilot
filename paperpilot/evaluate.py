"""Evaluate PaperPilot retrieval quality."""

import argparse
import json
import re
from pathlib import Path

import config
from retrieve import retrieve
from evaluation_metrics import (
    precision_at_k,
    hit_rate_at_k,
    reciprocal_rank,
)


STOP_WORDS = {
    "about", "above", "after", "again", "against", "also", "among",
    "because", "before", "being", "between", "both", "could", "does",
    "doing", "during", "each", "from", "have", "having", "into",
    "itself", "more", "most", "other", "over", "same", "should",
    "some", "such", "than", "that", "their", "them", "there",
    "these", "they", "this", "those", "through", "under", "using",
    "very", "what", "when", "where", "which", "while", "with",
    "would", "your",
}


def get_answer_terms(expected_answer: str) -> set[str]:
    """Extract meaningful words from the expected answer."""
    words = re.findall(r"[a-zA-Z0-9]+", expected_answer.lower())

    return {
        word
        for word in words
        if len(word) >= 4 and word not in STOP_WORDS
    }


def relevance_labels(results, expected_paper_id, expected_answer):
    """
    Mark a retrieved chunk relevant when:
    1. It belongs to the expected paper.
    2. It contains at least two meaningful terms from the expected answer.
    """
    answer_terms = get_answer_terms(expected_answer)
    labels = []

    for result in results:
        retrieved_paper_id = result.get("paper_id")
        retrieved_text = result.get("text", "").lower()

        retrieved_terms = set(
            re.findall(r"[a-zA-Z0-9]+", retrieved_text)
        )

        overlap = answer_terms.intersection(retrieved_terms)

        is_relevant = (
            retrieved_paper_id == expected_paper_id
            and len(overlap) >= 2
        )

        labels.append(int(is_relevant))

    return labels


def main(chunk_size: int, k: int):
    eval_path = Path(__file__).parent / "eval_questions.json"
    data = json.loads(eval_path.read_text(encoding="utf-8"))

    answerable = [
        item for item in data["questions"]
        if item["scope"] == "in_scope"
    ]

    out_of_scope = [
        item for item in data["questions"]
        if item["scope"] == "out_of_scope"
    ]

    precision_scores = []
    hit_scores = []
    reciprocal_ranks = []
    in_scope_distances = []

    for item in answerable:
        question = item["question"]
        expected_paper_id = item["paper_id"]
        expected_answer = item["expected_answer"]

        results = retrieve(
            question,
            k=k,
            chunk_size=chunk_size,
        )

        distance = results[0]["distance"] if results else float("inf")
        in_scope_distances.append(distance)

        labels = relevance_labels(
            results,
            expected_paper_id,
            expected_answer,
        )

        if not any(labels):
            print("\nMISSED QUESTION:")
            print("Question:", question)
            print("Expected paper:", expected_paper_id)
            print("Expected answer:", expected_answer[:300])

            for result in results:
                print("Retrieved paper:", result.get("paper_id"))
                print(
                    "Distance:",
                    round(result.get("distance", 0), 4),
                )
                print("Text:", result.get("text", "")[:250])
                print("-" * 40)

        precision_scores.append(precision_at_k(labels, k))
        hit_scores.append(hit_rate_at_k(labels, k))
        reciprocal_ranks.append(reciprocal_rank(labels))

    count = len(answerable)

    precision = (
        sum(precision_scores) / count
        if count else 0
    )

    hit_rate = (
        sum(hit_scores) / count
        if count else 0
    )

    mrr = (
        sum(reciprocal_ranks) / count
        if count else 0
    )

    oos_distances = []

    for item in out_of_scope:
        question = item["question"]

        results = retrieve(
            question,
            k=1,
            chunk_size=chunk_size,
        )

        distance = results[0]["distance"] if results else float("inf")
        oos_distances.append(distance)

        did_refuse = distance > config.MAX_DISTANCE

        print(
            f"\nOOS question: {question}\n"
            f"Distance: {distance:.4f} | "
            f"Refused: {did_refuse}"
        )

    oos_count = len(out_of_scope)

    refused = sum(
        distance > config.MAX_DISTANCE
        for distance in oos_distances
    )

    refusal_rate = refused / oos_count if oos_count else 0

    print(f"\nChunk size: {chunk_size} | K: {k}")
    print(f"Answerable questions: {count}")
    print(f"Out-of-scope questions: {oos_count}")
    print(f"Precision@{k}: {precision:.2%}")
    print(f"Hit Rate@{k}: {hit_rate:.2%}")
    print(f"MRR: {mrr:.3f}")
    print(
        f"Out-of-scope refusal: "
        f"{refused}/{oos_count} ({refusal_rate:.2%})"
    )

    print("\nTHRESHOLD TEST")

    thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.62, 0.65, 0.70]

    for threshold in thresholds:
        accepted = sum(
            distance <= threshold
            for distance in in_scope_distances
        )

        threshold_refused = sum(
            distance > threshold
            for distance in oos_distances
        )

        in_scope_rate = (
            accepted / len(in_scope_distances)
            if in_scope_distances else 0
        )

        oos_refusal_rate = (
            threshold_refused / len(oos_distances)
            if oos_distances else 0
        )

        print(
            f"Threshold: {threshold:.2f} | "
            f"In-scope accepted: {in_scope_rate:.1%} | "
            f"OOS refused: {oos_refusal_rate:.1%}"
        )

    output = {
        "chunk_size": chunk_size,
        "k": k,
        "answerable_count": count,
        "out_of_scope_count": oos_count,
        "precision_at_k": precision,
        "hit_rate_at_k": hit_rate,
        "mrr": mrr,
        "out_of_scope_refusal_rate": refusal_rate,
    }

    output_path = Path(__file__).parent / "evaluation_results.json"

    output_path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--chunk",
        type=int,
        default=config.DEFAULT_CHUNK_SIZE,
    )

    parser.add_argument(
        "--k",
        type=int,
        default=config.TOP_K,
    )

    args = parser.parse_args()

    main(args.chunk, args.k)
