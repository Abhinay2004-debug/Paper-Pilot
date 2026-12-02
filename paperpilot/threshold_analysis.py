"""Analyze distance thresholds for PaperPilot OOS detection."""

import json
from pathlib import Path

import config
from retrieve import retrieve


def main():
    eval_path = Path(__file__).parent / "eval_questions.json"
    data = json.loads(eval_path.read_text(encoding="utf-8"))

    questions = data["questions"]

    in_scope = [
        item for item in questions
        if item["scope"] == "in_scope"
    ]

    out_of_scope = [
        item for item in questions
        if item["scope"] == "out_of_scope"
    ]

    print("Collecting retrieval distances...")

    in_scope_distances = []
    oos_distances = []

    for item in in_scope:
        results = retrieve(
            item["question"],
            k=1,
            chunk_size=config.DEFAULT_CHUNK_SIZE,
        )

        distance = (
            results[0]["distance"]
            if results
            else float("inf")
        )

        in_scope_distances.append(distance)

    for item in out_of_scope:
        results = retrieve(
            item["question"],
            k=1,
            chunk_size=config.DEFAULT_CHUNK_SIZE,
        )

        distance = (
            results[0]["distance"]
            if results
            else float("inf")
        )

        oos_distances.append(distance)

    print("\nThreshold analysis")
    print("-" * 75)
    print(
        f"{'Threshold':<12}"
        f"{'In-scope accepted':<22}"
        f"{'OOS refused':<18}"
        f"{'OOS refusal rate':<18}"
    )
    print("-" * 75)

    thresholds = [
        0.50, 0.55, 0.60, 0.62, 0.64,
        0.66, 0.68, 0.70, 0.72, 0.75,
    ]

    for threshold in thresholds:
        accepted = sum(
            distance <= threshold
            for distance in in_scope_distances
        )

        refused = sum(
            distance > threshold
            for distance in oos_distances
        )

        refusal_rate = (
            refused / len(oos_distances)
            if oos_distances else 0
        )

        print(
            f"{threshold:<12.2f}"
            f"{accepted}/{len(in_scope):<22}"
            f"{refused}/{len(out_of_scope):<18}"
            f"{refusal_rate:.1%}"
        )


if __name__ == "__main__":
    main()