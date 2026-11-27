"""Evaluate retrieval hit rate and threshold-based out-of-scope refusal."""
import argparse
import csv
import json
from pathlib import Path

import config
from retrieve import retrieve


def main(chunk_size: int, k: int):
    eval_path = Path(__file__).parent / "eval_questions.json"
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    answerable = data["answerable"]

    hits_ok = 0
    for item in answerable:
        results = retrieve(item["q"], k=k, chunk_size=chunk_size)
        ok = any(
            result["paper_id"] == item["paper_id"]
            and item["keyword"].lower() in result["text"].lower()
            for result in results
        )
        hits_ok += int(ok)
        print(f"[{'HIT' if ok else 'MISS'}] {item['q']}")

    refused = 0
    for question in data["out_of_scope"]:
        results = retrieve(question, k=1, chunk_size=chunk_size)
        best_distance = results[0]["distance"] if results else float("inf")
        did_refuse = best_distance > config.MAX_DISTANCE
        refused += int(did_refuse)
        print(f"[OOS distance {best_distance:.3f}; refused={did_refuse}] {question}")

    hit_rate = hits_ok / len(answerable) if answerable else 0.0
    refusal_rate = refused / len(data["out_of_scope"]) if data["out_of_scope"] else 0.0
    print(
        f"\nchunk={chunk_size} characters | hit rate@{k}: "
        f"{hits_ok}/{len(answerable)} = {hit_rate:.0%} | "
        f"out-of-scope refused: {refused}/{len(data['out_of_scope'])} = {refusal_rate:.0%}"
    )

    results_path = Path(__file__).parent / "results.csv"
    new_file = not results_path.exists()
    with results_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(["chunk_chars", "k", "hit_rate", "oos_refusal_rate"])
        writer.writerow([chunk_size, k, f"{hit_rate:.2f}", f"{refusal_rate:.2f}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", type=int, default=config.DEFAULT_CHUNK_SIZE)
    parser.add_argument("--k", type=int, default=config.TOP_K)
    args = parser.parse_args()
    main(args.chunk, args.k)
