"""Diagnose the distance gate without generating answers.

Default: replay the distances already saved in answer_evaluation.jsonl.
Live: query the existing local index for every benchmark question (no Gemini).
Neither mode changes the production threshold, index, benchmark, or old results.

    python diagnose_gate.py
    python diagnose_gate.py --live --output gate_diagnostics_live.json

Replay needs only Python's standard library. Live mode additionally needs the
project dependencies, downloaded embedding model, and an ingested Chroma index.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

import config

BASE_DIR = Path(__file__).resolve().parent
SCOPES = ("in_scope", "out_of_scope")


def refused(distance, threshold):
    """Mirror ask.py: no hits refuse; otherwise refuse strictly above threshold."""
    return distance is None or distance > threshold


def operating_point(records, threshold):
    positive = [r for r in records if r["scope"] == "in_scope"]
    negative = [r for r in records if r["scope"] == "out_of_scope"]
    accepted = sum(not refused(r["distance"], threshold) for r in positive)
    rejected = sum(refused(r["distance"], threshold) for r in negative)
    positive_rate = accepted / len(positive) if positive else None
    negative_rate = rejected / len(negative) if negative else None
    return {
        "threshold": threshold,
        "in_scope_count": len(positive),
        "in_scope_accepted": accepted,
        "in_scope_false_refusals": len(positive) - accepted,
        "in_scope_acceptance_rate": positive_rate,
        "out_of_scope_count": len(negative),
        "out_of_scope_refused": rejected,
        "out_of_scope_false_acceptances": len(negative) - rejected,
        "out_of_scope_refusal_rate": negative_rate,
        "balanced_accuracy": (positive_rate + negative_rate) / 2
        if positive_rate is not None and negative_rate is not None else None,
    }


def distance_auc(records):
    """Empirical AUC for accepting in-scope using -distance; ties score one half.

    No-hit records have infinite distance (lowest acceptance score). AUC is a
    sample ranking diagnostic, not evidence that a threshold generalizes.
    """
    positive = [r["distance"] if r["distance"] is not None else math.inf
                for r in records if r["scope"] == "in_scope"]
    negative = [r["distance"] if r["distance"] is not None else math.inf
                for r in records if r["scope"] == "out_of_scope"]
    if not positive or not negative:
        return None
    return sum((a < b) + 0.5 * (a == b) for a in positive for b in negative) / (
        len(positive) * len(negative)
    )


def from_saved(path):
    """Replay the latest recorded attempt per ID; explicitly count failures."""
    latest = {}
    attempts = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
        if not row.get("id"):
            raise ValueError(f"Missing question ID at {path}:{line_number}")
        attempts += 1
        latest[row["id"]] = row

    records = []
    failures = []
    for row in latest.values():
        if "error" in row or "answer" not in row or "hits" not in row:
            failures.append(row["id"])
            continue
        hits = row["hits"]
        if any(not math.isfinite(float(h["distance"])) for h in hits):
            raise ValueError(f"Non-finite distance in {row['id']}")
        records.append({
            "id": row["id"],
            "question": row.get("question"),
            "scope": row["scope"],
            "category": row.get("category"),
            "distance": float(hits[0]["distance"]) if hits else None,
            "distances_sorted": all(a["distance"] <= b["distance"]
                                    for a, b in zip(hits, hits[1:])),
            "recorded_gate_refused": row.get("gate_refused"),
            "exact_refusal": row.get("exact_refusal"),
            "generation_model": row.get("model"),
        })
    return records, {
        "mode": "saved_distance_replay_NOT_fresh_retrieval",
        "input": str(path),
        "attempts": attempts,
        "unique_ids": len(latest),
        "excluded_failed_latest_attempt_ids": failures,
        "warning": (
            "Saved answers do not record embedding/index/prompt versions or the "
            "original threshold. Decisions below replay current thresholds, not "
            "a newly generated answer. First-per-scope sampling is not representative."
        ),
    }


def from_live(chunk_size, k):
    # Lazy imports keep replay independent of Chroma, models, and LangChain.
    import chromadb
    from retrieve import IndexNotFoundError, retrieve

    if not config.DB_DIR.is_dir():
        raise IndexNotFoundError(
            f"No Chroma database at {config.DB_DIR}. "
            f"Run python ingest.py --chunk {chunk_size} first."
        )
    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    collection = client.get_collection(f"papers_{chunk_size}")
    metadata = collection.metadata or {}
    configuration = getattr(collection, "configuration", {}) or {}
    metric = metadata.get("hnsw:space") or (configuration.get("hnsw") or {}).get("space")
    if metric != "cosine":
        raise ValueError(
            f"Index metric is {metric!r}, not verified cosine. Do not interpret "
            "these scores using the cosine threshold; inspect/rebuild the index."
        )

    data = json.loads((BASE_DIR / "eval_questions.json").read_text(encoding="utf-8"))
    records = []
    for index, item in enumerate(data["questions"], 1):
        # Mirror evaluate.py: positive retrieval uses k, OOS uses k=1.
        query_k = k if item["scope"] == "in_scope" else 1
        hits = retrieve(item["question"], k=query_k, chunk_size=chunk_size)
        if any(not math.isfinite(float(h["distance"])) for h in hits):
            raise ValueError(f"Non-finite distance in {item['id']}")
        records.append({
            "id": item["id"],
            "question": item["question"],
            "scope": item["scope"],
            "category": item.get("category"),
            "distance": float(hits[0]["distance"]) if hits else None,
            "distances_sorted": all(a["distance"] <= b["distance"]
                                    for a, b in zip(hits, hits[1:])),
            "nearest_paper_id": hits[0]["paper_id"] if hits else None,
            "nearest_page": hits[0]["page"] if hits else None,
            "query_k": query_k,
        })
        print(f"[{index}/{len(data['questions'])}] {item['id']}")
    return records, {
        "mode": "fresh_retrieval_NO_generation",
        "embedding_model": config.EMBED_MODEL,
        "index_metric": metric,
        "index_collection_metadata": metadata,
        "index_chunk_count": collection.count(),
        "chunk_size": chunk_size,
        "configured_overlap": config.CHUNK_OVERLAP,
        "in_scope_k": k,
        "out_of_scope_k": 1,
        "warning": (
            "Labels are the current uncorrected benchmark. This is exploratory, "
            "not held-out threshold selection. Index metadata must independently "
            "be checked against the configured model, overlap, and cosine metric."
        ),
    }


def summarize(records, threshold):
    if not records:
        raise ValueError("No usable retrieval records")
    if any(r["scope"] not in SCOPES for r in records):
        raise ValueError("Unknown scope")
    thresholds = sorted({0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.62, 0.70, threshold})
    groups = {}
    for scope in SCOPES:
        distances = [r["distance"] for r in records
                     if r["scope"] == scope and r["distance"] is not None]
        groups[scope] = {
            "count": sum(r["scope"] == scope for r in records),
            "no_hits": sum(r["scope"] == scope and r["distance"] is None for r in records),
            "min": min(distances) if distances else None,
            "median": median(distances) if distances else None,
            "max": max(distances) if distances else None,
        }
    return {
        "distance_summary": groups,
        "unsorted_hit_ids": [r["id"] for r in records if not r["distances_sorted"]],
        "current_threshold": operating_point(records, threshold),
        "threshold_sweep": [operating_point(records, t) for t in thresholds],
        "empirical_acceptance_auc": distance_auc(records),
        "recorded_exact_refusals": {
            scope: sum(r.get("exact_refusal") is True for r in records if r["scope"] == scope)
            for scope in SCOPES
        } if any("exact_refusal" in r for r in records) else None,
        "categories": dict(Counter(r.get("category") or "unspecified" for r in records)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--input", type=Path, default=BASE_DIR / "answer_evaluation.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--chunk", type=int, default=config.DEFAULT_CHUNK_SIZE)
    parser.add_argument("--k", type=int, default=config.TOP_K)
    args = parser.parse_args()
    if args.k <= 0 or args.chunk <= config.CHUNK_OVERLAP:
        parser.error("k must be positive and chunk must exceed CHUNK_OVERLAP")
    if args.output and args.output.exists():
        parser.error("Output exists; choose a new filename to preserve previous runs")
    if args.live:
        records, provenance = from_live(args.chunk, args.k)
    else:
        records, provenance = from_saved(args.input)
    report = {"provenance": provenance, "summary": summarize(records, config.MAX_DISTANCE),
              "records": records}
    print(json.dumps(report["provenance"], indent=2))
    print("\nThreshold | In-scope accepted | OOS refused")
    for row in report["summary"]["threshold_sweep"]:
        print(f"{row['threshold']:.2f}      | "
              f"{row['in_scope_accepted']}/{row['in_scope_count']}               | "
              f"{row['out_of_scope_refused']}/{row['out_of_scope_count']}")
    print(f"Empirical acceptance AUC: {report['summary']['empirical_acceptance_auc']}")
    print("Do not tune production settings on this exploratory sample.")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
