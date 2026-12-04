"""Report answer behaviour and manual judgments without treating refusal as truth.

    python summarize_answers.py grounded_answers.jsonl
    python summarize_answers.py baseline_answers.jsonl --compare grounded_answers.jsonl
    python summarize_answers.py answer_evaluation.jsonl  # historical, unversioned

Importing this module has no side effects and needs no LangChain/model packages.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from evaluation_records import MANUAL_JUDGMENTS, latest_attempts, read_records, successful


def behaviour_counts(rows):
    ok = [row for row in rows if successful(row)]
    judgments = Counter(row.get("manual_judgment") or "pending" for row in ok)
    return {
        "attempted_unique": len(rows),
        "successful": len(ok),
        "failed": len(rows) - len(ok),
        "gate_refusals": sum(row.get("gate_refused") is True for row in ok),
        "generator_exact_refusals": sum(
            row.get("generator_exact_refusal", row.get("gate_refused") is False
                    and row.get("exact_refusal") is True) is True
            for row in ok
        ),
        "final_exact_refusals": sum(row.get("exact_refusal") is True for row in ok),
        "non_exact_refusal_responses": sum(row.get("exact_refusal") is False for row in ok),
        "unknown_gate_flags": sum(not isinstance(row.get("gate_refused"), bool) for row in ok),
        "unknown_exact_refusal_flags": sum(not isinstance(row.get("exact_refusal"), bool) for row in ok),
        "manual_judgments": dict(judgments),
        "invalid_manual_labels": sorted(set(judgments) - set(MANUAL_JUDGMENTS) - {"pending"}),
    }


def summarize_records(records):
    groups = defaultdict(list)
    manifests = {}
    for row in records:
        run_id = row.get("run_id", "legacy_unversioned")
        if row.get("record_type") == "run":
            if run_id in manifests:
                raise ValueError(f"Duplicate run manifest: {run_id}")
            manifests[run_id] = row
        else:
            groups[run_id].append(row)
    reports = []
    for run_id in sorted(set(groups) | set(manifests)):
        attempts = groups[run_id]
        latest = latest_attempts(attempts)
        rows = list(latest.values())
        manifest = manifests.get(run_id, {})
        settings = manifest.get("run_config")
        selected_ids = settings.get("selected_question_ids", []) if settings else None
        remaining_ids = [key for key in selected_ids if key not in latest] if selected_ids is not None else None
        categories = sorted({row.get("category") or "unspecified" for row in rows
                             if row.get("scope") == "out_of_scope"})
        reports.append({
            "run_id": run_id, "run_config": settings,
            "planned": len(selected_ids) if selected_ids is not None else None,
            "attempt_records": len(attempts),
            "not_attempted_ids": remaining_ids,
            "failed_latest_ids": [row["id"] for row in rows if not successful(row)],
            "overall": behaviour_counts(rows),
            "by_scope": {scope: behaviour_counts([row for row in rows if row.get("scope") == scope])
                         for scope in ("in_scope", "out_of_scope")},
            "out_of_scope_by_category": {
                category: behaviour_counts([
                    row for row in rows if row.get("scope") == "out_of_scope"
                    and (row.get("category") or "unspecified") == category
                ]) for category in categories
            },
        })
    return reports


def comparison_warnings(left_records, right_records):
    """Comparison is descriptive; warn rather than fabricate missing provenance."""
    left = summarize_records(left_records)
    right = summarize_records(right_records)
    if len(left) != 1 or len(right) != 1:
        return ["Compare files containing exactly one run each."]
    a, b = left[0], right[0]
    if not a["run_config"] or not b["run_config"]:
        return ["Historical/unversioned file: matched model, settings, and selection cannot be verified."]
    # The intended changed variable is the prompt, not the model, gate, or sample.
    messages = []
    for key in ("model", "embedding_model_configured", "chunk_size", "configured_overlap", "k",
                "max_distance", "dataset_sha256", "seed", "selection", "selected_question_ids",
                "runtime_source_sha256"):
        if a["run_config"].get(key) != b["run_config"].get(key):
            messages.append(f"Different {key}; this is not a prompt-only comparison.")
    if a["failed_latest_ids"] or b["failed_latest_ids"] or a["not_attempted_ids"] or b["not_attempted_ids"]:
        messages.append("One or both runs are incomplete; do not compare aggregate denominators blindly.")
    def last_successes(records):
        return {key: row for key, row in latest_attempts(records).items() if successful(row)}
    a_rows, b_rows = last_successes(left_records), last_successes(right_records)
    common = sorted(set(a_rows) & set(b_rows))
    if any(a_rows[key].get("hits") != b_rows[key].get("hits") for key in common):
        messages.append("Retrieved hits differ for a shared question; the evidence was not held fixed.")
    if not common:
        messages.append("No shared successfully evaluated questions.")
    return messages


def print_reports(path, reports):
    print(f"\nFILE: {path}")
    for report in reports:
        settings = report["run_config"] or {}
        print(f"Run: {report['run_id'][:16]} | Prompt: {settings.get('prompt_version', 'unknown')}")
        print(f"Model: {settings.get('model', 'unknown')} | Threshold: {settings.get('max_distance', 'unknown')}")
        print(f"Planned: {report['planned'] if report['planned'] is not None else 'unknown (legacy)'} | "
              f"Attempt records: {report['attempt_records']} | "
              f"Unique attempted: {report['overall']['attempted_unique']} | "
              f"Failed latest: {report['overall']['failed']}")
        if report["not_attempted_ids"]:
            print("Not attempted:", ", ".join(report["not_attempted_ids"]))
        if report["failed_latest_ids"]:
            print("Failed IDs:", ", ".join(report["failed_latest_ids"]))
        for scope, counts in report["by_scope"].items():
            print(f"  {scope}: successful={counts['successful']}, failed={counts['failed']}, "
                  f"gate refusals={counts['gate_refusals']}, "
                  f"generator exact refusals={counts['generator_exact_refusals']}, "
                  f"final exact refusals={counts['final_exact_refusals']}, "
                  f"non-exact-refusal responses={counts['non_exact_refusal_responses']}")
            print(f"    Manual judgments: {counts['manual_judgments']}")
            if counts["invalid_manual_labels"]:
                print(f"    WARNING invalid manual labels: {counts['invalid_manual_labels']}")
            if counts["unknown_gate_flags"] or counts["unknown_exact_refusal_flags"]:
                print("    WARNING: some automatic behaviour flags are missing.")
        for category, counts in report["out_of_scope_by_category"].items():
            print(f"  OOS {category}: successful={counts['successful']}, failed={counts['failed']}, "
                  f"gate refusals={counts['gate_refusals']}, final exact refusals={counts['final_exact_refusals']}")
    print("Non-refusal is NOT correctness; exact refusal is NOT necessarily appropriate.")
    print("Partial answers, premise corrections, and non-exact refusals require manual review.")
    print("Benchmark scope/reference answers are provisional; review evidence, not just stored gold text.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent / "answer_evaluation_evidence_v2.jsonl")
    parser.add_argument("--compare", type=Path, help="Show a second run and warn about confounded comparisons.")
    args = parser.parse_args()
    try:
        if not args.path.is_file():
            raise ValueError(f"No answer file: {args.path}")
        records = read_records(args.path)
        if not records:
            raise ValueError("Answer file is empty")
        print_reports(args.path, summarize_records(records))
        if args.compare:
            if not args.compare.is_file():
                raise ValueError(f"No comparison file: {args.compare}")
            other = read_records(args.compare)
            if not other:
                raise ValueError("Comparison file is empty")
            print_reports(args.compare, summarize_records(other))
            warnings = comparison_warnings(records, other)
            if warnings:
                for warning in warnings:
                    print("COMPARISON WARNING:", warning)
            else:
                print("Same recorded non-prompt settings and retrieved hits for shared successes. "
                      "Generation can still vary; this is a pilot, not a causal proof.")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
