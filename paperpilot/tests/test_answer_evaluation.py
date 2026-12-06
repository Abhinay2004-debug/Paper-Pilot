import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import evaluate_answers as evaluation
from evaluation_records import read_records
from summarize_answers import comparison_warnings, summarize_records


def questions():
    # Enough data for the pilot, without relying on the real benchmark contents.
    return ([{"id": f"Q{paper}_{i}", "scope": "in_scope", "paper_id": str(paper),
              "question": f"Question {paper}/{i}", "expected_answer": "REFERENCE_NOT_FOR_MODEL"}
             for paper in range(12) for i in range(2)]
            + [{"id": f"{category}_{i}", "scope": "out_of_scope", "category": category,
                "question": f"Question {category}/{i}", "expected_answer": "REFERENCE_NOT_FOR_MODEL"}
               for category, count in (("hard_negative", 12), ("adjacent_topic", 4), ("unrelated", 4))
               for i in range(count)])


def settings(selected, **overrides):
    result = evaluation.build_run_config(
        selected, b"dataset", prompt_version="evidence_v2", chunk_size=1200,
        k=4, seed=42, selection="test",
    )
    result.update(overrides)
    return result


def answer_result(text="Generated response"):
    return {"answer": text, "hits": [], "gate_refused": False,
            "generation_called": True, "generator_exact_refusal": False,
            "exact_refusal": False, "prompt_version": "evidence_v2"}


def test_pilot_is_seeded_covers_papers_categories_and_has_same_ids_for_both_prompts():
    data = questions()
    selected = evaluation.select_questions(data, seed=42, pilot=True)
    assert selected == evaluation.select_questions(data, seed=42, pilot=True)
    assert selected != evaluation.select_questions(data, seed=43, pilot=True)
    assert len(selected) == len({q["id"] for q in selected}) == 24
    assert len({q["paper_id"] for q in selected if q["scope"] == "in_scope"}) == 12
    assert [sum(q.get("category") == c for q in selected)
            for c in ("hard_negative", "adjacent_topic", "unrelated")] == [8, 2, 2]
    assert settings(selected)["selected_question_ids"] == settings(
        selected, prompt_version="legacy_v1"
    )["selected_question_ids"]


def test_per_scope_sample_is_not_just_first_topic_and_validates_counts():
    selected = evaluation.select_questions(questions(), per_scope=5)
    assert len(selected) == 10
    assert len({q["paper_id"] for q in selected if q["scope"] == "in_scope"}) == 5
    assert len({q["category"] for q in selected if q["scope"] == "out_of_scope"}) == 3
    with pytest.raises(ValueError, match="positive"):
        evaluation.select_questions(questions(), per_scope=0)
    with pytest.raises(ValueError, match="only one"):
        evaluation.select_questions(questions(), per_scope=5, pilot=True)


def test_new_output_manifest_and_no_reference_leak(monkeypatch, tmp_path):
    selected = questions()[:1]
    output = tmp_path / "answers.jsonl"
    generator = Mock(return_value=answer_result())
    monkeypatch.setattr(evaluation, "answer", generator)
    evaluation.run_evaluation(selected, output, settings(selected))
    records = read_records(output)
    assert records[0]["record_type"] == "run"
    assert records[1]["status"] == "success"
    assert records[1]["manual_judgment"] is None
    assert records[1]["expected_answer"] == "REFERENCE_NOT_FOR_MODEL"
    generator.assert_called_once_with(selected[0]["question"], chunk_size=1200,
                                      k=4, prompt_version="evidence_v2",
                                      neighbour_radius=0)
    assert "REFERENCE_NOT_FOR_MODEL" not in repr(generator.call_args)


def test_existing_output_never_overwritten_and_resume_skips_success(monkeypatch, tmp_path):
    selected = questions()[:1]
    output = tmp_path / "answers.jsonl"
    generator = Mock(return_value=answer_result())
    monkeypatch.setattr(evaluation, "answer", generator)
    config = settings(selected)
    evaluation.run_evaluation(selected, output, config)
    before = output.read_bytes()
    with pytest.raises(ValueError, match="Output exists"):
        evaluation.run_evaluation(selected, output, config)
    evaluation.run_evaluation(selected, output, config, resume=True)
    assert output.read_bytes() == before
    assert generator.call_count == 1


@pytest.mark.parametrize("changed", [
    {"prompt_version": "legacy_v1"}, {"model": "different-model"},
    {"max_distance": 0.5}, {"dataset_sha256": "changed"},
    {"runtime_source_sha256": "changed"}, {"seed": 99},
])
def test_resume_rejects_changed_settings_before_api(monkeypatch, tmp_path, changed):
    selected = questions()[:1]
    output = tmp_path / "answers.jsonl"
    config = settings(selected)
    output.write_text(json.dumps({"record_type": "run", "run_id": evaluation.digest(config),
                                  "run_config": config}) + "\n")
    generator = Mock()
    monkeypatch.setattr(evaluation, "answer", generator)
    with pytest.raises(ValueError, match="Cannot resume"):
        evaluation.run_evaluation(selected, output, {**config, **changed}, resume=True)
    generator.assert_not_called()


def test_legacy_resume_rejected_without_touching_historical_file(monkeypatch, tmp_path):
    selected = questions()[:1]
    output = tmp_path / "legacy.jsonl"
    output.write_text(json.dumps({"id": "old", "answer": "Historical", "scope": "in_scope"}) + "\n")
    before = output.read_bytes()
    monkeypatch.setattr(evaluation, "answer", Mock())
    with pytest.raises(ValueError, match="unversioned"):
        evaluation.run_evaluation(selected, output, settings(selected), resume=True)
    assert output.read_bytes() == before


def test_missing_index_stops_once_and_resume_retries_error(monkeypatch, tmp_path):
    selected = questions()[:2]
    output = tmp_path / "answers.jsonl"
    generator = Mock(side_effect=evaluation.IndexNotFoundError("Missing index"))
    monkeypatch.setattr(evaluation, "answer", generator)
    config = settings(selected)
    evaluation.run_evaluation(selected, output, config)
    assert generator.call_count == 1
    records = read_records(output)
    assert records[1]["status"] == "error"
    report = summarize_records(records)[0]
    assert report["planned"] == 2
    assert report["overall"]["failed"] == 1
    assert report["not_attempted_ids"] == [selected[1]["id"]]

    generator.side_effect = None
    generator.return_value = answer_result()
    evaluation.run_evaluation(selected, output, config, resume=True)
    assert generator.call_count == 3
    report = summarize_records(read_records(output))[0]
    assert report["overall"]["failed"] == 0
    assert report["overall"]["successful"] == 2
    assert report["attempt_records"] == 3


def test_rate_limit_stops_and_error_does_not_persist_key(monkeypatch, tmp_path):
    selected = questions()[:2]
    output = tmp_path / "answers.jsonl"
    # Fake credential used only to verify redaction; not an actual API key.
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-credential")
    generator = Mock(side_effect=RuntimeError("429 RESOURCE_EXHAUSTED fake-test-credential"))
    monkeypatch.setattr(evaluation, "answer", generator)
    evaluation.run_evaluation(selected, output, settings(selected))
    assert generator.call_count == 1
    assert "fake-test-credential" not in output.read_text()
    assert "[REDACTED]" in output.read_text()


def test_recoverable_error_is_visible_and_does_not_hide_next_answer(monkeypatch, tmp_path):
    selected = questions()[:2]
    output = tmp_path / "answers.jsonl"
    monkeypatch.setattr(evaluation, "answer", Mock(side_effect=[RuntimeError("transient"), answer_result()]))
    evaluation.run_evaluation(selected, output, settings(selected))
    report = summarize_records(read_records(output))[0]
    assert report["overall"]["attempted_unique"] == 2
    assert report["overall"]["successful"] == 1
    assert report["overall"]["failed"] == 1


def test_summary_separates_refusal_stages_and_manual_correctness():
    rows = [
        {"id": "a", "scope": "out_of_scope", "answer": "Refusal", "gate_refused": True,
         "exact_refusal": True, "manual_judgment": "false_refusal"},
        {"id": "b", "scope": "out_of_scope", "answer": "Refusal", "gate_refused": False,
         "exact_refusal": True, "manual_judgment": "appropriate_refusal"},
        {"id": "c", "scope": "in_scope", "answer": "Partial answer", "gate_refused": False,
         "exact_refusal": False, "manual_judgment": "partial"},
        {"id": "d", "scope": "out_of_scope", "answer": "Supported correction", "gate_refused": False,
         "exact_refusal": False, "manual_judgment": "appropriate_correction"},
    ]
    summary = summarize_records(rows)[0]
    assert summary["overall"]["gate_refusals"] == 1
    assert summary["overall"]["generator_exact_refusals"] == 1
    assert summary["overall"]["final_exact_refusals"] == 2
    assert summary["overall"]["non_exact_refusal_responses"] == 2
    assert summary["overall"]["manual_judgments"]["appropriate_correction"] == 1
    assert "accuracy" not in summary["overall"]


def test_latest_failure_is_counted_not_removed_from_denominator():
    rows = [{"id": "a", "scope": "in_scope", "answer": "Earlier success"},
            {"id": "a", "scope": "in_scope", "error": "Later failure"}]
    report = summarize_records(rows)[0]
    assert report["attempt_records"] == 2
    assert report["overall"]["failed"] == 1
    assert report["overall"]["successful"] == 0
    assert report["failed_latest_ids"] == ["a"]


def test_comparison_detects_configuration_and_evidence_changes():
    selected = questions()[:1]
    a = settings(selected, prompt_version="legacy_v1")
    b = settings(selected)
    def run(config, hits):
        run_id = evaluation.digest(config)
        return [{"record_type": "run", "run_id": run_id, "run_config": config},
                {"id": selected[0]["id"], "run_id": run_id, "scope": "in_scope",
                 "answer": "Text", "hits": hits, "gate_refused": False, "exact_refusal": False}]
    assert comparison_warnings(run(a, []), run(b, [])) == []
    warnings = comparison_warnings(run(a, []), run({**b, "max_distance": 0.5}, [{"distance": 0.1}]))
    assert any("max_distance" in warning for warning in warnings)
    assert any("hits differ" in warning for warning in warnings)


def test_corrupted_jsonl_fails_loudly(tmp_path):
    output = tmp_path / "broken.jsonl"
    output.write_text('{"id": "partial"')
    with pytest.raises(ValueError, match="Invalid JSON"):
        read_records(output)


def test_default_cli_has_no_implicit_full_run_and_dry_run_is_supported():
    args = evaluation.build_parser().parse_args([])
    assert not args.all_questions
    assert args.per_scope is None  # main converts this safe default to 5 per scope.
    assert evaluation.build_parser().parse_args(["--pilot", "--dry-run"]).dry_run
    with pytest.raises(SystemExit):
        evaluation.build_parser().parse_args(["--pilot", "--all"])


def test_resume_can_append_after_complete_record_without_trailing_newline(monkeypatch, tmp_path):
    selected = questions()[:1]
    output = tmp_path / "answers.jsonl"
    config = settings(selected)
    output.write_text(json.dumps({"record_type": "run", "run_id": evaluation.digest(config),
                                  "run_config": config}))
    monkeypatch.setattr(evaluation, "answer", Mock(return_value=answer_result()))
    evaluation.run_evaluation(selected, output, config, resume=True)
    assert len(read_records(output)) == 2


def test_status_error_with_answer_is_not_a_success():
    report = summarize_records([{"id": "a", "status": "error", "answer": "Stale answer"}])[0]
    assert report["overall"]["failed"] == 1
