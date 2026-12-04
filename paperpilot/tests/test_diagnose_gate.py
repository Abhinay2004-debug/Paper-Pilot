import json

import pytest

from diagnose_gate import distance_auc, from_saved, operating_point, refused, summarize


def row(scope, distance):
    return {"id": scope, "scope": scope, "distance": distance,
            "distances_sorted": True}


def test_no_hits_and_strict_threshold():
    assert refused(None, 0.62)
    assert not refused(0.62, 0.62)
    assert refused(0.621, 0.62)


def test_rates_count_both_kinds_of_error():
    rows = [row("in_scope", 0.2), row("in_scope", 0.8),
            row("out_of_scope", 0.3), row("out_of_scope", 0.9)]
    point = operating_point(rows, 0.62)
    assert point["in_scope_accepted"] == 1
    assert point["in_scope_false_refusals"] == 1
    assert point["out_of_scope_refused"] == 1
    assert point["out_of_scope_false_acceptances"] == 1
    assert point["balanced_accuracy"] == 0.5


def test_auc_orientation_ties_and_empty_class():
    assert distance_auc([row("in_scope", 0.1), row("out_of_scope", 0.9)]) == 1
    assert distance_auc([row("in_scope", 0.9), row("out_of_scope", 0.1)]) == 0
    assert distance_auc([row("in_scope", 0.1), row("out_of_scope", 0.1)]) == 0.5
    assert distance_auc([row("in_scope", None), row("out_of_scope", None)]) == 0.5
    assert distance_auc([row("in_scope", 0.1)]) is None


def test_saved_loader_reports_failed_latest_attempts(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [
        {"id": "q1", "scope": "in_scope", "answer": "OK", "hits": [{"distance": 0.1}]},
        {"id": "q1", "scope": "in_scope", "error": "later attempt failed"},
        {"id": "q2", "scope": "out_of_scope", "answer": "Refusal", "hits": []},
    ]))
    rows, provenance = from_saved(path)
    assert len(rows) == 1
    assert rows[0]["distance"] is None
    assert provenance["attempts"] == 3
    assert provenance["excluded_failed_latest_attempt_ids"] == ["q1"]


def test_saved_loader_rejects_nonfinite_distance(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text(json.dumps({"id": "q1", "scope": "in_scope", "answer": "OK",
                                "hits": [{"distance": float("nan")}]}))
    with pytest.raises(ValueError, match="Non-finite"):
        from_saved(path)


def test_summary_preserves_current_threshold_and_unsorted_warning():
    item = row("in_scope", 0.1)
    item["distances_sorted"] = False
    report = summarize([item, row("out_of_scope", 0.9)], 0.57)
    assert report["current_threshold"]["threshold"] == 0.57
    assert report["unsorted_hit_ids"] == ["in_scope"]
    assert report["recorded_exact_refusals"] is None


def test_live_diagnostic_rejects_noncosine_before_query(monkeypatch, tmp_path):
    import chromadb
    import config
    import retrieve
    from diagnose_gate import from_live
    from unittest.mock import Mock

    path = tmp_path / "l2"
    client = chromadb.PersistentClient(path=str(path))
    client.create_collection("papers_1200", metadata={"hnsw:space": "l2"})
    monkeypatch.setattr(config, "DB_DIR", path)
    query = Mock()
    monkeypatch.setattr(retrieve, "retrieve", query)
    with pytest.raises(ValueError, match="not verified cosine"):
        from_live(1200, 4)
    query.assert_not_called()


def test_live_diagnostic_records_metadata_and_mirrors_evaluation_k(monkeypatch, tmp_path):
    import chromadb
    import config
    import diagnose_gate
    import retrieve
    from unittest.mock import Mock

    path = tmp_path / "cosine"
    client = chromadb.PersistentClient(path=str(path))
    collection = client.create_collection("papers_1200", metadata={"hnsw:space": "cosine"})
    collection.add(ids=["one"], documents=["Evidence"], embeddings=[[1.0, 0.0]])
    monkeypatch.setattr(config, "DB_DIR", path)
    monkeypatch.setattr(diagnose_gate, "BASE_DIR", tmp_path)
    (tmp_path / "eval_questions.json").write_text(json.dumps({"questions": [
        {"id": "q1", "scope": "in_scope", "question": "positive"},
        {"id": "q2", "scope": "out_of_scope", "question": "negative"},
    ]}))
    query = Mock(return_value=[{"distance": 0.2, "paper_id": "paper", "page": 1}])
    monkeypatch.setattr(retrieve, "retrieve", query)

    rows, provenance = diagnose_gate.from_live(1200, 4)

    assert provenance["index_metric"] == "cosine"
    assert provenance["index_chunk_count"] == 1
    assert [r["query_k"] for r in rows] == [4, 1]
    assert [call.kwargs["k"] for call in query.call_args_list] == [4, 1]
