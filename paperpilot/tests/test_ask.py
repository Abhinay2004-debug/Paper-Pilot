from unittest.mock import Mock

import pytest

import ask
from retrieve import IndexNotFoundError


def test_missing_index_propagates_without_calling_llm(monkeypatch):
    error = IndexNotFoundError("Run ingestion first")
    retrieve_mock = Mock(side_effect=error)
    generate_mock = Mock()
    monkeypatch.setattr(ask, "retrieve", retrieve_mock)
    monkeypatch.setattr(ask, "generate", generate_mock)

    with pytest.raises(IndexNotFoundError, match="Run ingestion first"):
        ask.answer("What is RAG?", chunk_size=800)

    retrieve_mock.assert_called_once_with(
        "What is RAG?", k=ask.config.TOP_K, chunk_size=800, neighbour_radius=0
    )
    generate_mock.assert_not_called()


@pytest.mark.parametrize("distance, should_refuse", [
    (0.0, False),
    (0.619, False),
    (0.62, False),
    (0.621, True),
    (1.0, True),
])
def test_distance_gate_boundary(monkeypatch, distance, should_refuse):
    monkeypatch.setattr(ask.config, "MAX_DISTANCE", 0.62)
    hit = {"distance": distance, "title": "Paper", "page": 1, "text": "Evidence"}
    monkeypatch.setattr(ask, "retrieve", Mock(return_value=[hit]))
    generator = Mock(return_value="Generated answer")
    monkeypatch.setattr(ask, "generate", generator)

    result = ask.answer("A question", chunk_size=1200)

    assert result["hits"] == [hit]
    if should_refuse:
        assert result["answer"] == ask.NOT_FOUND
        generator.assert_not_called()
    else:
        assert result["answer"] == "Generated answer"
        generator.assert_called_once()


def test_no_hits_refuses_without_generation(monkeypatch):
    monkeypatch.setattr(ask, "retrieve", Mock(return_value=[]))
    generator = Mock()
    monkeypatch.setattr(ask, "generate", generator)
    assert ask.answer("A question", chunk_size=1200)["answer"] == ask.NOT_FOUND
    generator.assert_not_called()


@pytest.mark.parametrize("version", sorted(ask.SYSTEM_PROMPTS))
def test_versioned_prompt_preserves_sources_and_separates_chat_roles(version):
    hits = [{"title": "A paper", "page": 3, "text": "Source evidence."}]
    messages = ask.build_messages("The user's question", hits, prompt_version=version)
    assert messages[0].type == "system"
    assert messages[0].content == ask.SYSTEM_PROMPTS[version]
    assert messages[1].type == "human"
    assert "[A paper, p.3]\nSource evidence." in messages[1].content
    assert "The user's question" in messages[1].content


def test_evidence_prompt_requires_sufficiency_and_allows_qualified_partial_answers():
    assert ask.DEFAULT_PROMPT_VERSION == "evidence_v2"
    assert "Topic overlap alone is not sufficient evidence" in ask.EVIDENCE_SYSTEM
    assert "Do not present a partial answer as complete" in ask.EVIDENCE_SYSTEM
    assert "correct the premise" in ask.EVIDENCE_SYSTEM
    assert "none of the excerpts contain information relevant" not in ask.EVIDENCE_SYSTEM
    assert "none of the excerpts contain information relevant" in ask.LEGACY_SYSTEM


def test_v3_prompt_adds_direct_definition_clarification_without_relaxing_sufficiency():
    """evidence_v3 is evidence_v2 plus exactly two edits; it must not loosen the gate."""
    assert ask.DEFAULT_PROMPT_VERSION == "evidence_v2"
    v3, v2 = ask.EVIDENCE_V3_SYSTEM, ask.EVIDENCE_SYSTEM
    # The two intended additions.
    assert "First identify what the excerpts actually state, then decide." in v3
    assert "that IS sufficient; answer and cite it directly" in v3
    assert "that IS sufficient" not in v2
    assert "First identify what the excerpts actually state" not in v2
    # Sufficiency, anti-invention, premise-correction and partial-answer rules survive.
    assert "Topic overlap alone is not sufficient evidence" in v3
    assert "Do not invent missing" in v3
    assert "correct the premise" in v3
    assert "Do not present a partial answer as complete" in v3
    assert "do not fill gaps using outside knowledge" in v3
    # Removing the two insertions must reproduce v2 byte-for-byte: no hidden drift.
    stripped = (
        v3.replace("First identify what the excerpts actually state, then decide. ", "")
        .replace(
            "Topic overlap alone is not sufficient evidence — but if an excerpt directly "
            "defines, describes, or names the requested mechanism, dataset, or result, "
            "that IS sufficient; answer and cite it directly. ",
            "Topic overlap alone is not sufficient evidence. ",
        )
    )
    assert stripped == v2


def test_all_prompt_versions_share_one_gate_and_one_refusal_string():
    """A prompt change must never move the refusal sentinel or the distance gate."""
    assert ask.NOT_FOUND == "I couldn't find this in the documents."
    for system in ask.SYSTEM_PROMPTS.values():
        assert ask.NOT_FOUND.strip(".") in system
    assert ask.config.MAX_DISTANCE == 0.62


def test_gate_refusal_metadata_is_not_a_generator_refusal(monkeypatch):
    monkeypatch.setattr(ask, "retrieve", Mock(return_value=[]))
    generator = Mock()
    monkeypatch.setattr(ask, "generate", generator)
    result = ask.answer("Question", 1200)
    assert result["gate_refused"] is True
    assert result["exact_refusal"] is True
    assert result["generator_exact_refusal"] is False
    assert result["generation_called"] is False
    generator.assert_not_called()


@pytest.mark.parametrize("version", sorted(ask.SYSTEM_PROMPTS))
def test_generator_refusal_metadata_and_prompt_selection(monkeypatch, version):
    hit = {"title": "Paper", "page": 1, "text": "Evidence", "distance": 0.2}
    monkeypatch.setattr(ask, "retrieve", Mock(return_value=[hit]))
    generator = Mock(return_value=ask.NOT_FOUND)
    monkeypatch.setattr(ask, "generate", generator)
    result = ask.answer("Question", 1200, prompt_version=version)
    assert result["gate_refused"] is False
    assert result["generator_exact_refusal"] is True
    assert result["generation_called"] is True
    assert generator.call_args.args[0][0].content == ask.SYSTEM_PROMPTS[version]


def test_partial_answer_is_not_automatically_scored_correct_or_refusal(monkeypatch):
    hit = {"title": "Paper", "page": 1, "text": "Evidence", "distance": 0.2}
    monkeypatch.setattr(ask, "retrieve", Mock(return_value=[hit]))
    monkeypatch.setattr(ask, "generate", Mock(return_value="The dataset is X; tokenization is not established."))
    result = ask.answer("Question", 1200)
    assert result["exact_refusal"] is False
    assert "correct" not in result
    assert "manual_judgment" not in result


def test_invalid_prompt_fails_before_retrieval(monkeypatch):
    query = Mock()
    monkeypatch.setattr(ask, "retrieve", query)
    with pytest.raises(ValueError, match="Unknown prompt"):
        ask.answer("Question", 1200, prompt_version="typo")
    query.assert_not_called()


def test_generation_temperature_is_pinned_for_reproducibility():
    """A stochastic default makes single-generation pilots unreplicable."""
    assert ask.config.DEFAULT_TEMPERATURE == 0.0
    import llm
    source = (ask.config.BASE_DIR / "llm.py").read_text()
    assert "temperature=config.DEFAULT_TEMPERATURE" in source
    # Every run record must name the sampling setting it used.
    eval_source = (ask.config.BASE_DIR / "evaluate_answers.py").read_text()
    assert '"temperature": config.DEFAULT_TEMPERATURE' in eval_source
