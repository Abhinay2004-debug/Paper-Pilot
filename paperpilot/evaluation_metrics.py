"""Pure retrieval metrics used by PaperPilot's benchmark."""


def relevance_labels(
    hits: list[dict], expected_paper_id: str, expected_keyword: str
) -> list[bool]:
    """Mark a hit relevant only when its paper and expected evidence match."""
    keyword = expected_keyword.casefold()

    return [
        hit.get("paper_id") == expected_paper_id
        and keyword in hit.get("text", "").casefold()
        for hit in hits
    ]


def precision_at_k(labels: list[bool], k: int) -> float:
    """Return the relevant fraction of the first k ranked results."""
    if k <= 0:
        raise ValueError("k must be positive")

    return sum(labels[:k]) / k


def hit_rate_at_k(labels: list[bool], k: int) -> float:
    """Return 1 when at least one relevant result appears in the first k."""
    if k <= 0:
        raise ValueError("k must be positive")

    return float(any(labels[:k]))


def reciprocal_rank(labels: list[bool]) -> float:
    """Return the inverse rank of the first relevant result, or zero."""
    for rank, relevant in enumerate(labels, start=1):
        if relevant:
            return 1.0 / rank

    return 0.0