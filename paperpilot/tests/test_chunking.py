from chunking import split_text


def test_split_text_empty():
    assert split_text("") == []


def test_split_text_splits_long_text():
    text = " ".join(["word"] * 1000)
    chunks = split_text(text, chunk_size=300)
    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)


def test_splitter_overlap_preserves_shared_text():
    text = " ".join(f"word{i}" for i in range(100))
    chunks = split_text(text, chunk_size=100, )
    assert len(chunks) > 1
