import pytest

from retrievallab.chunking import chunk_passages, chunk_text


def test_short_text_single_chunk():
    assert chunk_text("hello", 10, 0) == ["hello"]


def test_exact_size_single_chunk():
    assert chunk_text("abcde", 5, 0) == ["abcde"]


def test_windows_and_stride():
    # size 4, overlap 1 -> stride 3: [0:4], [3:7], [6:10], [9:11]
    assert chunk_text("abcdefghijk", 4, 1) == ["abcd", "defg", "ghij", "jk"]


def test_no_overlap_covers_all():
    chunks = chunk_text("abcdefghij", 4, 0)
    assert "".join(chunks) == "abcdefghij"


def test_overlap_rejects_invalid():
    with pytest.raises(ValueError):
        chunk_text("abcdefgh", 4, 4)
    with pytest.raises(ValueError):
        chunk_text("abcdefgh", 4, 5)
    with pytest.raises(ValueError):
        chunk_text("abcdefgh", 0, 0)


def test_chunk_passages_whole():
    ps = [{"id": "p0", "text": "aaa"}, {"id": "p1", "text": "bbb"}]
    chunks = chunk_passages(ps, None, 0)
    assert [c["chunk_id"] for c in chunks] == ["p0c0", "p1c0"]
    assert all(chunks[i]["passage_id"] == ps[i]["id"] for i in range(2))


def test_chunk_passages_windowed_ids():
    ps = [{"id": "p0", "text": "abcdefghij"}]
    chunks = chunk_passages(ps, 4, 0)
    assert [c["chunk_id"] for c in chunks] == ["p0c0", "p0c1", "p0c2"]
    assert all(c["passage_id"] == "p0" for c in chunks)
