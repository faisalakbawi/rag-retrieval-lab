"""Fixed-size character chunking with overlap."""


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into character windows of `size` advanced by `size - overlap`.

    Returns [text] when the text fits in one window. Raises ValueError when
    overlap >= size (the window would never advance).
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and < size")
    if len(text) <= size:
        return [text]
    stride = size - overlap
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += stride
    return chunks


def chunk_passages(passages: list[dict], size: int | None, overlap: int) -> list[dict]:
    """Chunk every passage. size=None keeps each passage whole.

    Each chunk: {'chunk_id', 'passage_id', 'text'}.
    """
    chunks = []
    for p in passages:
        pieces = [p["text"]] if size is None else chunk_text(p["text"], size, overlap)
        for i, piece in enumerate(pieces):
            chunks.append(
                {"chunk_id": f"{p['id']}c{i}", "passage_id": p["id"], "text": piece}
            )
    return chunks
