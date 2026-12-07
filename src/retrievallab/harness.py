"""Run a retrieval config over the question set and compute metrics."""

from .bm25 import BM25Retriever
from .chunking import chunk_passages
from .metrics import mrr_at_k, ndcg_at_k, recall_at_k
from .tfidf import TfidfRetriever

KS = (1, 5, 10)


def build_retriever(backend: str, docs: list[str]):
    if backend == "tfidf":
        return TfidfRetriever(docs)
    if backend == "bm25":
        return BM25Retriever(docs)
    raise ValueError(f"unknown deterministic backend: {backend}")


def run_eval(
    passages: list[dict],
    questions: list[dict],
    backend: str,
    chunk_size: int | None,
    overlap: int,
    retriever=None,
) -> dict:
    """Chunk, index, rank every question, and aggregate metrics.

    Pass a prebuilt `retriever` to plug in a non-deterministic backend (e.g.
    embeddings); it must expose search(query, k) -> list of chunk indices.
    """
    chunks = chunk_passages(passages, chunk_size, overlap)
    docs = [c["text"] for c in chunks]
    if retriever is None:
        retriever = build_retriever(backend, docs)

    ranks: list[int | None] = []
    for q in questions:
        top = retriever.search(q["question"], max(KS))
        seen: dict[str, int] = {}
        for pos, idx in enumerate(top, start=1):
            pid = chunks[idx]["passage_id"]
            if pid not in seen:
                seen[pid] = pos
        ranks.append(seen.get(q["gold_passage_id"]))

    result = {
        "backend": backend,
        "chunk_size": chunk_size if chunk_size is not None else "passage",
        "overlap": overlap,
        "n_chunks": len(chunks),
        "n_questions": len(questions),
    }
    for k in KS:
        result[f"recall@{k}"] = round(recall_at_k(ranks, k), 4)
    result["mrr@10"] = round(mrr_at_k(ranks, 10), 4)
    result["ndcg@10"] = round(ndcg_at_k(ranks, 10), 4)
    result["_ranks"] = ranks
    return result
