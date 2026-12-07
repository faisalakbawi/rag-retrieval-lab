from retrievallab.harness import build_retriever, run_eval

PASSAGES = [
    {"id": "p0", "text": "The Eiffel Tower is a wrought-iron lattice tower in Paris."},
    {"id": "p1", "text": "Photosynthesis converts sunlight into chemical energy in plants."},
    {"id": "p2", "text": "The Danube flows through ten countries, more than any other river."},
]
QUESTIONS = [
    {"id": "q0", "question": "Where is the Eiffel Tower?", "gold_passage_id": "p0"},
    {"id": "q1", "question": "What does photosynthesis convert?", "gold_passage_id": "p1"},
    {"id": "q2", "question": "How many countries does the Danube flow through?",
     "gold_passage_id": "p2"},
]


def test_end_to_end_perfect_ranks():
    r = run_eval(PASSAGES, QUESTIONS, "bm25", None, 0)
    assert r["recall@1"] == 1.0
    assert r["mrr@10"] == 1.0
    assert r["n_chunks"] == 3
    assert r["_ranks"] == [1, 1, 1]


def test_chunking_increases_chunk_count():
    r = run_eval(PASSAGES, QUESTIONS, "tfidf", 20, 5)
    assert r["n_chunks"] > len(PASSAGES)


def test_unknown_backend_rejected():
    try:
        build_retriever("nope", ["x"])
    except ValueError:
        return
    raise AssertionError("expected ValueError")
