from retrievallab.bm25 import BM25Retriever

DOCS = [
    "the cat sat on the mat",
    "dogs chase cats in the park",
    "quantum entanglement enables teleportation of states",
]


def _scores(r, query):
    """Recompute raw BM25 scores for inspection in tests."""
    q = query.split()
    out = []
    for i in range(r.n_docs):
        s = 0.0
        for t in q:
            f = r.term_freqs[i].get(t, 0)
            if f == 0:
                continue
            denom = f + r.k1 * (1 - r.b + r.b * r.doc_len[i] / r.avgdl)
            s += r.idf.get(t, 0.0) * (f * (r.k1 + 1)) / denom
        out.append(s)
    return out


def test_obvious_query_wins():
    r = BM25Retriever(DOCS)
    assert r.search("quantum teleportation", 1) == [2]


def test_length_normalization():
    # Same term frequency: the short focused doc beats the long padded one.
    docs = ["cat dog bird fish", "cat " + "filler " * 100]
    r = BM25Retriever(docs)
    assert r.search("cat", 1) == [0]


def test_term_saturation_is_sublinear():
    # Doubling term frequency (same length) less than doubles the score.
    docs = ["cat dog", "cat cat bird fish", "unrelated words here now"]
    r = BM25Retriever(docs)
    s = _scores(r, "cat")
    assert s[1] > s[0]
    assert s[1] < 2 * s[0]


def test_unseen_terms_no_crash():
    r = BM25Retriever(DOCS)
    assert len(r.search("zzz qqq", 2)) == 2
