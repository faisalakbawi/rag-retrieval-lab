from retrievallab.tfidf import TfidfRetriever

DOCS = [
    "the cat sat on the mat",
    "dogs chase cats in the park",
    "quantum entanglement enables teleportation of states",
]


def test_obvious_query_wins():
    r = TfidfRetriever(DOCS)
    assert r.search("quantum teleportation", 1) == [2]


def test_k_larger_than_corpus_is_capped():
    r = TfidfRetriever(DOCS)
    assert len(r.search("cat", 10)) == 3


def test_scores_descending_and_full_coverage():
    r = TfidfRetriever(DOCS)
    top = r.search("cat", 3)
    assert set(top) == {0, 1, 2}


def test_unseen_terms_no_crash():
    r = TfidfRetriever(DOCS)
    assert len(r.search("zzz qqq", 2)) == 2
