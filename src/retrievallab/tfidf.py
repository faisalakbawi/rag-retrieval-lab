"""TF-IDF retriever with sklearn-style smoothed idf and cosine scoring."""

import math
from collections import Counter

from .text import tokenize


class TfidfRetriever:
    def __init__(self, documents: list[str]):
        self.n_docs = len(documents)
        self.doc_tokens = [tokenize(d) for d in documents]
        df: Counter = Counter()
        for toks in self.doc_tokens:
            for t in set(toks):
                df[t] += 1
        self.idf = {t: math.log((1 + self.n_docs) / (1 + n)) + 1.0 for t, n in df.items()}
        self.doc_vectors = [self._vectorize(toks) for toks in self.doc_tokens]

    def _vectorize(self, toks: list[str]) -> dict[str, float]:
        counts = Counter(toks)
        vec = {t: c * self.idf.get(t, 0.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int) -> list[int]:
        """Indices of the k highest-scoring documents (ties broken by index)."""
        qv = self._vectorize(tokenize(query))
        scores = []
        for i, dv in enumerate(self.doc_vectors):
            s = sum(w * dv.get(t, 0.0) for t, w in qv.items())
            scores.append(s)
        order = sorted(range(self.n_docs), key=lambda i: (-scores[i], i))
        return order[:k]
