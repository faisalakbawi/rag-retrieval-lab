"""Okapi BM25 retriever."""

import math
from collections import Counter

from .text import tokenize


class BM25Retriever:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(documents)
        self.doc_tokens = [tokenize(d) for d in documents]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / max(1, self.n_docs)
        df: Counter = Counter()
        self.term_freqs = []
        for toks in self.doc_tokens:
            counts = Counter(toks)
            self.term_freqs.append(counts)
            for t in counts:
                df[t] += 1
        # Robertson idf, floored at 0 to keep common terms non-negative
        self.idf = {
            t: max(0.0, math.log((self.n_docs - n + 0.5) / (n + 0.5) + 1.0))
            for t, n in df.items()
        }

    def search(self, query: str, k: int) -> list[int]:
        """Indices of the k highest-scoring documents (ties broken by index)."""
        q_terms = tokenize(query)
        scores = []
        for i in range(self.n_docs):
            tf = self.term_freqs[i]
            dl = self.doc_len[i]
            s = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / denom
            scores.append(s)
        order = sorted(range(self.n_docs), key=lambda i: (-scores[i], i))
        return order[:k]
