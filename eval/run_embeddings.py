"""Optional: run the grid with a sentence-transformers bi-encoder (local only).

Not part of CI: it downloads a ~90MB model and takes a few minutes on CPU.
Results are merged into results/eval_results.json under backend
"emb:all-MiniLM-L6-v2".
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from retrievallab.chunking import chunk_passages
from retrievallab.harness import KS, run_eval
from retrievallab.metrics import mrr_at_k, ndcg_at_k, recall_at_k

ROOT = Path(__file__).resolve().parent.parent
MODEL = "all-MiniLM-L6-v2"


class EmbeddingRetriever:
    def __init__(self, model, doc_embeddings):
        self.model = model
        self.doc_embeddings = doc_embeddings

    def search(self, query: str, k: int) -> list[int]:
        import numpy as np

        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.doc_embeddings @ q
        return list(np.argsort(-scores)[:k])


def main() -> None:
    from sentence_transformers import SentenceTransformer

    corpus = json.load(open(ROOT / "data" / "corpus.json"))
    questions = json.load(open(ROOT / "data" / "questions.json"))
    model = SentenceTransformer(MODEL)
    grid = [(None, 0), (800, 160), (400, 80), (200, 0)]
    runs = []
    for size, overlap in grid:
        chunks = chunk_passages(corpus["passages"], size, overlap)
        emb = model.encode([c["text"] for c in chunks], normalize_embeddings=True,
                           batch_size=16, show_progress_bar=False)
        retr = EmbeddingRetriever(model, emb)
        r = run_eval(corpus["passages"], questions, f"emb:{MODEL}", size, overlap,
                     retriever=retr)
        r.pop("_ranks")
        runs.append(r)
        print(f"emb chunk={str(size):7s} r@1={r['recall@1']:.3f} "
              f"r@5={r['recall@5']:.3f} mrr={r['mrr@10']:.3f} ndcg={r['ndcg@10']:.3f}",
              flush=True)
    out = ROOT / "results" / "eval_results_embeddings.json"
    json.dump({"dataset": corpus["source"], "model": MODEL, "runs": runs},
              open(out, "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
