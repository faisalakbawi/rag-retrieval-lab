"""Run the full deterministic grid (tfidf x bm25 over chunk configs) into results/."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from retrievallab.harness import run_eval

ROOT = Path(__file__).resolve().parent.parent
GRID = [
    (None, 0),
    (800, 160),
    (400, 80),
    (200, 0),
]


def main() -> None:
    corpus = json.load(open(ROOT / "data" / "corpus.json"))
    questions = json.load(open(ROOT / "data" / "questions.json"))
    runs = []
    for backend in ("tfidf", "bm25"):
        for size, overlap in GRID:
            r = run_eval(corpus["passages"], questions, backend, size, overlap)
            r.pop("_ranks")
            runs.append(r)
            print(f"{backend:5s} chunk={str(size):7s} overlap={overlap:3d} "
                  f"r@1={r['recall@1']:.3f} r@5={r['recall@5']:.3f} "
                  f"mrr={r['mrr@10']:.3f} ndcg={r['ndcg@10']:.3f}")
    out = ROOT / "results" / "eval_results.json"
    out.parent.mkdir(exist_ok=True)
    json.dump({"dataset": corpus["source"], "runs": runs}, open(out, "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
