"""CI quality gates: recompute the BM25 whole-passage config and assert floors.

The pipeline is deterministic, so these floors sit just below the measured
values (recall@1 0.842, recall@5 0.950, mrr@10 0.890). A regression in
tokenization, scoring, or metrics fails the build.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from retrievallab.harness import run_eval

ROOT = Path(__file__).resolve().parent.parent
FLOORS = {"recall@1": 0.80, "recall@5": 0.90, "mrr@10": 0.85}


def main() -> None:
    corpus = json.load(open(ROOT / "data" / "corpus.json"))
    questions = json.load(open(ROOT / "data" / "questions.json"))
    r = run_eval(corpus["passages"], questions, "bm25", None, 0)
    failures = [
        f"{m}={r[m]:.3f} below floor {floor}"
        for m, floor in FLOORS.items()
        if r[m] < floor
    ]
    for m in FLOORS:
        print(f"{m}: {r[m]:.4f} (floor {FLOORS[m]})")
    if failures:
        print("GATE FAILURES:", "; ".join(failures), file=sys.stderr)
        sys.exit(1)
    print("all gates passed")


if __name__ == "__main__":
    main()
