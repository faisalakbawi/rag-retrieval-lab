"""Run one deterministic retrieval config and print its metrics as JSON."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from retrievallab.harness import run_eval

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["tfidf", "bm25"], required=True)
    ap.add_argument("--chunk-size", type=int, default=None,
                    help="character window; omit to keep whole passages")
    ap.add_argument("--overlap", type=int, default=0)
    args = ap.parse_args()

    corpus = json.load(open(ROOT / "data" / "corpus.json"))
    questions = json.load(open(ROOT / "data" / "questions.json"))
    result = run_eval(corpus["passages"], questions, args.backend,
                      args.chunk_size, args.overlap)
    result.pop("_ranks")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
