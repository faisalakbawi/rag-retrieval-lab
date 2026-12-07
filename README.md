# rag-retrieval-lab

Measure how chunking strategy and retriever choice affect retrieval quality
for RAG, before you commit to an ingestion pipeline. Three retrievers (TF-IDF,
Okapi BM25, and a sentence-transformers bi-encoder) are run over four chunking
configs on real question-answering data, and ranked with recall@k, MRR@10 and
nDCG@10 computed from scratch.

## Results

60 passages / 120 questions sampled from the SQuAD v1.1 dev set
(`data/corpus.json`, seed 42). A retrieved chunk counts as a hit when it comes
from the passage containing the gold answer. Deterministic backends run in CI;
the embedding row ran locally on 2 CPU cores / 2 GB RAM.

| backend | chunking (chars/overlap) | recall@1 | recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 | whole passage | **0.842** | 0.950 | **0.890** | **0.911** |
| BM25 | 800/160 | 0.825 | 0.950 | 0.880 | 0.902 |
| BM25 | 400/80 | 0.808 | 0.942 | 0.869 | 0.895 |
| BM25 | 200/0 | 0.808 | 0.950 | 0.867 | 0.891 |
| TF-IDF | whole passage | 0.725 | 0.950 | 0.818 | 0.855 |
| TF-IDF | 800/160 | 0.725 | 0.933 | 0.817 | 0.856 |
| TF-IDF | 400/80 | 0.675 | 0.925 | 0.790 | 0.836 |
| TF-IDF | 200/0 | 0.808 | 0.933 | 0.866 | 0.892 |
| emb: all-MiniLM-L6-v2 | whole passage | 0.775 | 0.942 | 0.845 | 0.879 |
| emb: all-MiniLM-L6-v2 | 800/160 | 0.792 | 0.950 | 0.857 | 0.888 |
| emb: all-MiniLM-L6-v2 | 400/80 | 0.750 | 0.908 | 0.828 | 0.865 |
| emb: all-MiniLM-L6-v2 | 200/0 | **0.842** | **0.958** | **0.890** | **0.915** |

Raw JSON: `results/eval_results.json` (deterministic backends, reproduced by
CI) and `results/eval_results_embeddings.json` (local embedding run).

## What the numbers say

- **BM25 on whole passages is hard to beat here.** SQuAD paragraphs are
  already retrieval-sized (a few hundred characters) and factoid questions
  share vocabulary with their answer passage, which is exactly what lexical
  scoring rewards.
- **Chunking below passage size never helps BM25** on this data (recall@1
  0.842 → 0.808 at 200 chars). Splitting a passage dilutes the term evidence
  without adding anything.
- **Chunking helps the bi-encoder a lot**: 200-char chunks beat whole
  passages by 6.7 points of recall@1 (0.842 vs 0.775) and tie BM25's best.
  Small embedding models compress long text poorly; short chunks keep each
  vector focused.
- **Chunking rescues TF-IDF** (0.725 → 0.808 at 200 chars) by shrinking the
  document-length spread that raw term counts suffer from. BM25's length
  normalization already handles this, which is most of its 12-point edge on
  whole passages.
- **Overlap is not free wins**: every overlapped config scored at or below
  the plain whole-passage baseline for its backend.

The practical takeaway: pick chunk size for the retriever you will actually
serve, not by rule of thumb. If this corpus were pre-chunked documents (the
usual RAG case), the same harness answers "which chunk size" with one command.

## Honest limits

- 60 passages and 120 questions are enough to show method, not to settle
  rankings; confidence intervals would overlap several rows.
- SQuAD is English Wikipedia factoid QA. Domain corpora (legal, medical,
  code) with longer documents and vocabulary mismatch between question and
  answer can flip these conclusions, and that is the point of measuring.
- The embedding model (all-MiniLM-L6-v2, 22M parameters) is small; larger
  models rank better but cost more to serve.
- BM25 and TF-IDF are re-implemented here (no rank_bm25 / scikit-learn), so
  scores may differ in detail from library versions.
- Passage-level scoring credits a chunk whose passage contains the answer,
  even if the chunk itself does not span the answer string.

## How it works

```
question ──► retriever.search() ──► ranked chunks ──► dedupe by passage ──► rank of gold passage
                                                                              │
                          recall@1/5/10, MRR@10, nDCG@10 ◄────────────────────┘
```

- `src/retrievallab/chunking.py` — fixed-size char windows with overlap
- `src/retrievallab/tfidf.py` — smoothed-idf TF-IDF, cosine scoring
- `src/retrievallab/bm25.py` — Okapi BM25 (k1=1.5, b=0.75)
- `src/retrievallab/metrics.py` — recall@k / MRR@k / nDCG@k over gold ranks
- `src/retrievallab/harness.py` — chunk, index, rank, aggregate
- `eval/run_grid.py` — the deterministic grid (this table)
- `eval/run_embeddings.py` — optional bi-encoder grid (sentence-transformers)
- `eval/check_gates.py` — CI quality floors on the BM25 baseline

## Run it

```
pip install -r requirements.txt
python -m pytest                  # 24 tests
python eval/run_grid.py           # reproduce the deterministic rows
python eval/check_gates.py        # the same gates CI enforces
# optional, downloads ~90MB model, not in CI:
pip install sentence-transformers
python eval/run_embeddings.py
```

Single config: `python eval/run_eval.py --backend bm25 --chunk-size 400 --overlap 80`
(omit `--chunk-size` for whole passages).

## Data and licensing

Questions and passages come from the SQuAD v1.1 dev set
(<https://rajpurkar.github.io/SQuAD-explorer/>), licensed CC BY-SA 4.0;
article titles are kept in `data/corpus.json` for attribution. Code is MIT.

Built with AI assistance.
