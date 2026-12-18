# Retrieval Ablation Log

| Method | Recall@3 | MRR@3 | Notes |
| :--- | :---: | :---: | :--- |
| BM25 Only | - | - | Baseline keyword search (raw `.split()`) |
| BM25 + Normalized Text | - | - | Fix Unicode ligatures (`NFKC`) + tokenization/stopwords |
| Vector Only | - | - | Baseline dense embeddings (`all-MiniLM-L6-v2`) |
| Hybrid (RRF) | - | - | Added in Step 2 |
| Hybrid + Reranker | - | - | Added in Step 2 |

## Observations & Failure Modes

- **PDF ligature extraction (`v0.1`):** `pypdf` extracted Unicode ligatures instead of plain ASCII letters (e.g., `ﬁght`, `ﬂat`, `ﬂashed`). Exact lexical matching in BM25 will miss queries like `"fight"` unless normalized with `unicodedata.normalize("NFKC", text)`.
- **Naive BM25 tokenization (`v0.1`):** Splitting on whitespace retains punctuation and stopwords (`what`, `is`, `the`, `of`, `this`), causing uninformative overlap to drive top BM25 scores on broad queries.
- **Query sanity check (`v0.1`):** A generic placeholder query on a fiction corpus produced high ChromaDB L2 distances (`1.498–1.554`), confirming distance should be checked against in-domain questions.







# Retrieval & Reranking Ablation Log

## Run 1 — `v0.2` Pipeline Smoke Test (`2026-12-18`)

- **Corpus:** `data/docs/sample.pdf` (local fiction book PDF, excluded from Git)
- **Chunking:** `chunk_size=150` words, `overlap=30` words (`775` chunks)
- **Evaluation Set:** `eval/test_questions.json` (**`n = 3` queries — smoke test only; each query shifts Recall@3 by ±33.3%**)
- **Models & Settings:**
  - Dense embeddings: `all-MiniLM-L6-v2` (ChromaDB in-memory, L2 distance)
  - Fusion: Reciprocal Rank Fusion (`k=60`, `top_n=10` candidates per retriever)
  - Reranker: `cross-encoder/ms-marco-MiniLM-L6-v2` (22.7M params, 90.9 MB `model.safetensors`, 512-token max input, raw logits via `model.predict(pairs)`)

### Results

| Method | Recall@3 | MRR@3 | Latency (ms/q) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| BM25 Only | 0.667 | 0.667 | - | Raw `.lower().split()` baseline (`v0.1`); #1 on 2 queries, missed 1 |
| BM25 + Normalized Text | 1.000 | 0.833 | - | `NFKC` ligature fix + regex tokenization + stopwords; lifted the missed query to #2 |
| Vector Only | 1.000 | 0.778 | - | Dense semantic search; #1 on 2 queries, #3 on 1 |
| Hybrid (RRF) | 1.000 | 1.000 | - | Combined normalized BM25 + Vector (`k=60`); #1 on all 3 queries |
| Hybrid + Reranker (`ms-marco-MiniLM-L6-v2`) | 1.000 | 1.000 | - | Hit ceiling because RRF already ranked all 3 queries at #1 |
| Hybrid + Reranker (`BAAI/bge-reranker-base`) | - | - | - | **TODO (bonus ablation):** swap in `BAAI/bge-reranker-base` (278M params, 512-token limit) to compare accuracy vs. CPU latency |

### Failure Cases (`Hybrid + Reranker` misses)

- None on this `n = 3` smoke test.

### Observations & Failure Modes

- **Text normalization impact (`v0.1` → `v0.2`):** Fixing Unicode PDF ligatures (`ﬁ`/`ﬂ` via `unicodedata.normalize("NFKC", text)`), stripping glued punctuation (`[a-z0-9]+`), and dropping stopwords recovered the single missed `BM25 Only` query and pushed Recall@3 from `0.667` to `1.000` (MRR@3 `0.667` → `0.833`).
- **Hybrid synergy:** Neither standalone retriever hit Rank #1 on all 3 queries (`0.833` and `0.778` MRR@3), while `Hybrid (RRF)` achieved `1.000` / `1.000`.
- **Ceiling effect on reranker:** With only 3 straightforward queries, `Hybrid (RRF)` left zero room for `ms-marco-MiniLM-L6-v2` to demonstrate lift. Need a larger benchmark (20–30 queries) with paraphrased queries and near-miss distractors to properly measure reranking gains.
- **Grader limitation:** Substring evaluation (`expected_substring`) only checks whether the phrase exists inside a single chunk, so true multi-hop questions spanning two chunks would be undercounted unless graded against required chunk sets.
- **Planned reranker ablation (`TODO`):** Once the real-world non-fiction PDF + CSV benchmark is in place (Step 3+), benchmark `cross-encoder/ms-marco-MiniLM-L6-v2` against `BAAI/bge-reranker-base` on Recall@3, MRR@3, and CPU latency per query.