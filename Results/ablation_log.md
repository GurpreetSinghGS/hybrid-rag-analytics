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







## Run 2 — `v0.2` 30-Query Benchmark (`2026-12-19`)

- **Corpus:** `data/docs/sample.pdf` (`775` chunks, `chunk_size=150` words, `overlap=30` words)
- **Evaluation Set:** `eval/test_questions.json` (`n = 30`; 6 each across `ligature`, `exact_entity`, `paraphrase`, `hard_negative`, `multi_detail`; ±0.033 Recall@3 per query)
- **Hardware:** CPU inference

### Stage-1 Baselines (Single-Pass, `cand_pool=10`, `MiniLM` run)

| Method | Recall@3 | MRR@3 | Avg Latency (ms/q) |
| :--- | :---: | :---: | :---: |
| BM25 Only | 0.500 | 0.467 | 7.8 |
| BM25 + Normalized Text | 0.533 | 0.472 | 6.0 |
| Vector Only (`all-MiniLM-L6-v2`) | 0.433 | 0.306 | 38.9 |
| Hybrid (RRF, `k=60`) | 0.533 | 0.500 | 44.9 |

*(Note: RRF MRR@3 flickers between `0.500` and `0.494` across runs because `id=29` swaps between rank `#2` and `#3`—an exact $1/180 \approx 0.0056$ delta.)*

### Stage-2 Reranker & Pool Ablation

| Reranker Model | `cand_pool` | Recall@3 | MRR@3 | Rerank (ms/q) | Total (ms/q) | Stage-1 Pool | Misses (S1 / S2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | 10 | 0.667 | 0.594 | 1572.4 | 1617.3 | 21/30 (0.700) | 9 / 1 |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | 20 | **0.700** | 0.606 | 2380.1 | 2419.9 | **22/30 (0.733)** | **8 / 1** |
| `BAAI/bge-reranker-base` | 10 | **0.700** | **0.683** | 9342.5 | 9396.3 | 21/30 (0.700) | 9 / **0** |

### Key Takeaways

- **Recall vs. Latency:** Expanding `cand_pool` from 10 to 20 with `MiniLM` rescued `id=19` (cutting Stage-1 misses from 9 → 8, lifting `hard_negative` from `3/6` → `4/6`) and matched `bge-reranker-base`'s `0.700` Recall@3 at **3.9× lower total latency** (`2419.9` vs. `9396.3 ms/q`).
- **Precision vs. Latency:** `bge-reranker-base` eliminated the lone Stage-2 miss (`id=29`) and jumped MRR@3 by `+0.089` over `MiniLM (cand_pool=10)` (20/21 hits at Rank `#1`), at **5.9× slower reranking** on CPU.
- **Bottleneck Diagnosed:** 8–9 of the remaining misses are Stage-1 recall limits caused by (1) RRF `top_n` truncating single-retriever hits (`id=16` Vector `#17`, `id=22` BM25-norm `#16`), (2) negation/distractor traps in `hard_negative` queries, (3) first-person POV chunks lacking entity headers, and (4) lexical paraphrase gaps on `all-MiniLM-L6-v2`.
- **Selected CPU Default:** `ms-marco-MiniLM-L6-v2` with `cand_pool=20` (switching to `bge-reranker-base` only offline or on GPU).