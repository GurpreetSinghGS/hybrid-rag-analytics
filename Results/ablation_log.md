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