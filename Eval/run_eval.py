import json
import sys
import unicodedata
from pathlib import Path

# Allow running directly from project root as: python eval/run_eval.py
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from Src.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    VectorRetriever,
    load_and_chunk_pdf,
    reciprocal_rank_fusion,
)

PDF_PATH = ROOT_DIR / "data" / "docs" / "sample.pdf"
EVAL_PATH = ROOT_DIR / "eval" / "test_questions.json"


def normalize_for_eval(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def score_ranking(chunk_ids, chunk_map, expected_substring):
    target = normalize_for_eval(expected_substring)
    for rank, cid in enumerate(chunk_ids, start=1):
        if target in normalize_for_eval(chunk_map[cid]):
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def main():
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        test_set = json.load(f)

    if not test_set:
        print("Add 10-15 questions to eval/test_questions.json first.")
        return

    chunks = load_and_chunk_pdf(str(PDF_PATH))
    chunk_map = {c["id"]: c["text"] for c in chunks}

    bm25_raw = BM25Retriever(chunks, normalize=False)
    bm25_norm = BM25Retriever(chunks, normalize=True)
    vec = VectorRetriever(chunks)
    reranker = CrossEncoderReranker()

    methods = [
        "BM25 Only",
        "BM25 + Normalized Text",
        "Vector Only",
        "Hybrid (RRF)",
        "Hybrid + Reranker",
    ]
    totals = {m: {"hits": 0.0, "rr": 0.0, "misses": []} for m in methods}

    for item in test_set:
        q = item["query"]
        exp = item["expected_substring"]

        raw_cands = bm25_raw.search(q, top_k=10)
        norm_cands = bm25_norm.search(q, top_k=10)
        vec_cands = vec.search(q, top_k=10)

        rrf_cands = reciprocal_rank_fusion([norm_cands, vec_cands], k=60, top_n=10)
        reranked = reranker.rerank(q, [cid for cid, _ in rrf_cands], chunk_map, top_k=3)

        top3_map = {
            "BM25 Only": [cid for cid, _ in raw_cands[:3]],
            "BM25 + Normalized Text": [cid for cid, _ in norm_cands[:3]],
            "Vector Only": [cid for cid, _ in vec_cands[:3]],
            "Hybrid (RRF)": [cid for cid, _ in rrf_cands[:3]],
            "Hybrid + Reranker": [cid for cid, _ in reranked],
        }

        for m, ids in top3_map.items():
            hit, rr = score_ranking(ids, chunk_map, exp)
            totals[m]["hits"] += hit
            totals[m]["rr"] += rr
            if hit == 0.0:
                totals[m]["misses"].append((q, exp))

    n = len(test_set)
    print(f"\nEvaluated on {n} queries ({len(chunks)} chunks):\n")
    print("| Method | Recall@3 | MRR@3 |")
    print("| :--- | :---: | :---: |")
    for m in methods:
        r3 = totals[m]["hits"] / n
        mrr = totals[m]["rr"] / n
        print(f"| {m} | {r3:.3f} | {mrr:.3f} |")

    print("\n--- Failure Cases (Hybrid + Reranker misses) ---")
    misses = totals["Hybrid + Reranker"]["misses"]
    if not misses:
        print("None! Add harder paraphrased or multi-hop questions.")
    for q, exp in misses:
        print(f"- Query: {q}  |  Expected: '{exp}'")


if __name__ == "__main__":
    main()
