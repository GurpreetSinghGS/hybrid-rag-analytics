import argparse
import json
import sys
import time
import unicodedata
from collections import defaultdict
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


def find_rank(chunk_ids, chunk_map, expected_substring):
    target = normalize_for_eval(expected_substring)
    for rank, cid in enumerate(chunk_ids, start=1):
        if target in normalize_for_eval(chunk_map[cid]):
            return rank
    return None


def score_ranking(chunk_ids, chunk_map, expected_substring):
    rank = find_rank(chunk_ids, chunk_map, expected_substring)
    if rank is not None:
        return 1.0, 1.0 / rank
    return 0.0, 0.0


def main():
    parser = argparse.ArgumentParser(description="Benchmark hybrid retrieval pipeline")
    parser.add_argument(
        "--reranker",
        default="cross-encoder/ms-marco-MiniLM-L6-v2",
        help="Hugging Face cross-encoder model name",
    )
    parser.add_argument(
        "--cand-pool",
        type=int,
        default=10,
        help="Candidate pool depth per retriever and RRF before reranking",
    )
    args = parser.parse_args()
    cand_pool = max(3, args.cand_pool)

    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        test_set = json.load(f)

    if not test_set:
        print("Add questions to eval/test_questions.json first.")
        return

    chunks = load_and_chunk_pdf(str(PDF_PATH))
    chunk_map = {c["id"]: c["text"] for c in chunks}

    bm25_raw = BM25Retriever(chunks, normalize=False)
    bm25_norm = BM25Retriever(chunks, normalize=True)
    vec = VectorRetriever(chunks)

    print(f"Using reranker: {args.reranker} (cand_pool={cand_pool})")
    reranker = CrossEncoderReranker(model_name=args.reranker)

    methods = [
        "BM25 Only",
        "BM25 + Normalized Text",
        "Vector Only",
        "Hybrid (RRF)",
        "Hybrid + Reranker",
    ]
    totals = {
        m: {"hits": 0.0, "rr": 0.0, "latency_ms": 0.0, "misses": []} for m in methods
    }
    cat_stats = defaultdict(lambda: {"hits": 0, "total": 0})
    rrf_pool_hits = 0
    stage1_misses = 0
    stage2_misses = 0
    total_rerank_ms = 0.0

    for item in test_set:
        qid = item.get("id", "?")
        cat = item.get("category", "uncategorized")
        q = item["query"]
        exp = item["expected_substring"]

        t0 = time.perf_counter()
        raw_cands = bm25_raw.search(q, top_k=cand_pool)
        t_raw = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        norm_cands = bm25_norm.search(q, top_k=cand_pool)
        t_norm = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        vec_cands = vec.search(q, top_k=cand_pool)
        t_vec = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        rrf_cands = reciprocal_rank_fusion(
            [norm_cands, vec_cands], k=60, top_n=cand_pool
        )
        t_rrf = (time.perf_counter() - t0) * 1000

        norm_ids = [cid for cid, _ in norm_cands]
        vec_ids = [cid for cid, _ in vec_cands]
        rrf_ids = [cid for cid, _ in rrf_cands]

        t0 = time.perf_counter()
        reranked = reranker.rerank(q, rrf_ids, chunk_map, top_k=3)
        t_rerank = (time.perf_counter() - t0) * 1000
        total_rerank_ms += t_rerank

        rrf_rank = find_rank(rrf_ids, chunk_map, exp)
        if rrf_rank is not None:
            rrf_pool_hits += 1

        top3_map = {
            "BM25 Only": ([cid for cid, _ in raw_cands[:3]], t_raw),
            "BM25 + Normalized Text": (norm_ids[:3], t_norm),
            "Vector Only": (vec_ids[:3], t_vec),
            "Hybrid (RRF)": (rrf_ids[:3], t_norm + t_vec + t_rrf),
            "Hybrid + Reranker": (
                [cid for cid, _ in reranked],
                t_norm + t_vec + t_rrf + t_rerank,
            ),
        }

        cat_stats[cat]["total"] += 1
        for m, (ids, lat_ms) in top3_map.items():
            hit, rr = score_ranking(ids, chunk_map, exp)
            totals[m]["hits"] += hit
            totals[m]["rr"] += rr
            totals[m]["latency_ms"] += lat_ms

            if m == "Hybrid + Reranker":
                if hit == 1.0:
                    cat_stats[cat]["hits"] += 1
                else:
                    if rrf_rank is not None:
                        stage2_misses += 1
                        stage = f"Stage-2 miss (in RRF pool at #{rrf_rank})"
                    else:
                        stage1_misses += 1
                        norm_rank = find_rank(norm_ids, chunk_map, exp)
                        vec_rank = find_rank(vec_ids, chunk_map, exp)
                        seen = []
                        if norm_rank is not None:
                            seen.append(f"BM25-norm #{norm_rank}")
                        if vec_rank is not None:
                            seen.append(f"Vector #{vec_rank}")
                        if seen:
                            stage = f"Stage-1 miss (cut by RRF top-{cand_pool}; seen in {', '.join(seen)})"
                        else:
                            stage = f"Stage-1 miss (absent from top-{cand_pool} BM25-norm & Vector)"
                    totals[m]["misses"].append((qid, cat, stage, q, exp))
            elif hit == 0.0:
                totals[m]["misses"].append((qid, cat, "", q, exp))

    n = len(test_set)
    print(f"\nEvaluated on {n} queries ({len(chunks)} chunks, cand_pool={cand_pool}):")
    print(
        f"Reranker: {args.reranker} | Rerank-only latency: {total_rerank_ms / n:.1f} ms/q\n"
    )
    print("| Method | Recall@3 | MRR@3 | Avg Latency (ms/q) |")
    print("| :--- | :---: | :---: | :---: |")
    for m in methods:
        r3 = totals[m]["hits"] / n
        mrr = totals[m]["rr"] / n
        lat = totals[m]["latency_ms"] / n
        print(f"| {m} | {r3:.3f} | {mrr:.3f} | {lat:.1f} |")

    print(
        f"\nStage-1 Recall@{cand_pool} (RRF pool): {rrf_pool_hits}/{n} ({rrf_pool_hits / n:.3f}) "
        f"| Misses -> Stage-1: {stage1_misses}, Stage-2: {stage2_misses}"
    )

    print("\nCategory Breakdown (Hybrid + Reranker):")
    for cat in sorted(cat_stats):
        h = cat_stats[cat]["hits"]
        t = cat_stats[cat]["total"]
        print(f"- {cat}: {h}/{t} ({h / t:.1%})")

    print("\n--- Failure Cases (Hybrid + Reranker misses) ---")
    misses = totals["Hybrid + Reranker"]["misses"]
    if not misses:
        print("None!")
    for qid, cat, stage, q, exp in misses:
        print(f"- [id={qid} | {cat}] {stage}")
        print(f"  Query: {q}  |  Expected: '{exp}'")


if __name__ == "__main__":
    main()
