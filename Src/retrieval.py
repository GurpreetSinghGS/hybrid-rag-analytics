import re
import unicodedata

import chromadb
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

# Lightweight built-in stopword list (no NLTK download required)
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
}


# Normalize PDF ligatures (e.g., "ﬁght" -> "fight"), strip punctuation, drop stopwords
def tokenize_normalized(text: str):
    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens = re.findall(r"[a-z0-9]+", normalized)
    return [t for t in tokens if t not in STOPWORDS]


# 1. Load & chunk PDF with stable chunk IDs (keeps raw text for honest v0.1 baseline)
def load_and_chunk_pdf(pdf_path: str, chunk_size: int = 150, overlap: int = 30):
    reader = PdfReader(pdf_path)
    text = " ".join(page.extract_text() or "" for page in reader.pages)
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for idx, i in enumerate(range(0, len(words), step)):
        chunk_text = " ".join(words[i : i + chunk_size]).strip()
        if chunk_text:
            chunks.append({"id": f"chunk_{idx}", "text": chunk_text})
    return chunks


# 2. Keyword Retriever: BM25 (normalize=False matches v0.1 baseline)
class BM25Retriever:
    def __init__(self, chunks, normalize: bool = False):
        self.chunks = chunks
        self.normalize = normalize
        self.tokenized = [
            tokenize_normalized(c["text"]) if normalize else c["text"].lower().split()
            for c in chunks
        ]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query: str, top_k: int = 10):
        q_tokens = (
            tokenize_normalized(query) if self.normalize else query.lower().split()
        )
        scores = self.bm25.get_scores(q_tokens)
        k = min(top_k, len(self.chunks))
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i]["id"], float(scores[i])) for i in top_idx]


# 3. Semantic Retriever: Dense Embeddings + ChromaDB (lower L2 distance = closer)
class VectorRetriever:
    def __init__(
        self,
        chunks,
        model_name: str = "all-MiniLM-L6-v2",
        collection_name: str = "docs_v2",
    ):
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.Client()  # In-memory
        self.collection = self.client.get_or_create_collection(name=collection_name)

        if self.collection.count() == 0:
            texts = [c["text"] for c in chunks]
            embeddings = self.model.encode(texts).tolist()
            self.collection.add(
                documents=texts,
                embeddings=embeddings,
                ids=[c["id"] for c in chunks],
            )

    def search(self, query: str, top_k: int = 10):
        k = min(top_k, self.collection.count())
        q_emb = self.model.encode([query]).tolist()
        results = self.collection.query(query_embeddings=q_emb, n_results=k)
        return list(zip(results["ids"][0], results["distances"][0]))


# 4. Reciprocal Rank Fusion (RRF)
def reciprocal_rank_fusion(ranked_lists, k: int = 60, top_n: int = 10):
    rrf_scores = {}
    for results in ranked_lists:
        for rank, (chunk_id, _) in enumerate(results, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_items[:top_n]


# 5. Cross-Encoder Reranker (raw logits: higher = more relevant)
class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidate_ids, chunk_map, top_k: int = 3):
        if not candidate_ids:
            return []
        pairs = [(query, chunk_map[cid]) for cid in candidate_ids]
        scores = self.model.predict(pairs)
        ranked = sorted(
            zip(candidate_ids, [float(s) for s in scores]),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]


if __name__ == "__main__":
    chunks = load_and_chunk_pdf("data/docs/sample.pdf")
    if not chunks:
        print("No text extracted. Check data/docs/sample.pdf.")
        raise SystemExit(1)

    chunk_map = {c["id"]: c["text"] for c in chunks}
    print(f"Loaded {len(chunks)} chunks.\n")

    bm25_norm = BM25Retriever(chunks, normalize=True)
    vec = VectorRetriever(chunks)
    reranker = CrossEncoderReranker()

    query = "Where was the stash of papers hidden?"

    bm25_res = bm25_norm.search(query, top_k=10)
    vec_res = vec.search(query, top_k=10)
    rrf_res = reciprocal_rank_fusion([bm25_res, vec_res], k=60, top_n=10)
    reranked_res = reranker.rerank(
        query, [cid for cid, _ in rrf_res], chunk_map, top_k=3
    )

    print("--- Hybrid RRF + Reranker Top 3 ---")
    for cid, score in reranked_res:
        print(f"[{cid} | logit={score:.3f}] {chunk_map[cid][:180]}...\n")
