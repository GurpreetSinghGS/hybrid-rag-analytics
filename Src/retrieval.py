from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import chromadb


# 1. Load & chunk a PDF (simple fixed-size word chunks for v0.1 baseline)
def load_and_chunk_pdf(pdf_path: str, chunk_size: int = 150, overlap: int = 30):
    reader = PdfReader(pdf_path)
    text = " ".join(page.extract_text() or "" for page in reader.pages)
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


# 2. Keyword Baseline: BM25 (higher score = better match)
class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.tokenized = [c.lower().split() for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query: str, top_k: int = 3):
        scores = self.bm25.get_scores(query.lower().split())
        k = min(top_k, len(self.chunks))
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], round(float(scores[i]), 3)) for i in top_idx]


# 3. Semantic Baseline: Dense Embeddings + ChromaDB (lower distance = better match)
class VectorRetriever:
    def __init__(self, chunks, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.Client()  # In-memory for v0.1
        self.collection = self.client.get_or_create_collection("docs_baseline")
        if self.collection.count() == 0:
            embeddings = self.model.encode(chunks).tolist()
            self.collection.add(
                documents=chunks,
                embeddings=embeddings,
                ids=[f"chunk_{i}" for i in range(len(chunks))],
            )

    def search(self, query: str, top_k: int = 3):
        k = min(top_k, self.collection.count())
        q_emb = self.model.encode([query]).tolist()
        results = self.collection.query(query_embeddings=q_emb, n_results=k)
        return list(zip(results["documents"][0], results["distances"][0]))


if __name__ == "__main__":
    chunks = load_and_chunk_pdf("data/docs/sample.pdf")
    if not chunks:
        print("No text extracted. Make sure sample.pdf is not a scanned image PDF.")
        raise SystemExit(1)

    print(f"Loaded {len(chunks)} chunks.\n")

    # Replace this with a real question about your sample.pdf
    query = "What is the main topic or key finding of this document?"

    print("--- BM25 (Keyword) Top 3 ---")
    bm25 = BM25Retriever(chunks)
    for text, score in bm25.search(query):
        print(f"[score={score}] {text[:180]}...\n")

    print("--- Vector (Semantic) Top 3 ---")
    vec = VectorRetriever(chunks)
    for text, dist in vec.search(query):
        print(f"[dist={dist:.3f}] {text[:180]}...\n")
