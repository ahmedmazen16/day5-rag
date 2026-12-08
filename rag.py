"""Retrieval part of RAG, built from scratch: load -> chunk -> embed -> retrieve."""

import numpy as np
from sentence_transformers import SentenceTransformer

CHUNK_SIZE: int = 60  # words per chunk
OVERLAP: int = 15     # words shared between neighbouring chunks
TOP_K: int = 3        # how many chunks to return per question

# Load the embedding model once; every function below reuses it.
embedder = SentenceTransformer("all-MiniLM-L6-v2")


# ---------- Step 1: LOAD ----------
def load_text(path: str) -> str:
    """Read the whole knowledge file as one string."""
    with open(path, encoding="utf-8") as f:
        return f.read()


# ---------- Step 2: CHUNK ----------
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Split text into chunks of `chunk_size` words.

    Each new chunk starts (chunk_size - overlap) words after the previous one,
    so neighbouring chunks share `overlap` words and no fact is cut in half.
    """
    words: list[str] = text.split()
    step: int = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):  # last chunk reached the end
            break
    return chunks


# ---------- Step 3: EMBED ----------
def embed(texts: list[str]) -> np.ndarray:
    """Turn texts into vectors, shape (len(texts), 384).

    normalize_embeddings=True makes every vector length 1, so cosine
    similarity becomes just a dot product. The resulting array of chunk
    vectors is our tiny in-memory "vector database".
    """
    return embedder.encode(texts, normalize_embeddings=True)


# ---------- Step 4: RETRIEVE ----------
def retrieve(question: str, chunks: list[str], chunk_vectors: np.ndarray,
             top_k: int = TOP_K) -> list[tuple[float, str]]:
    """Return the top_k (score, chunk) pairs most similar to the question."""
    question_vector: np.ndarray = embed([question])[0]
    # Vectors are normalized, so dot product = cosine similarity.
    # One matrix multiply scores the question against ALL chunks at once.
    scores: np.ndarray = chunk_vectors @ question_vector
    best: np.ndarray = np.argsort(scores)[::-1][:top_k]  # indices, highest first
    return [(float(scores[i]), chunks[i]) for i in best]


def build_index(path: str = "knowledge.txt", chunk_size: int = CHUNK_SIZE,
                overlap: int = OVERLAP) -> tuple[list[str], np.ndarray]:
    """Run load -> chunk -> embed once, return chunks and their vectors."""
    chunks = chunk_text(load_text(path), chunk_size, overlap)
    return chunks, embed(chunks)


# Only runs when you start rag.py directly (not when answer.py imports it).
if __name__ == "__main__":
    chunks, chunk_vectors = build_index()
    print(f"Indexed {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={OVERLAP}).")
    print("Ask a question (or press Enter to quit).")

    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            break
        for rank, (score, chunk) in enumerate(retrieve(question, chunks, chunk_vectors), start=1):
            print(f"\n#{rank}  score={score:.3f}\n    {chunk}")
