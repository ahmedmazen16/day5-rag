"""Embed sentences and compare their meanings with cosine similarity."""

import numpy as np
from sentence_transformers import SentenceTransformer

# Small, free embedding model that runs locally (downloads ~90 MB the first time).
model = SentenceTransformer("all-MiniLM-L6-v2")

sentences: list[str] = [
    "The supplier delivered the goods late.",
    "Our vendor's shipment arrived behind schedule.",
    "The warehouse is running low on stock.",
    "I love drinking coffee in the morning.",
    "Giraffes have very long necks.",
]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """cos(angle) = (a · b) / (|a| * |b|). 1 = same direction, 0 = unrelated."""
    dot_product: float = np.dot(a, b)                     # sum of a[i] * b[i]
    norms: float = np.linalg.norm(a) * np.linalg.norm(b)  # lengths of each vector
    return float(dot_product / norms)


# encode() turns each sentence into a vector; result shape = (5, vector_size)
embeddings: np.ndarray = model.encode(sentences)

print(f"Vector size: {embeddings.shape[1]} numbers per sentence")
print(f"First 5 numbers of sentence 1: {embeddings[0][:5]}\n")

print(f"Similarity of: {sentences[0]!r}")
for i in range(1, len(sentences)):
    score = cosine_similarity(embeddings[0], embeddings[i])
    print(f"  {score:.3f}  {sentences[i]}")
