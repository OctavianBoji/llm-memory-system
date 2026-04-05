import numpy as np
from sentence_transformers import SentenceTransformer

from src.memory.schema import Memory
from src.memory.store import load_all_memories
from src.memory.embedder import embed


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b))  # works because embeddings are normalized


def retrieve_relevant_memories(
    embedder: SentenceTransformer,
    query: str,
    top_n: int = 3,
    threshold: float = 0.4,
) -> list[Memory]:
    memories = load_all_memories()
    if not memories:
        return []

    query_vector = embed(embedder, query)

    scored = []
    for memory in memories:
        score = cosine_similarity(query_vector, memory.embedding)
        if score >= threshold:
            scored.append((score, memory))

    scored.sort(key=lambda x: (x[0], x[1].importance_score), reverse=True)
    return [memory for _, memory in scored[:top_n]]
