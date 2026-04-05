from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_ID = "all-MiniLM-L6-v2"


def load_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_ID)


def embed(embedder: SentenceTransformer, text: str) -> list[float]:
    vector = embedder.encode(text, normalize_embeddings=True)
    return vector.tolist()
