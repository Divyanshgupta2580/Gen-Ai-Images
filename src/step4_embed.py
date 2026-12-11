"""Step 4: Embed — Sentence Transformers (SBERT), e.g., all-MiniLM-L6-v2."""

from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import SBERT_MODEL_NAME
from src.step3_chunk import TextChunk


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = SBERT_MODEL_NAME) -> SentenceTransformer:
    """Load and cache the SBERT SentenceTransformer model."""
    return SentenceTransformer(model_name)


def embed_chunks(chunks: List[TextChunk], model: SentenceTransformer) -> np.ndarray:
    """Compute normalized dense embeddings for all semantic chunks."""
    texts = [c.text for c in chunks]
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def embed_query(query: str, model: SentenceTransformer) -> List[float]:
    """Compute a normalized dense embedding vector for a single query."""
    vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    return vec.tolist()
