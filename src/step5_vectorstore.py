"""Step 5: Vector Store — ChromaDB persistent storage for chunks and embeddings."""

from pathlib import Path
from typing import List
import shutil

import chromadb
import numpy as np

from src.config import CHROMA_COLLECTION_NAME, CHROMA_DIR
from src.step3_chunk import TextChunk


def reset_vector_store(chroma_dir: Path = CHROMA_DIR) -> None:
    """Delete any existing ChromaDB directory for a clean fresh start."""
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)


def build_vector_store(
    chunks: List[TextChunk],
    embeddings: np.ndarray,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    fresh: bool = True,
) -> chromadb.Collection:
    """Persist chunks, SBERT embeddings, and page_number metadata into ChromaDB."""
    if fresh:
        reset_vector_store(chroma_dir)

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    # Recreate collection cleanly if it already exists
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=[emb.tolist() for emb in embeddings],
        metadatas=[
            {"page_number": c.page_number, "chunk_id": c.chunk_id, "sentence_count": c.sentence_count}
            for c in chunks
        ],
    )
    return collection


def load_vector_store(
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> chromadb.Collection:
    """Open an existing ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_collection(name=collection_name)
