"""Step 3: Chunk — Semantic Chunking using SBERT sentence similarity."""

from dataclasses import dataclass
import re
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (
    MAX_CHUNK_SENTENCES,
    MIN_CHUNK_SENTENCES,
    SEMANTIC_SIMILARITY_PERCENTILE,
)
from src.step2_clean import CleanedPage


@dataclass
class TextChunk:
    """A semantically coherent chunk linked to its source page_number."""

    chunk_id: str
    page_number: int
    text: str
    sentence_count: int


def _split_into_sentences(text: str) -> List[str]:
    """Split cleaned page text into coherent sentences/headings."""
    # Join soft line breaks inside paragraphs while keeping heading breaks
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    merged_blocks: List[str] = []
    buffer: List[str] = []

    for ln in lines:
        # Headings look like '1. Title' or '1.2 Subtitle' without terminal period
        is_heading = bool(re.match(r"^\d+(?:\.\d+)?\s+[A-Z]", ln)) and not ln.endswith(".")
        if is_heading:
            if buffer:
                merged_blocks.append(" ".join(buffer))
                buffer = []
            merged_blocks.append(ln + ".")
        else:
            buffer.append(ln)
            if ln.endswith((".", "!", "?")):
                merged_blocks.append(" ".join(buffer))
                buffer = []

    if buffer:
        merged_blocks.append(" ".join(buffer))

    sentences: List[str] = []
    for block in merged_blocks:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", block)
        for p in parts:
            s = p.strip()
            if s:
                sentences.append(s)
    return sentences


def semantic_chunk_pages(
    cleaned_pages: List[CleanedPage],
    model: SentenceTransformer,
    percentile: int = SEMANTIC_SIMILARITY_PERCENTILE,
    min_sentences: int = MIN_CHUNK_SENTENCES,
    max_sentences: int = MAX_CHUNK_SENTENCES,
) -> List[TextChunk]:
    """Group consecutive sentences into semantic chunks based on embedding similarity dips."""
    all_chunks: List[TextChunk] = []

    for page in cleaned_pages:
        sentences = _split_into_sentences(page.cleaned_text)
        if not sentences:
            continue

        if len(sentences) <= min_sentences:
            all_chunks.append(
                TextChunk(
                    chunk_id=f"p{page.page_number:02d}_c01",
                    page_number=page.page_number,
                    text=" ".join(sentences),
                    sentence_count=len(sentences),
                )
            )
            continue

        embeddings = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
        sims = [float(np.dot(embeddings[i], embeddings[i + 1])) for i in range(len(sentences) - 1)]
        threshold = float(np.percentile(sims, percentile)) if sims else 0.0

        grouped: List[List[str]] = []
        current_group: List[str] = [sentences[0]]

        for idx, sim in enumerate(sims):
            next_sent = sentences[idx + 1]
            should_split = (
                (sim < threshold and len(current_group) >= min_sentences)
                or len(current_group) >= max_sentences
            )
            if should_split:
                grouped.append(current_group)
                current_group = [next_sent]
            else:
                current_group.append(next_sent)

        if current_group:
            # Merge trailing single-sentence fragment into prior group if valid
            if len(current_group) == 1 and grouped and len(grouped[-1]) < max_sentences:
                grouped[-1].extend(current_group)
            else:
                grouped.append(current_group)

        for c_idx, sent_group in enumerate(grouped, start=1):
            all_chunks.append(
                TextChunk(
                    chunk_id=f"p{page.page_number:02d}_c{c_idx:02d}",
                    page_number=page.page_number,
                    text=" ".join(sent_group),
                    sentence_count=len(sent_group),
                )
            )

    return all_chunks
