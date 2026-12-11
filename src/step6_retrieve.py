"""Step 6: Retrieve — Hybrid Search RAG (BM25 + Dense merged with RRF, Top K = 3)
and Naive RAG baseline (plain top-3 dense search) for Step 8 evaluation.
"""

from dataclasses import dataclass
import re
from typing import Dict, List, Optional

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import RRF_K, TOP_K
from src.step4_embed import embed_query


@dataclass
class RetrievedChunk:
    """A single retrieved chunk with retrieval scores and source page metadata."""

    chunk_id: str
    page_number: int
    text: str
    score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None


def _tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text preserving alphanumeric codes while also splitting hyphenated terms."""
    lowered = text.lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:[-./][a-z0-9]+)*", lowered)
    tokens: List[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "-" in tok or "." in tok or "/" in tok:
            tokens.extend(re.split(r"[-./]+", tok))
    return [t for t in tokens if t]


class HybridRetriever:
    """Provides both Naive Dense (Pipeline A) and Hybrid BM25+Dense RRF (Pipeline B) search."""

    def __init__(self, collection: chromadb.Collection, embed_model: SentenceTransformer) -> None:
        self.collection = collection
        self.embed_model = embed_model

        stored = collection.get(include=["documents", "metadatas"])
        self.ids: List[str] = list(stored["ids"])
        self.documents: List[str] = list(stored["documents"])
        self.metadatas: List[Dict] = list(stored["metadatas"])

        self.id_to_index: Dict[str, int] = {cid: idx for idx, cid in enumerate(self.ids)}
        tokenized_corpus = [_tokenize_for_bm25(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve_naive_dense(self, query: str, top_k: int = TOP_K) -> List[RetrievedChunk]:
        """Pipeline A: Plain Top-K dense vector search from ChromaDB."""
        q_vec = embed_query(query, self.embed_model)
        n_res = min(top_k, len(self.ids))
        res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=n_res,
            include=["documents", "metadatas", "distances"],
        )

        results: List[RetrievedChunk] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]),
            start=1,
        ):
            similarity = max(0.0, 1.0 - float(dist))
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    page_number=int(meta["page_number"]),
                    text=doc,
                    score=similarity,
                    dense_rank=rank,
                    bm25_rank=None,
                )
            )
        return results

    def retrieve_hybrid_rrf(
        self,
        query: str,
        top_k: int = TOP_K,
        rrf_k: int = RRF_K,
    ) -> List[RetrievedChunk]:
        """Pipeline B: BM25 keyword + dense search merged via Reciprocal Rank Fusion."""
        total_docs = len(self.ids)
        if total_docs == 0:
            return []

        # 1. Dense ranking across all indexed chunks
        q_vec = embed_query(query, self.embed_model)
        dense_res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=total_docs,
            include=["distances"],
        )
        dense_ranks: Dict[str, int] = {
            cid: rank for rank, cid in enumerate(dense_res["ids"][0], start=1)
        }

        # 2. BM25 keyword ranking (only positive-score hits receive BM25 rank)
        q_tokens = _tokenize_for_bm25(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        scored_indices = [
            (idx, float(sc)) for idx, sc in enumerate(bm25_scores) if sc > 0.0
        ]
        scored_indices.sort(key=lambda item: item[1], reverse=True)
        bm25_ranks: Dict[str, int] = {
            self.ids[idx]: rank for rank, (idx, _) in enumerate(scored_indices, start=1)
        }

        # 3. Reciprocal Rank Fusion
        fused: List[RetrievedChunk] = []
        for idx, cid in enumerate(self.ids):
            d_rank = dense_ranks.get(cid)
            b_rank = bm25_ranks.get(cid)
            rrf_score = 0.0
            if d_rank is not None:
                rrf_score += 1.0 / (rrf_k + d_rank)
            if b_rank is not None:
                rrf_score += 1.0 / (rrf_k + b_rank)

            fused.append(
                RetrievedChunk(
                    chunk_id=cid,
                    page_number=int(self.metadatas[idx]["page_number"]),
                    text=self.documents[idx],
                    score=rrf_score,
                    dense_rank=d_rank,
                    bm25_rank=b_rank,
                )
            )

        fused.sort(key=lambda item: item.score, reverse=True)
        return fused[:top_k]
