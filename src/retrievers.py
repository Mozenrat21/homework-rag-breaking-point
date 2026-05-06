from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi


try:
    import faiss
except ImportError:
    faiss = None


@dataclass
class SearchResult:
    doc_id: str
    score: float
    rank: int


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """
    Normalizes vectors for cosine similarity.

    If vectors are normalized, dot product == cosine similarity.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vectors / norms


def tokenize_for_bm25(text: str) -> List[str]:
    """
    Simple tokenizer for BM25.

    This is intentionally simple because homework focuses on retrieval scaling,
    not production-grade NLP preprocessing.
    """
    text = str(text).lower()
    return re.findall(r"[a-z0-9]+", text)


class DenseFlatRetriever:
    """
    Baseline retriever: brute-force dense search with numpy.

    Homework role:
    - This is the baseline that should become slower as corpus grows.
    - Complexity: O(N) per query.
    """

    def __init__(
        self,
        doc_ids: Sequence[str],
        doc_embeddings: np.ndarray,
        normalize: bool = True,
    ) -> None:
        self.doc_ids = list(doc_ids)

        embeddings = np.asarray(doc_embeddings, dtype=np.float32)

        if normalize:
            embeddings = l2_normalize(embeddings)

        self.doc_embeddings = embeddings

        if len(self.doc_ids) != len(self.doc_embeddings):
            raise ValueError(
                f"doc_ids count {len(self.doc_ids)} != "
                f"doc_embeddings count {len(self.doc_embeddings)}"
            )

    def search_one(self, query_embedding: np.ndarray, top_k: int = 10) -> List[str]:
        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        query = l2_normalize(query)[0]

        scores = self.doc_embeddings @ query

        k = min(top_k, len(scores))

        if k <= 0:
            return []

        candidate_indices = np.argpartition(-scores, kth=k - 1)[:k]
        candidate_indices = candidate_indices[np.argsort(-scores[candidate_indices])]

        return [self.doc_ids[index] for index in candidate_indices]

    def search_batch(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10,
    ) -> List[List[str]]:
        return [
            self.search_one(query_embedding, top_k=top_k)
            for query_embedding in query_embeddings
        ]


class FaissHnswRetriever:
    """
    FAISS HNSW retriever.

    Homework role:
    - This is a latency fix.
    - It does NOT guarantee better recall than brute-force.
    - It should reduce search latency on larger corpora.
    """

    def __init__(
        self,
        doc_ids: Sequence[str],
        doc_embeddings: np.ndarray,
        m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
        normalize: bool = True,
    ) -> None:
        if faiss is None:
            raise ImportError(
                "faiss is not installed. Install faiss-cpu or use dense_flat/hybrid_rrf only."
            )

        self.doc_ids = list(doc_ids)

        embeddings = np.asarray(doc_embeddings, dtype=np.float32)

        if normalize:
            embeddings = l2_normalize(embeddings)

        self.doc_embeddings = embeddings
        self.dimensions = embeddings.shape[1]

        # HNSW with inner product over normalized vectors == cosine similarity.
        self.index = faiss.IndexHNSWFlat(self.dimensions, m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = ef_search

        self.index.add(self.doc_embeddings)

    def search_batch(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10,
    ) -> List[List[str]]:
        queries = np.asarray(query_embeddings, dtype=np.float32)
        queries = l2_normalize(queries)

        k = min(top_k, len(self.doc_ids))

        scores, indices = self.index.search(queries, k)

        results: List[List[str]] = []

        for row in indices:
            doc_ids = [
                self.doc_ids[index]
                for index in row
                if index >= 0
            ]
            results.append(doc_ids)

        return results


class BM25Retriever:
    """
    Sparse BM25 retriever.

    Homework role:
    - Useful for rare terms and exact lexical matches.
    - Dense embeddings can blur rare terms in large corpora.
    """

    def __init__(
        self,
        doc_ids: Sequence[str],
        doc_texts: Sequence[str],
    ) -> None:
        self.doc_ids = list(doc_ids)
        self.doc_texts = list(doc_texts)
        self.tokenized_docs = [tokenize_for_bm25(text) for text in self.doc_texts]
        self.index = BM25Okapi(self.tokenized_docs)

    def search_one(self, query: str, top_k: int = 10) -> List[str]:
        tokenized_query = tokenize_for_bm25(query)
        scores = self.index.get_scores(tokenized_query)

        k = min(top_k, len(scores))

        if k <= 0:
            return []

        candidate_indices = np.argpartition(-scores, kth=k - 1)[:k]
        candidate_indices = candidate_indices[np.argsort(-scores[candidate_indices])]

        return [self.doc_ids[index] for index in candidate_indices]

    def search_batch(
        self,
        queries: Sequence[str],
        top_k: int = 10,
    ) -> List[List[str]]:
        return [
            self.search_one(query, top_k=top_k)
            for query in queries
        ]


class HybridRRFRetriever:
    """
    Hybrid retrieval = dense + BM25 + Reciprocal Rank Fusion.

    Homework role:
    - This is a quality fix.
    - It checks the hypothesis that BM25 can help with rare terms.
    - RRF combines ranked lists without needing score calibration.
    """

    def __init__(
        self,
        doc_ids: Sequence[str],
        doc_texts: Sequence[str],
        doc_embeddings: np.ndarray,
        rrf_k: int = 60,
        dense_candidates: int = 50,
        bm25_candidates: int = 50,
    ) -> None:
        self.doc_ids = list(doc_ids)
        self.rrf_k = rrf_k
        self.dense_candidates = dense_candidates
        self.bm25_candidates = bm25_candidates

        self.dense = DenseFlatRetriever(
            doc_ids=doc_ids,
            doc_embeddings=doc_embeddings,
            normalize=True,
        )

        self.bm25 = BM25Retriever(
            doc_ids=doc_ids,
            doc_texts=doc_texts,
        )

    def _rrf_fuse(
        self,
        dense_results: List[str],
        bm25_results: List[str],
        top_k: int,
    ) -> List[str]:
        scores: Dict[str, float] = {}

        for rank, doc_id in enumerate(dense_results, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, doc_id in enumerate(bm25_results, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)

        return [doc_id for doc_id, _ in ranked[:top_k]]

    def search_batch(
        self,
        queries: Sequence[str],
        query_embeddings: np.ndarray,
        top_k: int = 10,
    ) -> List[List[str]]:
        dense_top_k = max(top_k, self.dense_candidates)
        bm25_top_k = max(top_k, self.bm25_candidates)

        dense_results = self.dense.search_batch(
            query_embeddings=query_embeddings,
            top_k=dense_top_k,
        )

        bm25_results = self.bm25.search_batch(
            queries=queries,
            top_k=bm25_top_k,
        )

        fused_results = []

        for dense_items, bm25_items in zip(dense_results, bm25_results):
            fused_results.append(
                self._rrf_fuse(
                    dense_results=dense_items,
                    bm25_results=bm25_items,
                    top_k=top_k,
                )
            )

        return fused_results