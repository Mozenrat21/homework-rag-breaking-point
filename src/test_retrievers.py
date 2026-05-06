import numpy as np

from retrievers import DenseFlatRetriever, HybridRRFRetriever


def main() -> None:
    doc_ids = ["doc_1", "doc_2", "doc_3", "doc_4"]

    doc_texts = [
        "RAG combines retrieval and generation",
        "BM25 works well for rare exact terms",
        "Vector search uses dense embeddings",
        "PostgreSQL is a relational database",
    ]

    # Fake normalized-like vectors only for testing retriever mechanics.
    doc_embeddings = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.2, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    query_embeddings = np.asarray(
        [
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    queries = [
        "retrieval generation rag",
    ]

    dense = DenseFlatRetriever(
        doc_ids=doc_ids,
        doc_embeddings=doc_embeddings,
    )

    dense_results = dense.search_batch(
        query_embeddings=query_embeddings,
        top_k=3,
    )

    print("Dense results:")
    print(dense_results)

    hybrid = HybridRRFRetriever(
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        doc_embeddings=doc_embeddings,
        dense_candidates=3,
        bm25_candidates=3,
    )

    hybrid_results = hybrid.search_batch(
        queries=queries,
        query_embeddings=query_embeddings,
        top_k=3,
    )

    print("Hybrid RRF results:")
    print(hybrid_results)

    assert len(dense_results) == 1
    assert len(dense_results[0]) == 3

    assert len(hybrid_results) == 1
    assert len(hybrid_results[0]) == 3

    print("Retriever test completed")


if __name__ == "__main__":
    main()