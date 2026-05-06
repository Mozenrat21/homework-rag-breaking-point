from pathlib import Path

import numpy as np

from openai_embeddings import OpenAIEmbedder


def main() -> None:
    test_texts = [
        "What is retrieval augmented generation?",
        "RAG combines retrieval with language model generation.",
        "Vector search uses embeddings to find semantically similar documents.",
        "BM25 is a sparse retrieval method based on exact term matching.",
    ]

    embedder = OpenAIEmbedder(
        batch_size=4,
        dimensions=512,
        normalize=True,
    )

    embeddings, stats = embedder.embed_texts(test_texts)

    Path("cache").mkdir(exist_ok=True)
    np.save("cache/test_openai_embeddings.npy", embeddings)

    print("Embedding test completed")
    print(f"Model: {embedder.model}")
    print(f"Dimensions: {embedder.dimensions}")
    print(f"Texts: {stats.texts_count}")
    print(f"Shape: {embeddings.shape}")
    print(f"Tokens used: {stats.total_tokens}")
    print(f"Estimated cost USD: {stats.estimated_cost_usd:.6f}")
    print(f"API calls: {stats.api_calls}")
    print(f"Seconds: {stats.total_seconds:.2f}")
    print(f"Throughput texts/sec: {stats.throughput_texts_per_sec:.2f}")


if __name__ == "__main__":
    main()