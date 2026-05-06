import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data_loader import build_subset, load_cache
from metrics import evaluate
from retrievers import DenseFlatRetriever, FaissHnswRetriever, HybridRRFRetriever


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def get_doc_id(doc: Dict) -> str:
    return str(
        doc.get("doc_id")
        or doc.get("id")
        or doc.get("_id")
        or doc.get("pid")
        or doc.get("document_id")
    )


def get_doc_text(doc: Dict) -> str:
    return str(
        doc.get("text")
        or doc.get("passage")
        or doc.get("contents")
        or doc.get("body")
        or ""
    )


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def mb(value_bytes: float) -> float:
    return value_bytes / 1024 / 1024


def load_embedding_cache(embedding_dir: Path):
    docs_ids = load_json(embedding_dir / "docs_ids.json")
    queries_ids = load_json(embedding_dir / "queries_ids.json")
    metadata = load_json(embedding_dir / "metadata.json")

    docs_embeddings = np.load(
        embedding_dir / "docs_embeddings.npy",
        mmap_mode="r",
    )

    queries_embeddings = np.load(
        embedding_dir / "queries_embeddings.npy",
        mmap_mode="r",
    )

    docs_summary_path = embedding_dir / "docs_embedding_summary.json"
    queries_summary_path = embedding_dir / "queries_embedding_summary.json"

    docs_summary = load_json(docs_summary_path) if docs_summary_path.exists() else {}
    queries_summary = load_json(queries_summary_path) if queries_summary_path.exists() else {}

    return {
        "docs_ids": [str(x) for x in docs_ids],
        "queries_ids": [str(x) for x in queries_ids],
        "docs_embeddings": docs_embeddings,
        "queries_embeddings": queries_embeddings,
        "metadata": metadata,
        "docs_summary": docs_summary,
        "queries_summary": queries_summary,
    }


def build_subset_arrays(
    *,
    subset_docs: List[Dict],
    eval_set: List[Dict],
    embedding_cache: Dict,
) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    """
    Converts subset docs + eval queries into aligned arrays.

    Important:
    - The homework data_loader.py decides which docs belong to each size.
    - This function only maps those doc_ids to already cached embeddings.
    """
    full_doc_id_to_index = {
        doc_id: index
        for index, doc_id in enumerate(embedding_cache["docs_ids"])
    }

    full_query_id_to_index = {
        qid: index
        for index, qid in enumerate(embedding_cache["queries_ids"])
    }

    subset_doc_ids = [get_doc_id(doc) for doc in subset_docs]
    subset_doc_texts = [get_doc_text(doc) for doc in subset_docs]

    missing_docs = [
        doc_id
        for doc_id in subset_doc_ids
        if doc_id not in full_doc_id_to_index
    ]

    if missing_docs:
        raise ValueError(
            f"Missing {len(missing_docs)} doc embeddings. "
            f"First missing doc_id: {missing_docs[0]}"
        )

    doc_indices = [
        full_doc_id_to_index[doc_id]
        for doc_id in subset_doc_ids
    ]

    query_ids = [str(item["qid"]) for item in eval_set]

    missing_queries = [
        qid
        for qid in query_ids
        if qid not in full_query_id_to_index
    ]

    if missing_queries:
        raise ValueError(
            f"Missing {len(missing_queries)} query embeddings. "
            f"First missing qid: {missing_queries[0]}"
        )

    query_indices = [
        full_query_id_to_index[qid]
        for qid in query_ids
    ]

    # Copy subset embeddings into RAM.
    # For 300K x 512 float32 this is about 586 MB, acceptable for this homework.
    doc_embeddings = np.asarray(
        embedding_cache["docs_embeddings"][doc_indices],
        dtype=np.float32,
    )

    query_embeddings = np.asarray(
        embedding_cache["queries_embeddings"][query_indices],
        dtype=np.float32,
    )

    return subset_doc_ids, subset_doc_texts, doc_embeddings, query_embeddings


def search_with_latency(
    *,
    method: str,
    retriever,
    queries: List[str],
    query_embeddings: np.ndarray,
    top_k: int,
) -> Tuple[List[List[str]], Dict[str, float]]:
    retrieved_per_query = []
    latencies_ms = []

    for query_text, query_embedding in zip(queries, query_embeddings):
        start_time = time.perf_counter()

        if method == "hybrid_rrf":
            result = retriever.search_batch(
                queries=[query_text],
                query_embeddings=np.asarray([query_embedding], dtype=np.float32),
                top_k=top_k,
            )[0]
        else:
            result = retriever.search_batch(
                query_embeddings=np.asarray([query_embedding], dtype=np.float32),
                top_k=top_k,
            )[0]

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        retrieved_per_query.append(result)
        latencies_ms.append(elapsed_ms)

    latency_stats = {
        "latency_p50_ms": percentile(latencies_ms, 50),
        "latency_p95_ms": percentile(latencies_ms, 95),
        "latency_p99_ms": percentile(latencies_ms, 99),
        "latency_mean_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "latency_min_ms": float(np.min(latencies_ms)) if latencies_ms else 0.0,
        "latency_max_ms": float(np.max(latencies_ms)) if latencies_ms else 0.0,
    }

    return retrieved_per_query, latency_stats


def create_retriever(
    *,
    method: str,
    doc_ids: List[str],
    doc_texts: List[str],
    doc_embeddings: np.ndarray,
):
    if method == "dense_flat":
        return DenseFlatRetriever(
            doc_ids=doc_ids,
            doc_embeddings=doc_embeddings,
            normalize=True,
        )

    if method == "faiss_hnsw":
        return FaissHnswRetriever(
            doc_ids=doc_ids,
            doc_embeddings=doc_embeddings,
            m=32,
            ef_construction=200,
            ef_search=64,
            normalize=True,
        )

    if method == "hybrid_rrf":
        return HybridRRFRetriever(
            doc_ids=doc_ids,
            doc_texts=doc_texts,
            doc_embeddings=doc_embeddings,
            rrf_k=60,
            dense_candidates=50,
            bm25_candidates=50,
        )

    raise ValueError(f"Unknown method: {method}")


def append_csv(path: Path, row: Dict) -> None:
    ensure_dir(path.parent)

    file_exists = path.exists()

    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def run_one_experiment(
    *,
    method: str,
    size: int,
    pool: List[Dict],
    eval_set: List[Dict],
    embedding_cache: Dict,
    output_csv: Path,
    top_k: int,
    seed: int,
) -> Dict:
    print("=" * 100)
    print(f"Method: {method}")
    print(f"Corpus size: {size:,}")
    print(f"Eval queries: {len(eval_set)}")
    print("=" * 100)

    process = psutil.Process(os.getpid())

    subset_start = time.perf_counter()

    subset_docs = build_subset(
        pool=pool,
        eval_set=eval_set,
        size=size,
        seed=seed,
    )

    subset_seconds = time.perf_counter() - subset_start

    print(f"Subset docs: {len(subset_docs):,}")
    print(f"Subset build seconds: {subset_seconds:.2f}")

    array_start = time.perf_counter()

    doc_ids, doc_texts, doc_embeddings, query_embeddings = build_subset_arrays(
        subset_docs=subset_docs,
        eval_set=eval_set,
        embedding_cache=embedding_cache,
    )

    array_seconds = time.perf_counter() - array_start

    print(f"Doc embeddings shape: {doc_embeddings.shape}")
    print(f"Query embeddings shape: {query_embeddings.shape}")
    print(f"Array build seconds: {array_seconds:.2f}")

    index_start = time.perf_counter()

    retriever = create_retriever(
        method=method,
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        doc_embeddings=doc_embeddings,
    )

    index_build_seconds = time.perf_counter() - index_start

    print(f"Index build seconds: {index_build_seconds:.2f}")

    queries = [item["query"] for item in eval_set]

    retrieved_per_query, latency_stats = search_with_latency(
        method=method,
        retriever=retriever,
        queries=queries,
        query_embeddings=query_embeddings,
        top_k=top_k,
    )

    metric_values = evaluate(
        eval_set=eval_set,
        retrieved_per_query=retrieved_per_query,
        ks=(1, 5, 10),
    )

    rss_mb = mb(process.memory_info().rss)
    embeddings_ram_mb = mb(doc_embeddings.nbytes)

    docs_summary = embedding_cache["docs_summary"]
    queries_summary = embedding_cache["queries_summary"]
    metadata = embedding_cache["metadata"]

    row = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "method": method,
        "corpus_size_requested": size,
        "corpus_size_actual": len(subset_docs),
        "eval_queries": len(eval_set),
        "top_k": top_k,
        "seed": seed,
        "embedding_model": metadata.get("model"),
        "embedding_dimensions": metadata.get("dimensions"),
        "recall@1": metric_values.get("recall@1", 0.0),
        "recall@5": metric_values.get("recall@5", 0.0),
        "recall@10": metric_values.get("recall@10", 0.0),
        "mrr@10": metric_values.get("mrr@10", 0.0),
        "latency_p50_ms": latency_stats["latency_p50_ms"],
        "latency_p95_ms": latency_stats["latency_p95_ms"],
        "latency_p99_ms": latency_stats["latency_p99_ms"],
        "latency_mean_ms": latency_stats["latency_mean_ms"],
        "latency_min_ms": latency_stats["latency_min_ms"],
        "latency_max_ms": latency_stats["latency_max_ms"],
        "subset_build_seconds": subset_seconds,
        "array_build_seconds": array_seconds,
        "index_build_seconds": index_build_seconds,
        "embeddings_ram_mb": embeddings_ram_mb,
        "process_rss_mb": rss_mb,
        "docs_embedding_tokens": docs_summary.get("total_tokens", 0),
        "docs_embedding_estimated_cost_usd": docs_summary.get("estimated_cost_usd", 0.0),
        "docs_embedding_throughput_texts_sec": docs_summary.get("throughput_texts_per_sec", 0.0),
        "queries_embedding_tokens": queries_summary.get("total_tokens", 0),
        "queries_embedding_estimated_cost_usd": queries_summary.get("estimated_cost_usd", 0.0),
    }

    append_csv(output_csv, row)

    print("\nMetrics:")
    for key in ["recall@1", "recall@5", "recall@10", "mrr@10"]:
        print(f"  {key}: {row[key]:.4f}")

    print("\nLatency:")
    print(f"  p50: {row['latency_p50_ms']:.2f} ms")
    print(f"  p95: {row['latency_p95_ms']:.2f} ms")
    print(f"  p99: {row['latency_p99_ms']:.2f} ms")

    print("\nMemory:")
    print(f"  embeddings RAM: {row['embeddings_ram_mb']:.2f} MB")
    print(f"  process RSS: {row['process_rss_mb']:.2f} MB")

    print(f"\nSaved row to: {output_csv}")

    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Lesson 9 RAG retrieval scaling experiment."
    )

    parser.add_argument(
        "--cache-path",
        default="cache/corpus.json",
        help="Path to corpus.json produced by data_loader.py",
    )

    parser.add_argument(
        "--embedding-dir",
        default="cache/embeddings/text-embedding-3-small_dim512_docs300107_queries100",
        help="Path to embedding cache directory.",
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[1000, 10000, 100000, 300000],
        help="Corpus sizes to benchmark.",
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        default=["dense_flat"],
        choices=["dense_flat", "faiss_hnsw", "hybrid_rrf"],
        help="Retrieval methods to run.",
    )

    parser.add_argument(
        "--max-eval-queries",
        type=int,
        default=None,
        help="Limit eval queries for smoke tests.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Top-K retrieved documents.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Reproducible subset seed.",
    )

    parser.add_argument(
        "--output-csv",
        default="results/results.csv",
        help="Output CSV path.",
    )

    args = parser.parse_args()

    cache_path = Path(args.cache_path)
    embedding_dir = Path(args.embedding_dir)
    output_csv = Path(args.output_csv)

    print("Loading corpus cache...")
    pool, eval_set = load_cache(cache_path)

    if args.max_eval_queries is not None:
        eval_set = eval_set[: args.max_eval_queries]

    print(f"Pool docs: {len(pool):,}")
    print(f"Eval queries: {len(eval_set):,}")

    print("\nLoading embedding cache...")
    embedding_cache = load_embedding_cache(embedding_dir)

    print(f"Embedding docs: {len(embedding_cache['docs_ids']):,}")
    print(f"Embedding queries: {len(embedding_cache['queries_ids']):,}")
    print(f"Docs embedding shape: {embedding_cache['docs_embeddings'].shape}")
    print(f"Queries embedding shape: {embedding_cache['queries_embeddings'].shape}")

    ensure_dir(output_csv.parent)

    for size in args.sizes:
        for method in args.methods:
            run_one_experiment(
                method=method,
                size=size,
                pool=pool,
                eval_set=eval_set,
                embedding_cache=embedding_cache,
                output_csv=output_csv,
                top_k=args.top_k,
                seed=args.seed,
            )

    print("\nAll experiments completed")


if __name__ == "__main__":
    main()