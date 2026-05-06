import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from dotenv import load_dotenv

from openai_embeddings import OpenAIEmbedder


load_dotenv()


def safe_name(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_\-]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def get_doc_id_and_text(item) -> Tuple[str, str]:
    """
    Supports the corpus format produced by the homework data_loader.py.

    Expected current format from your cache:
    corpus = [
        {"doc_id": "...", "text": "..."},
        ...
    ]

    But the function is defensive in case the template changes slightly.
    """
    if isinstance(item, tuple):
        doc_id, value = item

        if isinstance(value, str):
            return str(doc_id), value

        if isinstance(value, dict):
            text = (
                value.get("text")
                or value.get("passage")
                or value.get("contents")
                or value.get("body")
                or ""
            )
            return str(doc_id), str(text)

    if isinstance(item, dict):
        doc_id = (
            item.get("doc_id")
            or item.get("id")
            or item.get("_id")
            or item.get("pid")
            or item.get("document_id")
        )
        text = (
            item.get("text")
            or item.get("passage")
            or item.get("contents")
            or item.get("body")
            or ""
        )

        if doc_id is None:
            raise ValueError(f"Document id not found in item: {item.keys()}")

        return str(doc_id), str(text)

    raise ValueError(f"Unsupported corpus item format: {type(item)}")


def iter_corpus_items(corpus) -> Iterable[Tuple[str, str]]:
    if isinstance(corpus, dict):
        for item in corpus.items():
            yield get_doc_id_and_text(item)
    elif isinstance(corpus, list):
        for item in corpus:
            yield get_doc_id_and_text(item)
    else:
        raise ValueError(f"Unsupported corpus type: {type(corpus)}")


def load_corpus_cache(cache_path: Path) -> Tuple[List[Dict], List[Dict]]:
    with cache_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    corpus = data["corpus"]
    eval_set = data["eval_set"]

    corpus_items = []

    for doc_id, text in iter_corpus_items(corpus):
        corpus_items.append(
            {
                "doc_id": doc_id,
                "text": text,
            }
        )

    return corpus_items, eval_set


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def batch_ranges(total: int, batch_size: int) -> Iterable[Tuple[int, int, int]]:
    batch_number = 0

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        yield batch_number, start, end
        batch_number += 1


def embed_collection_to_chunks(
    *,
    name: str,
    ids: List[str],
    texts: List[str],
    output_dir: Path,
    embedder: OpenAIEmbedder,
    batch_size: int,
) -> Dict:
    """
    Embeds documents or queries into chunk files.

    Why chunks:
    - If API/network fails at 150K docs, we do not lose already paid embeddings.
    - Rerun skips existing chunks.
    """
    chunks_dir = output_dir / "chunks" / name
    chunks_dir.mkdir(parents=True, exist_ok=True)

    save_json(output_dir / f"{name}_ids.json", ids)

    total_tokens = 0
    total_seconds = 0.0
    total_api_calls = 0
    embedded_items = 0
    skipped_items = 0

    print(f"\nEmbedding collection: {name}")
    print(f"Items: {len(texts)}")
    print(f"Batch size: {batch_size}")

    for batch_number, start, end in batch_ranges(len(texts), batch_size):
        chunk_path = chunks_dir / f"{batch_number:06d}_{start}_{end}.npy"
        meta_path = chunks_dir / f"{batch_number:06d}_{start}_{end}.json"

        if chunk_path.exists() and meta_path.exists():
            meta = load_json(meta_path)
            skipped_items += end - start
            total_tokens += int(meta.get("total_tokens", 0))
            total_seconds += float(meta.get("total_seconds", 0.0))
            total_api_calls += int(meta.get("api_calls", 0))
            continue

        batch_texts = texts[start:end]

        print(f"[{name}] batch {batch_number:06d}: {start:,} → {end:,}")

        embeddings, stats = embedder.embed_texts(batch_texts)

        np.save(chunk_path, embeddings)

        batch_meta = {
            "name": name,
            "batch_number": batch_number,
            "start": start,
            "end": end,
            "items": end - start,
            "shape": list(embeddings.shape),
            "model": embedder.model,
            "dimensions": embedder.dimensions,
            "total_tokens": stats.total_tokens,
            "total_seconds": stats.total_seconds,
            "api_calls": stats.api_calls,
            "throughput_texts_per_sec": stats.throughput_texts_per_sec,
            "estimated_cost_usd": stats.estimated_cost_usd,
        }

        save_json(meta_path, batch_meta)

        embedded_items += end - start
        total_tokens += stats.total_tokens
        total_seconds += stats.total_seconds
        total_api_calls += stats.api_calls

    total_items = len(texts)
    total_cost = (total_tokens / 1_000_000) * embedder.price_per_1m_tokens_usd
    throughput = total_items / total_seconds if total_seconds > 0 else 0.0

    summary = {
        "name": name,
        "items": total_items,
        "embedded_items_this_run": embedded_items,
        "skipped_items_existing_cache": skipped_items,
        "model": embedder.model,
        "dimensions": embedder.dimensions,
        "batch_size": batch_size,
        "total_tokens": total_tokens,
        "total_seconds": total_seconds,
        "api_calls": total_api_calls,
        "throughput_texts_per_sec": throughput,
        "estimated_cost_usd": total_cost,
    }

    save_json(output_dir / f"{name}_embedding_summary.json", summary)

    print(f"\n{name} embedding summary:")
    print(f"  items: {total_items:,}")
    print(f"  embedded this run: {embedded_items:,}")
    print(f"  skipped from cache: {skipped_items:,}")
    print(f"  tokens: {total_tokens:,}")
    print(f"  estimated cost: ${total_cost:.6f}")
    print(f"  seconds: {total_seconds:.2f}")
    print(f"  throughput: {throughput:.2f} texts/sec")

    return summary


def merge_chunks_to_npy(
    *,
    name: str,
    output_dir: Path,
    dimensions: int,
) -> Path:
    """
    Merges chunk .npy files into one .npy matrix using open_memmap.

    This avoids loading all embeddings into RAM during merge.
    """
    ids_path = output_dir / f"{name}_ids.json"
    ids = load_json(ids_path)

    final_path = output_dir / f"{name}_embeddings.npy"

    if final_path.exists():
        print(f"{name}: final embeddings already exist: {final_path}")
        return final_path

    chunks_dir = output_dir / "chunks" / name
    chunk_files = sorted(chunks_dir.glob("*.npy"))

    if not chunk_files:
        raise FileNotFoundError(f"No chunks found for {name} in {chunks_dir}")

    total_items = len(ids)

    print(f"\nMerging {name} chunks → {final_path}")
    print(f"Total items: {total_items:,}")
    print(f"Dimensions: {dimensions}")

    final_array = np.lib.format.open_memmap(
        final_path,
        mode="w+",
        dtype=np.float32,
        shape=(total_items, dimensions),
    )

    current_row = 0

    for chunk_file in chunk_files:
        chunk = np.load(chunk_file)
        rows = chunk.shape[0]

        final_array[current_row: current_row + rows] = chunk
        current_row += rows

    final_array.flush()

    if current_row != total_items:
        raise ValueError(
            f"Merged rows mismatch for {name}: "
            f"expected {total_items}, got {current_row}"
        )

    print(f"{name}: merged successfully")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create reusable OpenAI embedding cache for Lesson 9 homework."
    )

    parser.add_argument(
        "--cache-path",
        default="cache/corpus.json",
        help="Path to corpus.json produced by data_loader.py",
    )

    parser.add_argument(
        "--limit-docs",
        type=int,
        default=None,
        help="Limit number of corpus docs for smoke tests. Default: all docs.",
    )

    parser.add_argument(
        "--limit-queries",
        type=int,
        default=None,
        help="Limit number of eval queries for smoke tests. Default: all queries.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="OpenAI embedding batch size.",
    )

    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        help="OpenAI embedding model.",
    )

    parser.add_argument(
        "--dimensions",
        type=int,
        default=int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "512")),
        help="Embedding dimensions.",
    )

    parser.add_argument(
        "--skip-docs",
        action="store_true",
        help="Skip document embeddings.",
    )

    parser.add_argument(
        "--skip-queries",
        action="store_true",
        help="Skip query embeddings.",
    )

    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Only merge existing chunks into final .npy files.",
    )

    args = parser.parse_args()

    cache_path = Path(args.cache_path)

    corpus_items, eval_set = load_corpus_cache(cache_path)

    if args.limit_docs is not None:
        corpus_items = corpus_items[: args.limit_docs]

    if args.limit_queries is not None:
        eval_set = eval_set[: args.limit_queries]

    doc_ids = [item["doc_id"] for item in corpus_items]
    doc_texts = [item["text"] for item in corpus_items]

    query_ids = [str(item["qid"]) for item in eval_set]
    query_texts = [item["query"] for item in eval_set]

    model_name = safe_name(args.model)

    output_dir = (
        Path("cache")
        / "embeddings"
        / f"{model_name}_dim{args.dimensions}_docs{len(doc_ids)}_queries{len(query_ids)}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "source_cache_path": str(cache_path),
        "model": args.model,
        "dimensions": args.dimensions,
        "doc_count": len(doc_ids),
        "query_count": len(query_ids),
        "batch_size": args.batch_size,
        "created_at_unix": time.time(),
        "note": (
            "Embedding cache for Lesson 9 Find the Breaking Point homework. "
            "Docs and queries are embedded once and reused for scaling experiments."
        ),
    }

    save_json(output_dir / "metadata.json", metadata)
    save_json(output_dir / "eval_set.json", eval_set)

    print("Embedding cache output dir:")
    print(output_dir)
    print(f"Docs: {len(doc_ids):,}")
    print(f"Queries: {len(query_ids):,}")
    print(f"Model: {args.model}")
    print(f"Dimensions: {args.dimensions}")

    embedder = OpenAIEmbedder(
        model=args.model,
        dimensions=args.dimensions,
        batch_size=args.batch_size,
        normalize=True,
    )

    if not args.merge_only:
        if not args.skip_docs:
            embed_collection_to_chunks(
                name="docs",
                ids=doc_ids,
                texts=doc_texts,
                output_dir=output_dir,
                embedder=embedder,
                batch_size=args.batch_size,
            )

        if not args.skip_queries:
            embed_collection_to_chunks(
                name="queries",
                ids=query_ids,
                texts=query_texts,
                output_dir=output_dir,
                embedder=embedder,
                batch_size=args.batch_size,
            )

    if not args.skip_docs:
        merge_chunks_to_npy(
            name="docs",
            output_dir=output_dir,
            dimensions=args.dimensions,
        )

    if not args.skip_queries:
        merge_chunks_to_npy(
            name="queries",
            output_dir=output_dir,
            dimensions=args.dimensions,
        )

    print("\nEmbedding cache completed")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()