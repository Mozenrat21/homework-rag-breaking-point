import json
from pathlib import Path
from statistics import mean

import tiktoken


CACHE_PATH = Path("cache/corpus.json")
EMBEDDING_DIMENSIONS = 512
FLOAT32_BYTES = 4
PRICE_PER_1M_TOKENS_USD = 0.02


def get_doc_id_and_text(item):
    """
    Tries to support different possible corpus formats:
    1) {"doc_id": "text"}
    2) [{"doc_id": "...", "text": "..."}]
    3) [{"id": "...", "text": "..."}]
    4) [{"_id": "...", "text": "..."}]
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
        return str(doc_id), str(text)

    raise ValueError(f"Unsupported corpus item format: {type(item)}")


def iter_corpus_items(corpus):
    if isinstance(corpus, dict):
        for item in corpus.items():
            yield get_doc_id_and_text(item)
    elif isinstance(corpus, list):
        for item in corpus:
            yield get_doc_id_and_text(item)
    else:
        raise ValueError(f"Unsupported corpus type: {type(corpus)}")


def main():
    if not CACHE_PATH.exists():
        raise FileNotFoundError(f"Cache file not found: {CACHE_PATH}")

    with CACHE_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    print("Top-level keys:", list(data.keys()))

    corpus = data["corpus"]
    eval_set = data["eval_set"]

    print("Corpus type:", type(corpus).__name__)
    print("Eval set type:", type(eval_set).__name__)
    print("Corpus docs:", len(corpus))
    print("Eval queries:", len(eval_set))

    corpus_items = list(iter_corpus_items(corpus))

    print("\nFirst 3 docs:")
    for doc_id, text in corpus_items[:3]:
        print("-" * 80)
        print("doc_id:", doc_id)
        print("text:", text[:300].replace("\n", " "))

    print("\nFirst eval query:")
    first_query = eval_set[0]
    print(json.dumps(first_query, ensure_ascii=False, indent=2)[:1000])

    encoding = tiktoken.get_encoding("cl100k_base")

    sample_size = min(1000, len(corpus_items))
    sample_texts = [text for _, text in corpus_items[:sample_size]]
    token_counts = [len(encoding.encode(text)) for text in sample_texts]

    avg_tokens_per_doc = mean(token_counts)
    estimated_total_tokens = avg_tokens_per_doc * len(corpus_items)
    estimated_cost_usd = estimated_total_tokens / 1_000_000 * PRICE_PER_1M_TOKENS_USD

    embedding_ram_mb = (
        len(corpus_items)
        * EMBEDDING_DIMENSIONS
        * FLOAT32_BYTES
        / 1024
        / 1024
    )

    print("\nCost/RAM estimate:")
    print(f"Sample docs: {sample_size}")
    print(f"Average tokens/doc: {avg_tokens_per_doc:.2f}")
    print(f"Estimated total tokens: {estimated_total_tokens:,.0f}")
    print(f"Estimated OpenAI cost USD: ${estimated_cost_usd:.4f}")
    print(f"Embedding dimensions: {EMBEDDING_DIMENSIONS}")
    print(f"Estimated embeddings RAM: {embedding_ram_mb:.2f} MB")


if __name__ == "__main__":
    main()