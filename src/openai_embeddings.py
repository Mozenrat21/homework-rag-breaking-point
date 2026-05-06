import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


@dataclass
class EmbeddingRunStats:
    texts_count: int
    total_tokens: int
    total_seconds: float
    api_calls: int
    price_per_1m_tokens_usd: float = 0.02

    @property
    def throughput_texts_per_sec(self) -> float:
        if self.total_seconds <= 0:
            return 0.0
        return self.texts_count / self.total_seconds

    @property
    def estimated_cost_usd(self) -> float:
        return (self.total_tokens / 1_000_000) * self.price_per_1m_tokens_usd


class OpenAIEmbedder:
    """
    - We use OpenAI API because local laptop resources are limited.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        dimensions: Optional[int] = None,
        batch_size: int = 128,
        normalize: bool = True,
        max_retries: int = 5,
        retry_sleep_seconds: float = 2.0,
    ) -> None:
        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Add it to .env file in project root."
            )

        self.client = OpenAI(api_key=api_key)
        self.model = model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

        env_dimensions = os.getenv("OPENAI_EMBEDDING_DIMENSIONS")
        self.dimensions = dimensions or int(env_dimensions or 512)

        self.batch_size = batch_size
        self.normalize = normalize
        self.max_retries = max_retries
        self.retry_sleep_seconds = retry_sleep_seconds

        self.price_per_1m_tokens_usd = float(
            os.getenv("OPENAI_EMBEDDING_PRICE_PER_1M_TOKENS_USD", "0.02")
        )

    @staticmethod
    def _clean_text(text: str) -> str:
        cleaned = str(text).replace("\n", " ").strip()
        return cleaned if cleaned else " "

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return vectors / norms

    def embed_texts(self, texts: List[str]) -> Tuple[np.ndarray, EmbeddingRunStats]:
        """
        Converts list of texts into numpy float32 matrix.

        Returns:
            embeddings: np.ndarray with shape [n_texts, dimensions]
            stats: tokens, seconds, throughput and estimated cost
        """
        if not texts:
            empty = np.empty((0, self.dimensions), dtype=np.float32)
            stats = EmbeddingRunStats(
                texts_count=0,
                total_tokens=0,
                total_seconds=0.0,
                api_calls=0,
                price_per_1m_tokens_usd=self.price_per_1m_tokens_usd,
            )
            return empty, stats

        cleaned_texts = [self._clean_text(text) for text in texts]

        all_vectors = []
        total_tokens = 0
        api_calls = 0

        start_time = time.perf_counter()

        for batch_start in range(0, len(cleaned_texts), self.batch_size):
            batch = cleaned_texts[batch_start: batch_start + self.batch_size]

            last_error = None

            for attempt in range(1, self.max_retries + 1):
                try:
                    response = self.client.embeddings.create(
                        model=self.model,
                        input=batch,
                        dimensions=self.dimensions,
                        encoding_format="float",
                    )

                    batch_vectors = [
                        item.embedding
                        for item in sorted(response.data, key=lambda item: item.index)
                    ]

                    all_vectors.extend(batch_vectors)

                    if response.usage:
                        total_tokens += response.usage.total_tokens

                    api_calls += 1
                    break

                except Exception as error:
                    last_error = error
                    sleep_for = self.retry_sleep_seconds * attempt
                    print(
                        f"[WARN] Embedding batch failed. "
                        f"Attempt {attempt}/{self.max_retries}. "
                        f"Sleeping {sleep_for:.1f}s. Error: {error}"
                    )
                    time.sleep(sleep_for)

            else:
                raise RuntimeError(
                    f"OpenAI embeddings failed after {self.max_retries} retries. "
                    f"Last error: {last_error}"
                )

        total_seconds = time.perf_counter() - start_time

        embeddings = np.asarray(all_vectors, dtype=np.float32)

        if self.normalize:
            embeddings = self._l2_normalize(embeddings)

        stats = EmbeddingRunStats(
            texts_count=len(cleaned_texts),
            total_tokens=total_tokens,
            total_seconds=total_seconds,
            api_calls=api_calls,
            price_per_1m_tokens_usd=self.price_per_1m_tokens_usd,
        )

        return embeddings, stats

    def embed_query(self, query: str) -> np.ndarray:
        embeddings, _ = self.embed_texts([query])
        return embeddings[0]