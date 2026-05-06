# REPORT — Lesson 9: Find the Breaking Point

## Setup

Датасет: MS MARCO Passage Ranking через наданий файл `data_loader.py`.  
Evaluation set: 100 запитів.  
Corpus pool: 300 107 passages.  
Embeddings: OpenAI `text-embedding-3-small`, `dimensions=512`.  
Загальна кількість токенів для document embeddings: 22 360 393.  
Орієнтовна вартість embeddings: ~$0.45.  
Embedding throughput: 211.70 texts/sec.

Baseline retriever: `dense_flat` — numpy brute-force cosine search.  
Fix 1: `faiss_hnsw` — ANN-індекс для оптимізації latency.  
Fix 2: `hybrid_rrf` — BM25 + dense retrieval + Reciprocal Rank Fusion.

## Що вимірювалося

Я перевірив роботу retrieval pipeline на корпусах розміром 1K, 10K, 100K і 300K passages.  
Для кожного розміру були виміряні Recall@1, Recall@10, MRR@10, latency p50/p95/p99, RAM usage та час побудови індексу.

## Baseline results

Dense brute-force retrieval підтвердив очікувану деградацію при scaling.

| Corpus size | Recall@1 | Recall@10 | MRR@10 | p95 latency |
|---:|---:|---:|---:|---:|
| 1K | 0.99 | 1.00 | 0.9950 | 0.50 ms |
| 10K | 0.93 | 1.00 | 0.9563 | 2.34 ms |
| 100K | 0.79 | 0.97 | 0.8483 | 18.39 ms |
| 300K | 0.71 | 0.92 | 0.7761 | 56.00 ms |

Quality breaking point з’явився на 100K passages.  
Recall@1 знизився з 0.99 на 1K до 0.79 на 100K, тобто приблизно на 20.2%.  
На 300K Recall@1 знизився до 0.71, тобто приблизно на 28.3% порівняно з 1K.

Recall@10 деградував значно менше: з 1.00 на 1K до 0.92 на 300K.  
Це підтверджує гіпотезу, що релевантний документ часто не зникає з top-10, а просто зміщується з першої позиції нижче через появу семантично схожих distractors.

Latency також зростала разом із розміром корпусу.  
Для dense brute-force p95 latency збільшилась з 0.50 ms на 1K до 56.00 ms на 300K.  
Це підтверджує очікувану O(N) поведінку brute-force search.

## Fix 1 — FAISS HNSW

FAISS HNSW добре спрацював як latency fix.

| Corpus size | Dense p95 | HNSW p95 | Dense Recall@1 | HNSW Recall@1 |
|---:|---:|---:|---:|---:|
| 1K | 0.50 ms | 0.31 ms | 0.99 | 0.99 |
| 10K | 2.34 ms | 0.86 ms | 0.93 | 0.93 |
| 100K | 18.39 ms | 1.26 ms | 0.79 | 0.79 |
| 300K | 56.00 ms | 1.23 ms | 0.71 | 0.71 |

На 300K passages FAISS HNSW зменшив p95 latency з 56.00 ms до 1.23 ms, тобто приблизно у 45 разів.  
Recall@1 залишився таким самим — 0.71.  
Recall@10 трохи змінився: з 0.92 до 0.91.  
Це означає, що HNSW успішно прибрав latency bottleneck без суттєвої втрати якості retrieval.

Компроміс — час побудови індексу.  
Для 300K passages побудова HNSW-індексу зайняла 332.47 seconds.  
У production такий індекс потрібно будувати offline і зберігати на диск, а не перебудовувати під час кожного запуску.

## Fix 2 — Hybrid BM25 + Dense + RRF

Hybrid retrieval у моєму експерименті не підтвердив гіпотезу.

| Corpus size | Dense Recall@1 | Hybrid Recall@1 | Dense Recall@10 | Hybrid Recall@10 | Hybrid p95 latency |
|---:|---:|---:|---:|---:|---:|
| 1K | 0.99 | 0.98 | 1.00 | 1.00 | 3.46 ms |
| 10K | 0.93 | 0.91 | 1.00 | 1.00 | 31.10 ms |
| 100K | 0.79 | 0.70 | 0.97 | 0.99 | 332.88 ms |
| 300K | 0.71 | 0.65 | 0.92 | 0.91 | 1086.65 ms |

Hybrid RRF не покращив Recall@1.  
На 300K Recall@1 знизився з 0.71 до 0.65, а p95 latency зросла з 56.00 ms до 1086.65 ms.

Можлива причина — OpenAI dense embeddings уже досить добре працювали на цьому subset, а простий BM25 fusion додав lexical noise.  
BM25 трохи допоміг Recall@10 на 100K: показник зріс з 0.97 до 0.99.  
Але це відбулося ціною значного росту latency та падіння Recall@1.  
Тому в цьому експерименті hybrid retrieval не став успішним fix.

## Перевірка гіпотези

Гіпотеза підтвердилась частково.

Перша частина підтвердилась: Recall@1 деградував швидше, ніж Recall@10.  
Це означає, що релевантний документ часто не зникає повністю, а зміщується нижче в ранжуванні.

Друга частина також підтвердилась: latency brute-force search зростала разом із розміром корпусу.  
Це очікувано, бо dense brute-force порівнює query embedding з усіма document embeddings.

Третя частина не підтвердилась: hybrid BM25 + dense + RRF не компенсував деградацію Recall@1 у моєму запуску.  
Навпаки, він знизив Recall@1 і значно збільшив latency.

## Production recommendation for 1M+ passages

Для production RAG-системи з корпусом 1M+ passages я б не використовував brute-force dense search.  
Кращий варіант — FAISS HNSW, Qdrant або інша vector database / ANN index з persisted index.

Також я б додав:

- metadata filtering;
- окремі індекси для різних типів документів;
- регулярний retrieval evaluation після reindex;
- моніторинг Recall@1, Recall@10, MRR@10 та p95 latency;
- alerting, якщо quality або latency деградують.

Для покращення якості ranking я б додатково перевірив reranker, наприклад `BAAI/bge-reranker-v2-m3`.  
HNSW добре вирішує latency, але не покращує ranking quality.  
Hybrid retrieval потрібно перевіряти окремо для кожного кейсу, бо в цьому експерименті простий BM25 + RRF погіршив Recall@1.

## Artifacts

- `results/results.csv`
- `results/summary_table.md`
- `results/plots/recall_at_1_scaling.png`
- `results/plots/recall_at_10_scaling.png`
- `results/plots/mrr_at_10_scaling.png`
- `results/plots/latency_p95_scaling.png`
- `results/plots/process_rss_scaling.png`
- `results/plots/index_build_time_scaling.png`