# Lesson 9 — Find the Breaking Point

R&D-завдання з курсу AI Engineering: побудувати retrieval pipeline для RAG-системи, масштабувати корпус документів і знайти точку, де якість або швидкість пошуку починає деградувати.

## Мета

Перевірити гіпотезу:

- при збільшенні корпусу з 1K до 300K passages Recall@1 деградує швидше, ніж Recall@10;
- brute-force dense search стає повільнішим зі зростанням корпусу;
- hybrid retrieval BM25 + dense + RRF може компенсувати деградацію якості.

## Використаний стек

| Компонент | Інструмент |
|---|---|
| Dataset | MS MARCO Passage Ranking |
| Data loader | наданий `data_loader.py` |
| Metrics | наданий `metrics.py` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Embedding dimensions | 512 |
| Baseline retriever | numpy brute-force dense search |
| Latency fix | FAISS HNSW |
| Quality experiment | BM25 + dense + RRF |
| Evaluation | Recall@1, Recall@5, Recall@10, MRR@10 |
| Visualization | matplotlib |

## Структура проєкту

```text
lesson-09-rag-breaking-point/
├── README.md
├── REPORT.md
├── requirements.txt
├── data_loader.py
├── metrics.py
├── src/
│   ├── openai_embeddings.py
│   ├── embedding_cache.py
│   ├── retrievers.py
│   ├── run_experiment.py
│   ├── plot_results.py
│   ├── inspect_corpus_cache.py
│   └── inspect_template_contracts.py
├── results/
│   ├── results.csv
│   ├── summary_table.csv
│   ├── summary_table.md
│   └── plots/
│       ├── recall_at_1_scaling.png
│       ├── recall_at_10_scaling.png
│       ├── mrr_at_10_scaling.png
│       ├── latency_p95_scaling.png
│       ├── process_rss_scaling.png
│       └── index_build_time_scaling.png
└── screenshots/
```

> Папка `cache/` не додається в репозиторій, бо містить великий кеш корпусу та embeddings.

## Як запустити

### 1. Створити віртуальне середовище

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Створити `.env`

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_EMBEDDING_DIMENSIONS=512
```

### 3. Завантажити та закешувати корпус

```powershell
python data_loader.py
```

Очікуваний результат:

```text
cache/corpus.json
```

У моєму запуску було створено corpus pool на 300 107 passages і evaluation set на 100 queries.

### 4. Створити embedding cache

```powershell
python src/embedding_cache.py --batch-size 256
```

У моєму запуску:

| Показник | Значення |
|---|---:|
| Documents | 300 107 |
| Queries | 100 |
| Embedding model | text-embedding-3-small |
| Dimensions | 512 |
| Tokens | 22 360 393 |
| Estimated cost | ~$0.45 |
| Throughput | 211.70 texts/sec |

### 5. Запустити baseline dense retrieval

```powershell
python src/run_experiment.py `
    --sizes 1000 10000 100000 300000 `
    --methods dense_flat `
    --output-csv results/results.csv
```

### 6. Запустити FAISS HNSW fix

```powershell
python src/run_experiment.py `
    --sizes 1000 10000 100000 300000 `
    --methods faiss_hnsw `
    --output-csv results/results.csv
```

### 7. Запустити hybrid retrieval

```powershell
python src/run_experiment.py `
    --sizes 1000 10000 100000 300000 `
    --methods hybrid_rrf `
    --output-csv results/results.csv
```

### 8. Побудувати графіки

```powershell
python src/plot_results.py
```

Результати зберігаються в:

```text
results/results.csv
results/summary_table.md
results/plots/
```

## Основні артефакти

- `REPORT.md` — короткий звіт з висновками
- `results/results.csv` — всі результати експериментів
- `results/summary_table.md` — зведена таблиця
- `results/plots/` — графіки scaling