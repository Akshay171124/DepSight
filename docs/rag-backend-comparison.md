# RAG backend comparison: numpy vs LangChain + ChromaDB

Measured on the machine below, one run per configuration, each in a fresh Python process. These are single samples on one machine, not a benchmark.

## Setup

| | |
|---|---|
| Machine | Apple M3, 8 cores, 16 GB RAM, macOS 27.3; embeddings on CPU (no CUDA) |
| Software | Python 3.11.14, torch 2.16.0, sentence-transformers 6.3.0, chromadb 1.5.9, langchain-chroma 1.2.0, langchain-huggingface 1.3.0, langchain-core 1.9.5, numpy 2.4.6 |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` in both backends, on CPU |
| Knowledge base | `persistent_db/code_chunks.pkl`: 42,660 Django chunks (33.4 MB) |
| Sample project | `test_circular_project`, cycle 1 (8 files); the pipeline run indexes the chunks of those files and the 37 patterns, as `cdd explain` does |
| Queries | 10, listed at the end: the query `cdd explain` builds for cycle 1, the Streamlit AI Assistant's quick questions, and five more about cycles |

**Same model, same vectors.** For 12 texts (Django chunks and queries), the vectors from the numpy backend's `EmbeddingModel` and LangChain's `HuggingFaceEmbeddings` have a minimum cosine similarity of 0.99999996 and a maximum absolute difference of 8.38e-08 per component.

## One-time build

| Backend | Command | What it builds | Wall clock | On disk |
|---|---|---|---|---|
| numpy (optional) | `python -m src.database.precompute_embeddings` | `persistent_db/code_embeddings.pkl` (all chunks) | 416.1 s | 147.6 MB |
| langchain | `python -m src.database.build_chroma_index` | `persistent_db/chroma/` | 417.7 s | 508.9 MB |

Running the index build again with a complete index skips the work: 1.7 s wall clock, nearly all of it Python start-up, imports and reading `code_chunks.pkl` to count the chunks. Both backends also keep using `code_chunks.pkl` (33.4 MB): numpy reads it on every run; langchain reads it only during the build.

## Latency: sample project (as `cdd explain` / chat)

*Setup* is creating the retriever (loading the knowledge base) plus indexing the project chunks and patterns, which also loads the embedding model. *First query* is the process' first `retrieve()` call; for numpy without `code_embeddings.pkl` it includes embedding the 5,000-chunk sample. *Next 9 new queries* are the other queries, each asked for the first time. *Repeat queries* are all 10 asked again. *Whole process* includes Python start-up, imports and building the dependency graph. `retrieve(n_code=10, n_patterns=3)`.

| Backend | Django chunks searched | Setup | First query | Next 9 new queries (median) | Repeat queries (median) | Repeat (max) | Whole process |
|---|---|---|---|---|---|---|---|
| numpy, default (no `code_embeddings.pkl`) | 5,000 | 7.0 s | 45.11 s | 54.1 ms | 54.1 ms | 58.2 ms | 55.2 s |
| numpy with `code_embeddings.pkl` | 42,660 | 7.7 s | 0.52 s | 513.4 ms | 425.4 ms | 732.0 ms | 22.2 s |
| langchain (Chroma index) | 42,660 | 7.3 s | 0.02 s | 8.1 ms | 7.4 ms | 11.9 ms | 8.6 s |

## Latency: knowledge base only

The same, but with no project chunks or patterns indexed, so every result comes from the Django corpus (`retrieve(n_code=10, n_patterns=0)`). Where the embedding model loads differs: the langchain backend loads it when the retriever is created (in *Setup*), numpy on its first query (in *First query*).

| Backend | Django chunks searched | Setup | First query | Next 9 new queries (median) | Repeat queries (median) | Repeat (max) | Whole process |
|---|---|---|---|---|---|---|---|
| numpy, default (no `code_embeddings.pkl`) | 5,000 | 1.4 s | 53.93 s | 53.4 ms | 52.8 ms | 57.6 ms | 57.9 s |
| numpy with `code_embeddings.pkl` | 42,660 | 2.3 s | 6.71 s | 418.2 ms | 414.2 ms | 724.7 ms | 20.4 s |
| langchain (Chroma index) | 42,660 | 6.3 s | 0.02 s | 7.4 ms | 6.7 ms | 11.2 ms | 8.2 s |

**Why numpy's repeat queries slow down with the full corpus** (53 ms with 5,000 chunks, 414 ms with 42,660): `DualKnowledgeRAG` stores the embeddings as a Python `list[list[float]]`, and `_get_similarity_scores` converts the whole list into a NumPy array on every query, then sorts every chunk's score in Python to take the top results. That cost grows with the corpus; it is the existing numpy code, unchanged by this comparison.

## Top-k overlap between backends

For each query: the share of one backend's top-k that is also in the other's (by file and line span), then the mean, minimum and maximum over the 10 queries, and how many queries returned exactly the same list in the same order.

| Comparison | Mean | Min | Max | Identical lists |
|---|---|---|---|---|
| Knowledge base top-10: numpy with `code_embeddings.pkl` vs langchain (same 42,660 chunks) | 91% | 60% | 100% | 5 of 10 |
| Knowledge base top-10: numpy default (5,000-chunk sample) vs langchain | 8% | 0% | 20% | 0 of 10 |
| Pipeline top-10 code chunks: numpy with `code_embeddings.pkl` vs langchain | 96% | 80% | 100% | 7 of 10 |
| Pipeline top-10 code chunks: numpy default vs langchain | 43% | 0% | 90% | 0 of 10 |
| Pipeline top-3 patterns: numpy default vs langchain | 100% | 100% | 100% | 10 of 10 |

**Why the lists differ when the vectors are the same.** numpy with `code_embeddings.pkl` scores every chunk, so its top-10 is exact, and the first row is the recall@10 of Chroma's HNSW index, which is an approximate search (Chroma's default HNSW settings). The 5 queries whose lists differ were checked against the exact scores: each of the 9 chunks that only numpy returned scores at or above the exact 10th-best score, each of the 9 chunks that only langchain returned scores below it, and none of them has the same text as another chunk. So the difference is chunks the index missed, not ties.

The numpy default searches a 5,000-chunk sample, so it cannot return most of the chunks the full search finds; that is the low overlap in the second and fourth rows. Patterns (37, searched in full by both) matched on every query.

Share of Django chunks in the pipeline runs' code results (the rest came from the sample project): numpy, default (no `code_embeddings.pkl`): 47 of 100; numpy with `code_embeddings.pkl`: 62 of 100; langchain (Chroma index): 62 of 100.

## Queries

1. Circular dependency involving 8 files. Import chain: models/user.py -> services/user_service.py -> models/user.py Severity: critical Files: models/order.py, models/product.py, models/user.py, services/order_service.py, services/payment_service.py, services/user_service.py, utils/formatter.py, utils/validator.py Looking for refactoring patterns to break this circular import cycle.
2. How do I fix the 1 critical circular dependencies?
3. What's the best refactoring pattern for a 8-module cycle?
4. Should I use dependency injection or lazy imports here?
5. What are the performance impacts of these circular dependencies?
6. Explain the cycle between models/user.py and services/user_service.py
7. How do I move an import inside a function to break a cycle?
8. Where should shared types live to avoid circular imports?
9. How does Django avoid circular imports between models and signals?
10. Use TYPE_CHECKING to import a class only for type hints

## Not measured

- GPU (CUDA) runs, the Docker image, and memory use.
- Answer quality: this compares what is retrieved, not what the LLM writes with it.
