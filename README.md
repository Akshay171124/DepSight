# DepSight

DepSight finds circular imports in Python projects and helps you understand and fix them. It parses every `.py` file with Python's `ast` module, resolves each import to a file inside the project, builds a directed dependency graph with NetworkX, and reports each group of mutually dependent files (a strongly connected component) as one cycle, together with an example import chain and a severity score. You can use it from a command-line tool (`cdd`) or a Streamlit web app. Optional LLM features answer questions about the cycles and draft fixes. They run on a local [Ollama](https://ollama.com) model, and their prompts are grounded by a small retrieval-augmented generation (RAG) pipeline that embeds your project's code and a library of 37 refactoring patterns.

> The package, Docker image and CLI still use the project's earlier name, **Circular Dependency Detective** (`cdd`).

## Architecture

```mermaid
flowchart LR
    IN["Python project<br/>(local path, GitHub URL or .zip)"]

    subgraph entry["Entry points"]
        CLI["cdd CLI<br/>src/cli.py"]
        UI["Streamlit app<br/>src/web/streamlit_app.py"]
        API["FastAPI app (stub)<br/>src/web/app.py"]
    end

    subgraph core["Analysis"]
        PARSE["AST import parser + resolver<br/>src/parser/"]
        GRAPH["NetworkX graph +<br/>SCC cycle detection<br/>src/graph/"]
        SCORE["Severity scoring<br/>src/scoring/"]
        VIZ["Interactive HTML graph<br/>(vis-network)<br/>src/visualization/"]
    end

    subgraph rag["RAG pipeline"]
        CHUNK["AST chunker<br/>src/parser/chunker.py"]
        EMB["all-MiniLM-L6-v2<br/>embeddings"]
        PAT[("37 refactoring patterns<br/>knowledge_base/patterns/")]
        DJ[("Django code chunks<br/>persistent_db/")]
        RET["In-memory cosine<br/>retrieval<br/>src/rag/dual_kb.py"]
    end

    LLM["Ollama<br/>(default codellama:13b)"]
    FEAT["Chat · explanations ·<br/>auto-fix drafts"]

    IN --> CLI & UI
    CLI & UI --> PARSE --> GRAPH --> SCORE
    GRAPH --> VIZ
    GRAPH -- "files in cycles" --> CHUNK --> EMB
    PAT --> EMB
    DJ -. optional .-> EMB
    EMB --> RET --> FEAT
    FEAT <--> LLM
    API -. not wired up .-> core
```

## Components

### Cycle detection (`src/parser/`, `src/graph/`, `src/scoring/`)

- **Language support:** Python only. Every `*.py` file under the project root becomes a node in the graph.
- **Import extraction:** an `ast.NodeVisitor` records `import` and `from … import` statements, including relative imports. Each import is tagged if it sits inside an `if TYPE_CHECKING:` block or inside a function.
- **Resolution:** imports are resolved against the project root to a `module.py` or `package/__init__.py` file. Imports that don't resolve to a file inside the project (standard library, third-party packages) are left out of the graph.
- **Detection:** `networkx.strongly_connected_components` (Tarjan's algorithm) finds every strongly connected component with more than one file. Each component is reported as **one cycle**, with a single example import chain from `networkx.find_cycle`.
- **Severity:** the analyzer assigns a level (`low`/`medium`/`high`/`critical`) from cycle length, betweenness centrality and whether the cycle consists only of `TYPE_CHECKING` imports. `SeverityScorer` separately computes a weighted 0–100 score from length, coupling density, centrality and import type, plus a priority rank and an effort estimate.

### CLI (`src/cli.py`)

Built with Typer. The entry point is `cdd`; `python -m src.cli` works too.

| Command | Arguments and options | What it does |
|---|---|---|
| `analyze PATH` | `-o, --output FILE` (JSON) · `-v, --verbose` | Builds the graph, finds and scores cycles, and prints a table. `-v` lists every import in each cycle with its line number and `TYPE_CHECKING`/local flags. `-o` writes the results as JSON. |
| `visualize PATH` | `-o, --output FILE` (default `dependency_graph.html`) | Writes an interactive HTML graph with files in cycles highlighted. The page loads vis-network from unpkg, so viewing it needs an internet connection. |
| `explain PATH` | `-c, --cycle-id N` (default 1) · `-p, --patterns DIR` | Asks the LLM to explain one cycle, using retrieved code and patterns: root cause, impact, a recommended fix citing patterns, a step-by-step plan and verification steps. It also loads the Django corpus (see [RAG pipeline](#rag-pipeline-srcrag-srcparserchunkerpy-srcknowledge)), so expect a slow first query on CPU. |
| `chat PATH` | — | Interactive question-and-answer session about the project's cycles, using RAG and Ollama. Type `stats` to see index sizes, `quit` to exit. |
| `init-patterns` | `-o, --output DIR` (default `knowledge_base/patterns`) | Writes three starter pattern YAML files. |

### Web UI (`src/web/streamlit_app.py`)

A Streamlit app with five tabs:

1. **Input:** analyze a GitHub repository (shallow `git clone`, with sample repos for Django, FastAPI, Flask and Requests), an uploaded `.py` or `.zip`, a local directory path, or one of the fixtures in `tests/fixtures/`.
2. **Analysis:** list of cycles with filters (severity, size) and sorting. Each cycle shows its module path, severity metrics and a "View Code Context" button.
3. **Visualization:** the interactive dependency graph, with an HTML download.
4. **Fix Suggestions:** pick a cycle and a strategy. The LLM rewrites the importing files to use a lazy import or a `TYPE_CHECKING` guard and shows a unified diff. **"Apply Fix" overwrites the file on disk with the LLM output.**
5. **AI Assistant:** chat about the analyzed project. Answers show which code chunks and patterns were retrieved, with GitHub links. A checkbox (off by default) also loads a sample of the Django corpus.

### API (`src/web/app.py`)

A minimal FastAPI app, not used by the UI or the deployment config:

| Method | Path | Behaviour |
|---|---|---|
| `GET` | `/` | Returns an HTML form for uploading a `.zip` |
| `POST` | `/analyze` | Accepts a file upload; **not implemented** (returns `null`) |

### RAG pipeline (`src/rag/`, `src/parser/chunker.py`, `src/knowledge/`)

- **What gets embedded:**
  - *Project code:* the files involved in cycles, split along AST lines into an import block, class headers, methods, functions and top-level statements. Each chunk is embedded with a context header, its docstring and its signature.
  - *Refactoring patterns:* 37 YAML files in `knowledge_base/patterns/`, each with a problem description, symptoms, before/after code and steps.
  - *Optional Django corpus:* `persistent_db/code_chunks.pkl` holds 42,660 chunks from the Django repository, built by `python -m src.database.persistent_store`.
- **Embedding model:** sentence-transformers `all-MiniLM-L6-v2`. It runs on CUDA if available, otherwise on the CPU.
- **Vector store:** none. Embeddings are kept in memory and ranked by cosine similarity with numpy. `DualKnowledgeRAG` has a ChromaDB code path, but every caller disables it and it never stores or queries anything.
- **How retrieval is used:** for each chat question, the top 5 code chunks and top 2 patterns are inserted into the prompt sent to Ollama. `cdd explain` builds its query from the cycle (files, chain, severity) and inserts the top-scoring code chunks (twice as many as there are files in the cycle, at most 10) plus the top 3 patterns. The prompts ask the model to cite the patterns they rely on.
- **Django corpus embeddings:** `persistent_db/code_embeddings.pkl` is not in the repository. Without it, the first query embeds only the first 5,000 corpus chunks, and only those are searched. Run `python -m src.database.precompute_embeddings` once to embed and cache all of them.

### LLM backend (`src/llm/`)

`OllamaLLM` calls Ollama's `/api/generate` endpoint with temperature 0.3. `get_llm()` reads `ENVIRONMENT` (`local`, `gcp`, `production` or `dev`), `OLLAMA_HOST` (default `http://localhost:11434`) and `OLLAMA_MODEL` (default `codellama:13b`). Ollama is the only backend that's implemented.

## Setup and running

These steps were run on macOS with Python 3.11. The Docker and GCP steps under [Deployment](#deployment) have not been run.

### Prerequisites

- Python 3.10 or newer (the code uses `X | None` syntax and `sys.stdlib_module_names`)
- `git`, used by the Streamlit app's GitHub input
- [Ollama](https://ollama.com), only for the LLM features (`chat`, `explain`, Fix Suggestions, AI Assistant)

### Install

```bash
git clone https://github.com/Akshay171124/DepSight.git
cd DepSight
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # includes torch via sentence-transformers
pip install -e .                  # installs the `cdd` command
```

### CLI

```bash
cdd analyze tests/fixtures/complex_cycle -v -o results.json
cdd visualize tests/fixtures/complex_cycle -o graph.html
cdd analyze test_circular_project -v     # larger sample project with an 8-file cycle
```

The first command that uses embeddings (`chat`, `explain`, the AI Assistant) downloads `all-MiniLM-L6-v2` from Hugging Face.

### LLM features (Ollama)

```bash
ollama pull codellama:13b
ollama serve                      # listens on http://localhost:11434
cdd chat tests/fixtures/simple_cycle
cdd explain tests/fixtures/simple_cycle --cycle-id 1
```

To use another model or host, export the variables in your shell. The code does not read `.env` files.

```bash
export OLLAMA_MODEL=codellama:7b
export OLLAMA_HOST=http://localhost:11434
```

Without Ollama running, `chat` and `explain` still retrieve context, but the LLM call fails with `All connection attempts failed`.

### Web UI

```bash
streamlit run src/web/streamlit_app.py    # http://localhost:8501
```

### API (stub)

```bash
uvicorn src.web.app:app --reload          # http://localhost:8000, docs at /docs
```

### Tests

```bash
pytest                                   # 19 tests; no Ollama or model download needed
```

## Deployment

All deployment files target the Streamlit app. Both compose files pass `docker compose config`, but no image has been built or deployed while writing this README.

### Docker Compose (root `docker-compose.yml`)

- `ollama`: the `ollama/ollama` image on port 11434, with an NVIDIA GPU reservation and a persistent `ollama_data` volume.
- `cdd`: built from the root `Dockerfile`, published on port 8501, with `OLLAMA_HOST=http://ollama:11434` and an NVIDIA GPU reservation.
- The root `Dockerfile` starts from `nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04` with Python 3.11. It installs CUDA builds of PyTorch, tries `faiss-gpu` and falls back to `faiss-cpu` (the code doesn't use FAISS), copies `src/`, `knowledge_base/` and `persistent_db/`, and runs Streamlit with a health check on `/_stcore/health`.

```bash
docker compose up -d
docker compose exec ollama ollama pull codellama:13b
# open http://localhost:8501
```

Both services reserve an NVIDIA GPU, so this setup expects a host with the NVIDIA Container Toolkit. Helper scripts: `start.sh` (starts Ollama, pulls `codellama:7b`, builds the app), `run.sh <cdd args>` (runs the CLI inside the container) and `stop.sh`.

### Google Cloud (`deploy.sh`)

`deploy.sh` uses the project configured in `gcloud` and offers three options:

1. **Cloud Run:** `gcloud builds submit` to `gcr.io/$PROJECT_ID/circular-dependency-detective`, then `gcloud run deploy` in `us-central1` with 4 GiB of memory, 2 vCPUs, port 8501, a 3600 s timeout and `--allow-unauthenticated`. No Ollama service is deployed with it, so the LLM features won't work on Cloud Run as configured.
2. **Compute Engine:** creates an `n1-standard-4` VM (`cdd-vm`, `us-central1-a`, Container-Optimized OS, 50 GB disk) with `deploy/gcp-startup.sh` as its startup script, and opens TCP 8501 to `0.0.0.0/0`. The script then expects you to SSH in, clone the repo and run `docker-compose up -d`.
3. **Build and push the image only.**

### Older files in `deploy/`

`deploy/Dockerfile` (a `python:3.11-slim` image whose default command is the CLI's `--help`), `deploy/docker-compose.yml` (Ollama, ChromaDB and the CLI image) and `deploy/gcp/startup.sh` come from an earlier setup. The application never connects to the ChromaDB service, and `deploy/gcp/startup.sh` clones a placeholder repository URL.

## Project structure

```
src/
├── cli.py              # Typer CLI (cdd)
├── chat.py             # RAG + LLM chat session
├── fixer.py            # LLM-generated import fixes
├── parser/             # AST import extraction, module resolution, code chunking
├── graph/              # Dependency graph and SCC cycle detection
├── scoring/            # 0–100 severity scoring
├── rag/                # Embeddings and in-memory retrieval
├── knowledge/          # Pattern schemas and YAML loader
├── llm/                # Ollama client and factory
├── explainer/          # Prompt templates for cycle explanations
├── visualization/      # Standalone HTML graph
├── database/           # Builds the Django chunk corpus and precomputes embeddings
└── web/                # Streamlit app and FastAPI stub
knowledge_base/patterns/  # 37 refactoring pattern YAML files
persistent_db/            # Pickled Django code chunks + metadata
tests/                    # pytest suite and cycle fixtures
test_circular_project/    # Sample project with circular imports
```

## Team

DepSight was built by a team of four at Northeastern University (Khoury College of Computer Sciences) for CS 6120, Natural Language Processing.

## Contributors

| Name | GitHub |
|---|---|
| Karan Kendre | [@KaranKendre11](https://github.com/KaranKendre11) |
| Ritik Mahyavanshi | [@ritikmahy5](https://github.com/ritikmahy5) |
| Atharva Dhumal | [@atharvadhumal03](https://github.com/atharvadhumal03) |
| Akshay Prajapati | [@Akshay171124](https://github.com/Akshay171124) |

This repository is a fork of [ritikmahy5/Code-Circular-Dependency-Detection](https://github.com/ritikmahy5/Code-Circular-Dependency-Detection).

## Known limitations

**Detection**
- Only Python is supported, and only static imports. `importlib` calls, `__import__` and other dynamic imports are invisible.
- Absolute imports are resolved relative to the folder you analyze, so a project whose packages live under a subfolder (for example a `src/` layout) can come out with missing edges.
- `from package import name` always points to `package/__init__.py`, even when `name` is a submodule.
- Each strongly connected component is reported as one cycle with one example chain. A large component may contain several distinct loops, and they are not listed separately.
- The CLI lists cycles from lowest to highest severity, although the code comments say the reverse.
- The severity level from the analyzer and the 0–100 score from `SeverityScorer` use different rules and can disagree. For example, one cycle can be labelled `CRITICAL` while scoring 52.6.

**LLM and RAG**
- Without `persistent_db/code_embeddings.pkl` (not committed), only the first 5,000 of the 42,660 Django chunks are searchable. They come from the start of the file rather than a spread across the corpus.
- `persistent_db/metadata.json` still lists 4 patterns; the knowledge base now has 37.
- The persistent store and embeddings are loaded with `pickle`, so only use database files you trust.
- LLM fixes rewrite whole files, from at most the first 5,000 characters of each, and "Apply Fix" writes them to disk without checking them. The "Extract Interface" and "Merge Modules" strategies produce no fixes.

**Web UI and API**
- These sidebar settings are shown but not used: LLM provider, model, API key, explanation detail, minimum cycle size, include test files, track external dependencies. OpenAI and Claude are not implemented.
- The Analysis tab's "Complexity" and "Priority" badges compare the 0–100 score against thresholds of 4–8, as if it were out of 10, so nearly every cycle is shown as "High"/"Critical".
- The app uses `st.components.v1.html`, which Streamlit has marked for removal. `requirements.txt` sets no upper bound on Streamlit's version.
- The "Local Directory" input reads any path on the machine running the app, so be careful when deploying it publicly.
- `POST /analyze` in the FastAPI app is not implemented.

**Project hygiene**
- `requirements.txt` lists `anthropic`, `pyvis` and `astunparse`, but nothing imports them. `pandas` is imported but only arrives as a Streamlit dependency. `setup.py` adds `chromadb`, which is unused.
- `.env.example` lists `CHROMA_HOST`, `ANTHROPIC_API_KEY` and `LOG_LEVEL`, which the code never reads, and no code loads `.env` files.
- In `deploy.sh`, the Compute Engine option boots Container-Optimized OS, which has no `apt-get`, but `deploy/gcp-startup.sh` calls `apt-get`. `start.sh` pulls `codellama:7b`, while the code defaults to `codellama:13b`.
- Several older docs (`GCP_DEPLOYMENT.md`, `DEPLOYMENT_QUICKSTART.md`, `GPU_OPTIMIZATION.md`, `docs/architecture.txt`) were not checked against the code; `docs/architecture.txt`, for example, names FAISS as the vector store.
