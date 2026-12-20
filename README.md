# DepSight

DepSight finds circular imports in Python projects and helps you understand and fix them. It parses every `.py` file with Python's `ast` module, resolves each import to a file inside the project, builds a directed dependency graph with NetworkX, and reports each group of mutually dependent files (a strongly connected component) as one cycle, together with an example import chain and a severity score. You can use it from a command-line tool (`cdd`) or a Streamlit web app. Optional LLM features answer questions about the cycles and draft fixes. They run on a local [Ollama](https://ollama.com) model (the default) or on Claude through the Anthropic API, and their prompts are grounded by a small retrieval-augmented generation (RAG) pipeline that embeds your project's code and a library of 37 refactoring patterns. Retrieval goes through LangChain with a persistent ChromaDB index once you have built one, and otherwise runs in memory with NumPy.

> The package, Docker image and CLI still use the project's earlier name, **Circular Dependency Detective** (`cdd`).

## Architecture

```mermaid
flowchart LR
    IN["Python project<br/>(local path, GitHub URL or .zip)"]

    subgraph entry["Entry points"]
        CLI["cdd CLI<br/>src/cli.py"]
        UI["Streamlit app<br/>src/web/streamlit_app.py"]
        API["FastAPI app<br/>src/web/app.py"]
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
        RET["Retrieval (RAG_BACKEND)<br/>numpy: in-memory cosine<br/>langchain: persistent Chroma index<br/>src/rag/"]
    end

    LLM["LLM provider (LLM_PROVIDER)<br/>Ollama, default codellama:13b<br/>or Anthropic, default claude-opus-5-5"]
    FEAT["Chat · explanations ·<br/>auto-fix drafts"]

    IN --> CLI & UI & API
    CLI & UI & API --> PARSE --> GRAPH --> SCORE
    GRAPH --> VIZ
    GRAPH -- "files in cycles" --> CHUNK --> EMB
    PAT --> EMB
    DJ -. optional .-> EMB
    EMB --> RET --> FEAT
    FEAT <--> LLM
```

## Components

### Cycle detection (`src/parser/`, `src/graph/`, `src/scoring/`)

- **Language support:** Python only. Every `*.py` file under the project root becomes a node in the graph (test files can be left out: `--exclude-tests` in the CLI, a checkbox in the UI, `exclude_tests=true` in the API).
- **Import extraction:** an `ast.NodeVisitor` records `import` and `from … import` statements, including relative imports. Each import is tagged if it sits inside an `if TYPE_CHECKING:` block or inside a function.
- **Resolution:** imports are resolved to a `module.py` or `package/__init__.py` file inside the project. Absolute imports are looked up under the project root, then under `src/` (for a src layout), then, when the analyzed folder is itself a package, under its parent (so `mypkg/` can import itself as `mypkg.x`). `from pkg import sub` and `from . import sub` add an edge to `pkg/sub.py` as well as to `pkg/__init__.py`. Imports that don't resolve to a file inside the project (standard library, third-party packages) are left out of the graph.
- **Detection:** `networkx.strongly_connected_components` (Tarjan's algorithm) finds every strongly connected component with more than one file. Each component is reported as **one cycle**, with a single example import chain from `networkx.find_cycle`.
- **Severity:** each cycle gets one level, used by the CLI, UI and API alike:
  - `low`: 2 files, or the cycle disappears once `TYPE_CHECKING` imports are removed (it cannot fail at runtime)
  - `medium`: 3 files
  - `high`: 4 files
  - `critical`: 5 or more files, or mean betweenness centrality above 0.3

  `SeverityScorer` also computes a weighted 0–100 score from length, coupling density, centrality and import type. Cycles are ordered by level, then by score.

### CLI (`src/cli.py`)

Built with Typer. The entry point is `cdd`; `python -m src.cli` works too.

| Command | Arguments and options | What it does |
|---|---|---|
| `analyze PATH` | `-o, --output FILE` (JSON) · `-v, --verbose` · `--exclude-tests` | Builds the graph, finds and scores cycles, and prints a table. `-v` lists every import in each cycle with its line number and `TYPE_CHECKING`/local flags. `-o` writes the results as JSON (the same JSON `POST /analyze` returns). |
| `visualize PATH` | `-o, --output FILE` (default `dependency_graph.html`) | Writes an interactive HTML graph with files in cycles highlighted. The page loads vis-network from unpkg, so viewing it needs an internet connection. |
| `explain PATH` | `-c, --cycle-id N` (default 1) · `-p, --patterns DIR` | Asks the LLM to explain one cycle, using retrieved code and patterns: root cause, impact, a recommended fix citing patterns, a step-by-step plan and verification steps. After the explanation it prints the provider, model, the LLM call's latency and its input/output token counts. It also loads the Django corpus (see [RAG pipeline](#rag-pipeline-srcrag-srcparserchunkerpy-srcknowledge)), so expect a slow first query on CPU. |
| `chat PATH` | — | Interactive question-and-answer session about the project's cycles, using RAG and the configured LLM. Type `stats` to see index sizes, `quit` to exit. |
| `init-patterns` | `-o, --output DIR` (default `knowledge_base/patterns`) | Writes three starter pattern YAML files. |

### Web UI (`src/web/streamlit_app.py`)

A Streamlit app with five tabs:

1. **Input:** analyze a GitHub repository (shallow `git clone`, with sample repos for Django, FastAPI, Flask and Requests), an uploaded `.py` or `.zip`, a local directory path, or one of the fixtures in `tests/fixtures/`.
   - Clones are limited to `https://` URLs on github.com, gitlab.com and bitbucket.org (change the list with `CDD_GIT_HOSTS`).
   - If `CDD_LOCAL_ROOT` is set, "Local Directory" only accepts paths inside it.
2. **Analysis:** list of cycles with filters (severity, size) and sorting. Each cycle shows its module path, severity metrics and a "View Code Context" button.
3. **Visualization:** the interactive dependency graph, with an HTML download.
4. **Fix Suggestions:** pick a cycle and a strategy. The LLM rewrites the importing files to use a lazy import or a `TYPE_CHECKING` guard and shows a unified diff. Files over 5,000 characters are skipped, with a note saying so. "Apply Fix" writes a fix to disk only if the LLM's output parses as Python; otherwise the file is left unchanged and the error is shown.
5. **AI Assistant:** chat about the analyzed project. Answers show which code chunks and patterns were retrieved, with GitHub links. A checkbox (off by default) also loads a sample of the Django corpus.

The sidebar shows the LLM provider and model, and sets whether test files are included (off by default). Fix Suggestions and the AI Assistant use that provider and model. Which providers a visitor may pick is up to the server: only `LLM_PROVIDER` by default, or the providers listed in `CDD_WEB_PROVIDERS` (for example `ollama,anthropic`). The Ollama model can be edited in the sidebar; the Anthropic model is fixed to the server's `ANTHROPIC_MODEL`, so a visitor can't choose a pricier one.

### API (`src/web/app.py`)

A small FastAPI app. The deployment config doesn't start it.

| Method | Path | Behaviour |
|---|---|---|
| `GET` | `/` | Returns an HTML form for uploading a `.zip` |
| `POST` | `/analyze` | Takes a `.zip` (form field `file`, optional `?exclude_tests=true`) and returns the same JSON as `cdd analyze -o`. |

Limits on `POST /analyze`:
- Only `.py` files are extracted. Entries with absolute or `..` paths, and symbolic links, are rejected (400).
- The request body is capped at 51 MB while it streams in.
- 200 MB of Python once extracted, 5,000 files and 25,000 internal imports (413).
- If the archive holds a single top-level folder (as GitHub's "Download ZIP" does), that folder is the project root.

### RAG pipeline (`src/rag/`, `src/parser/chunker.py`, `src/knowledge/`)

- **What gets embedded:**
  - *Project code:* the files involved in cycles, split along AST lines into an import block, class headers, methods, functions and top-level statements. Each chunk is embedded with a context header, its docstring and its signature.
  - *Refactoring patterns:* 37 YAML files in `knowledge_base/patterns/`, each with a problem description, symptoms, before/after code and steps.
  - *Optional Django corpus:* `persistent_db/code_chunks.pkl` holds 42,660 chunks from the Django repository, built by `python -m src.database.persistent_store`.
- **Embedding model:** sentence-transformers `all-MiniLM-L6-v2`. It runs on CUDA if available, otherwise on the CPU.
- **Retrieval backends** (`RAG_BACKEND`). Unset, the backend is `langchain` when a complete index exists and `numpy` otherwise; `numpy` then prints one line saying how to build the index. Setting `RAG_BACKEND` to either name always wins. Both implement the same `Retriever` interface (`src/rag/base.py`) used by chat, explain and the Streamlit citations, use the same embedding model, and merge project and knowledge-base results with the same code:

  | Backend | Code | Project chunks and patterns | Django knowledge base |
  |---|---|---|---|
  | `numpy` | `src/rag/dual_kb.py` | embedded per run, kept in memory, ranked by cosine similarity with NumPy | loaded from `persistent_db/code_chunks.pkl` (pickle) on every run; embedded as described below |
  | `langchain` | `src/rag/langchain_kb.py` | embedded per run into in-memory Chroma collections | a persistent Chroma collection (cosine), built once by `python -m src.database.build_chroma_index` into `persistent_db/chroma/` (or `RAG_CHROMA_DIR`). Later runs open it without re-embedding and without reading any pickle; each stored chunk carries its full chunk data as JSON. A missing, incomplete or wrong-model index is not used, with a message saying how to build it. HNSW `ef_search` is 500 (`RAG_HNSW_EF_SEARCH` overrides it), chosen by measuring recall against exact search; Chroma's default is 100. |

  The LangChain backend uses `langchain-chroma` and `langchain-huggingface` (`HuggingFaceEmbeddings`); Chroma telemetry is turned off.
- **How retrieval is used:** for each chat question, the top 5 code chunks and top 2 patterns are inserted into the prompt sent to the LLM. `cdd explain` builds its query from the cycle (files, chain, severity) and inserts the top-scoring code chunks (twice as many as there are files in the cycle, at most 10) plus the top 3 patterns. The prompts ask the model to cite the patterns they rely on.
- **Django corpus embeddings (numpy backend):** `persistent_db/code_embeddings.pkl` is not in the repository. Without it, the first query embeds 5,000 chunks spread evenly across the corpus, and only those are searched. Run `python -m src.database.precompute_embeddings` once to embed and cache all of them. The langchain backend always searches all 42,660 chunks from its index.

### LLM backend (`src/llm/`)

`get_llm()` in `factory.py` returns one of two providers that share the `BaseLLM` interface. `chat`, `explain`, the auto-fixer and the Streamlit app all go through it.

| Provider | Class | How it calls the model |
|---|---|---|
| `ollama` (default) | `OllamaLLM` (`ollama.py`) | Ollama's `/api/generate` endpoint over httpx, temperature 0.3 |
| `anthropic` | `AnthropicLLM` (`claude.py`) | The official `anthropic` Python SDK, Messages API. For models that support it (`claude-opus-5-5`, `claude-opus-5`, `claude-sonnet-5-5`, `claude-fable-5-1`, `claude-fable-5-2`), requests opt into server-side refusal fallbacks (`fallbacks: "default"`), so a request a safety classifier declines is re-run on a fallback model instead of returning nothing. |

Settings (environment variables):

| Variable | Default | Used by |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | both: `ollama` or `anthropic` |
| `LLM_MAX_RETRIES` | `2` | both: retries after a failed request, with exponential backoff (0.5 s doubling, capped at 8 s) |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama |
| `OLLAMA_MODEL` | `codellama:13b` | Ollama |
| `OLLAMA_TIMEOUT` | `120` | Ollama: seconds to wait for one response |
| `ANTHROPIC_API_KEY` | — | Anthropic: read by the SDK. A profile from `ant auth login` also works. |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Anthropic |
| `ANTHROPIC_TIMEOUT` | `120` | Anthropic: seconds to wait for one response |
| `ANTHROPIC_EFFORT` | `medium` | Anthropic: `low`, `medium`, `high`, `xhigh` or `max`. Set it to an empty string for a model that doesn't accept `effort`. |
| `CDD_WEB_PROVIDERS` | the value of `LLM_PROVIDER` | Streamlit app: comma-separated providers the sidebar offers |
| `ENVIRONMENT` | `local` | validated (`local`, `dev`, `gcp`, `production`), but doesn't change the provider |

**Retries.** Ollama requests are retried on connection errors, HTTP 429 and 5xx. A read timeout is *not* retried, so a slow model still fails once after `OLLAMA_TIMEOUT`, as before. Anthropic requests use the SDK's own retries: 408, 409, 429, 5xx, connection errors and timeouts, honouring `retry-after`.

**Errors** name the provider and the exception type, for example `Ollama ReadTimeout: no response within 120 s` or `Anthropic AuthenticationError 401: invalid x-api-key`, followed by a hint for that provider.

## Setup and running

These steps were run on macOS with Python 3.11. The Docker and GCP steps under [Deployment](#deployment) have not been run.

### Prerequisites

- Python 3.10 or newer (the code uses `X | None` syntax and `sys.stdlib_module_names`)
- `git`, used by the Streamlit app's GitHub input
- For the LLM features only (`chat`, `explain`, Fix Suggestions, AI Assistant): either [Ollama](https://ollama.com), or an Anthropic API account (an `ANTHROPIC_API_KEY`, or a sign-in with the [`ant` CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart))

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

### LLM features with Ollama (default)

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
export OLLAMA_TIMEOUT=600          # seconds; raise it on a machine where the model runs slowly
```

Without Ollama running, `chat` and `explain` still retrieve context, but the LLM call fails, after 2 retries, with `Ollama ConnectError: All connection attempts failed (after 3 attempts)`.

### LLM features with Anthropic (Claude)

```bash
ant auth login                    # browser sign-in; or: export ANTHROPIC_API_KEY=...
export LLM_PROVIDER=anthropic
export ANTHROPIC_MODEL=claude-opus-5-5   # the default; any model your account can use
cdd explain test_circular_project --cycle-id 1
```

For the Streamlit app, set the key (or sign in) in the shell that runs `streamlit`, with `LLM_PROVIDER=anthropic`, or with `CDD_WEB_PROVIDERS=ollama,anthropic` to choose in the sidebar. Without credentials the call fails with `Anthropic TypeError: "Could not resolve authentication method. …"`. This block has not been run against the real API: the Anthropic provider is tested only offline (fake clients, and the real SDK against a mock HTTP transport). [docs/provider-comparison.md](docs/provider-comparison.md) has a measured `cdd explain` run with Ollama and the command for adding the Anthropic run.

### Retrieval index (recommended)

Build the LangChain + ChromaDB index once. From then on chat, `cdd explain` and the Streamlit app use it automatically:

```bash
python -m src.database.build_chroma_index       # writes persistent_db/chroma/; re-running skips a complete index
cdd explain test_circular_project --cycle-id 1  # prints "Knowledge-base index: 42,660 chunks ... (ef_search 500, ...)"
```

Without the index, retrieval uses the numpy backend and prints:

```
[RAG] Using the numpy backend: no knowledge-base index at …/persistent_db/chroma. For the langchain backend, run: python -m src.database.build_chroma_index
```

Optional settings:

```bash
export RAG_BACKEND=numpy                        # or langchain: choose explicitly instead of automatically
export RAG_CHROMA_DIR=/path/to/chroma           # where the index lives; default persistent_db/chroma
export RAG_HNSW_EF_SEARCH=200                   # HNSW candidate list size, default 500; no rebuild needed
python -m src.database.precompute_embeddings    # numpy backend only: embed all 42,660 chunks into code_embeddings.pkl
```

`--rebuild` deletes and rebuilds the index. Build times, disk sizes, query latency, how often the two backends return the same chunks, and the `ef_search` tuning are measured in [docs/rag-backend-comparison.md](docs/rag-backend-comparison.md).

### Web UI

```bash
streamlit run src/web/streamlit_app.py    # http://localhost:8501
```

### API

```bash
uvicorn src.web.app:app --reload          # http://localhost:8000, docs at /docs
curl -F "file=@project.zip" http://localhost:8000/analyze
```

### Tests

```bash
pytest                                   # 102 tests; no Ollama, API key, network or model download needed
```

## Deployment

All deployment files target the Streamlit app. Both compose files pass `docker compose config`, but no image has been built or deployed while writing this README.

### Docker Compose (root `docker-compose.yml`)

- `ollama`: the `ollama/ollama` image on port 11434, with an NVIDIA GPU reservation and a persistent `ollama_data` volume.
- `cdd`: built from the root `Dockerfile` and published on port 8501, with an NVIDIA GPU reservation. It sets `OLLAMA_HOST=http://ollama:11434` and `CDD_LOCAL_ROOT=/app/project_to_analyze`; `./project_to_analyze` is mounted there read-only.
- The root `Dockerfile` starts from `nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04` with Python 3.11. It installs CUDA builds of PyTorch, copies `src/`, `knowledge_base/` and `persistent_db/`, and runs Streamlit with a health check on `/_stcore/health`.

```bash
docker compose up -d
docker compose exec ollama ollama pull codellama:13b
# open http://localhost:8501
```

Both services reserve an NVIDIA GPU, so this setup expects a host with the NVIDIA Container Toolkit. Helper scripts: `start.sh` (starts Ollama, pulls `codellama:13b`, builds the app), `run.sh <cdd args>` (runs the CLI inside the container) and `stop.sh`.

### Google Cloud (`deploy.sh`)

`deploy.sh` uses the project configured in `gcloud` and offers three options:

1. **Cloud Run:** `gcloud builds submit` to `gcr.io/$PROJECT_ID/circular-dependency-detective`, then `gcloud run deploy` in `us-central1` with 4 GiB of memory, 2 vCPUs, port 8501, a 3600 s timeout and `--allow-unauthenticated`.
   - No Ollama runs on Cloud Run. The script asks for the URL of an Ollama server the service can reach; leave it blank for analysis only.
   - It sets `CDD_LOCAL_ROOT`.
2. **Compute Engine:** creates an `n1-standard-4` VM (`cdd-vm`, `us-central1-a`) with Ubuntu 22.04, one NVIDIA T4, a 50 GB disk and `deploy/gcp-startup.sh` as its startup script. It opens TCP 8501 to `0.0.0.0/0`.
   - The startup script installs Docker and clones the repository to `/opt/cdd`.
   - Once the NVIDIA driver and container toolkit are installed (by hand, [GCP_DEPLOYMENT.md](GCP_DEPLOYMENT.md) Step 3), it runs `docker compose up` and pulls the model. Re-run it with `sudo google_metadata_script_runner startup`.
3. **Build and push the image only.**

### Older files in `deploy/`

`deploy/Dockerfile` (a `python:3.11-slim` image whose default command is the CLI's `--help`), `deploy/docker-compose.yml` (Ollama, ChromaDB and the CLI image) and `deploy/gcp/startup.sh` come from an earlier setup. The application never connects to that ChromaDB server; the langchain backend uses Chroma embedded in the process, with its index on disk in `persistent_db/chroma/`. `deploy/gcp/startup.sh` clones this repository and starts that older stack; nothing else in the repo calls it.

## Project structure

```
src/
├── cli.py              # Typer CLI (cdd)
├── chat.py             # RAG + LLM chat session
├── fixer.py            # LLM-generated import fixes
├── parser/             # AST import extraction, module resolution, code chunking
├── graph/              # Dependency graph and SCC cycle detection
├── scoring/            # 0–100 severity scoring
├── rag/                # Retriever interface; numpy and LangChain/Chroma backends
├── knowledge/          # Pattern schemas and YAML loader
├── llm/                # LLM providers (Ollama, Anthropic) and factory
├── explainer/          # Prompt templates for cycle explanations
├── visualization/      # Standalone HTML graph
├── database/           # Builds the Django chunk corpus, its embeddings and the Chroma index
└── web/                # Streamlit app and FastAPI stub
knowledge_base/patterns/  # 37 refactoring pattern YAML files
persistent_db/            # Pickled Django code chunks + metadata; chroma/ is built here, not committed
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
- `from pkg import name` adds an edge to `pkg/name.py` whenever that file exists, even if `pkg/__init__.py` defines its own `name` (then Python never imports the submodule).
- Each strongly connected component is reported as one cycle with one example chain. A large component may contain several distinct loops, and they are not listed separately.
- Imports inside functions are flagged (`local`) but still count as runtime edges for severity.

**LLM and RAG**
- numpy backend (used when no index is built, or with `RAG_BACKEND=numpy`): without `persistent_db/code_embeddings.pkl` (not committed), only 5,000 of the 42,660 Django chunks (an even spread) are searchable, and embedding them makes each process's first query take about 45–55 s on an Apple M3 CPU. With the file, a query over all 42,660 chunks took 0.4–0.5 s, because the stored vectors are converted to an array on every query ([measurements](docs/rag-backend-comparison.md)).
- numpy backend: `code_chunks.pkl` and `code_embeddings.pkl` are loaded with `pickle` on every run, so only use database files you trust. The langchain backend reads `code_chunks.pkl` only while building its index.
- langchain backend: the index is not in the repository. Building it took 418 s on an Apple M3 CPU and uses 509 MB in `persistent_db/chroma/`. The Docker image includes it only if it was built before `docker build`, and nothing builds it on deployment.
- langchain backend: Chroma's HNSW search is approximate. On 10 test queries, its top 10 Django chunks included 96–97% of the exact top 10 at the default `ef_search` 500 (5 runs), against 86–91% at Chroma's default of 100. The `max_chunks` sampling that `chat` asks for applies only to the numpy backend; the langchain backend always searches the whole index.
- On a machine with little free memory, a large model can be slower than the default 120 s `OLLAMA_TIMEOUT`; the error then shows as `Ollama ReadTimeout`. Raise the timeout or use a smaller model.
- The Anthropic provider has not been called against the real API yet; it is covered by offline tests only.
- With the Anthropic provider, the prompts, which include your project's source code and the retrieved Django chunks, are sent to Anthropic's API, and each call is billed to the account behind the key. Use Ollama for code that must stay on your machine.
- The Anthropic SDK retries timeouts, so a request that keeps timing out can take up to `ANTHROPIC_TIMEOUT` × (`LLM_MAX_RETRIES` + 1) before it fails.
- Anthropic replies are capped at 16,000 output tokens. A reply that hits the cap is used as it is; `cdd explain` shows `stop: max_tokens` in that case.
- The models that get refusal fallbacks are a fixed list in `src/llm/claude.py`; other models are called without them.
- The auto-fixer replaces whole files with the LLM's output, so it only handles files up to 5,000 characters. A reply that isn't valid Python is refused, but a valid one is written as-is: review the diff first. The "Extract Interface" and "Merge Modules" strategies produce no fixes.

**Web UI and API**
- Neither the Streamlit app nor the API has authentication or rate limiting. A public deployment lets anyone run analyses, clone from the allowed hosts and use the LLM providers the server allows, which with Anthropic means spending from the deployment's API account. `CDD_WEB_PROVIDERS` and the fixed Anthropic model limit what a visitor can choose, not how often they can call it.
- The graph page loads vis-network from unpkg, so it needs an internet connection.

**Project hygiene**
- No code loads `.env` files; the variables in `.env.example` must be exported in the shell.
- `docker-compose.yml` and `deploy.sh` configure only Ollama. To use Anthropic there, add `LLM_PROVIDER` and `ANTHROPIC_API_KEY` to the service's environment (from a secret store, not the image).
- The Dockerfile, compose files and GCP scripts have only been checked statically (`bash -n`, `docker compose config`); no image has been built and nothing has been deployed while writing this README.
- The older docs (`GCP_DEPLOYMENT.md`, `DEPLOYMENT_QUICKSTART.md`, `GPU_OPTIMIZATION.md`, `GPU_SETUP_SUMMARY.md`, `DOCKER_INSTRUCTIONS.md`, `docs/architecture.txt`) carry a note pointing here; their claims that contradicted the code were corrected, but they were not rewritten.
