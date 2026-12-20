# LLM provider comparison: `cdd explain`

One run of `cdd explain test_circular_project` (cycle 1, the default) per model. Only the Ollama run has been made so far; see [Anthropic: not measured](#anthropic-not-measured). Everything below was measured on the machine and date shown; it is a single sample, not a benchmark, and says nothing about other prompts, models or hardware.

## Setup

| | |
|---|---|
| Machine | Apple M3, 16 GB RAM, macOS 27.3, CPU embeddings (no CUDA) |
| Software | Python 3.11.14, anthropic SDK 2.23.0, Ollama 0.40.24 |
| Command | `COLUMNS=10000 TERM=dumb cdd explain test_circular_project` |
| Prompt | Built the same way for every run: same cycle, same retrieval settings, same system prompt and template (`src/explainer/generator.py`). The `[RAG]` lines in each raw output show what was retrieved. |

**How the numbers were taken:**
- *Wall clock* is the whole command: graph building, embedding 5,000 Django chunks on the CPU, retrieval and the LLM call.
- *LLM call* is `LLMResponse.latency_s`, the time spent in `generate()`, retries included. The run used the default `LLM_MAX_RETRIES=2`.
- *Input / output tokens* are what each provider reported: Ollama's `prompt_eval_count` / `eval_count`, Anthropic's `usage.input_tokens` / `usage.output_tokens`. The two providers use different tokenizers, so their counts would not be directly comparable.
- `cdd explain` prints all of these on its last line.
- `OLLAMA_TIMEOUT` was raised to 900 s for the Ollama run because on this machine the call takes longer than the default 120 s (317.8 s here). With the default, the same command ends with `Ollama ReadTimeout: no response within 120 s` (checked: 182 s wall clock, one attempt).

## Results

| Provider | Model | Settings | Exit | Wall clock | LLM call | Input tokens | Output tokens | Stop reason | Correct? (reviewer judgement) |
|---|---|---|---|---|---|---|---|---|---|
| Ollama | `codellama:13b` | `LLM_PROVIDER=ollama OLLAMA_MODEL=codellama:13b OLLAMA_TIMEOUT=900` | 0 | 389.6 s | 317.8 s | 3,210 | 436 | `stop` | **No.** (1) Says `models/user.py` and `services/order_service.py` "import each other"; neither imports the other (they are linked only through other files). (2) The fix moves one import in `models/user.py` to the bottom of the file; that import is still there, so the edge remains (checked: with the fix applied to a copy, `cdd analyze` still finds all 29 imports and the same 8-file cycle, score 52.6). (3) Doesn't mention the other files or loops in the cycle (e.g. `utils/formatter.py` ↔ `utils/validator.py`, `services/order_service.py` ↔ `services/payment_service.py`). The pattern it cites, "Reorganize Import Order to Break Cycle", does exist (`knowledge_base/patterns/import_reorganization.yaml`). |
| Anthropic | `claude-opus-5-5` | `LLM_PROVIDER=anthropic` | not run | — | — | — | — | — | — |
| Anthropic | `claude-sonnet-5-5` | `LLM_PROVIDER=anthropic ANTHROPIC_MODEL=claude-sonnet-5-5` | not run | — | — | — | — | — | — |

**Correct?** is a reviewer's judgement, not a measurement: here, Claude Code reading the answer against the sample project's code. An answer counts as correct only if (1) every import relationship it states exists in the code, and (2) its recommended fix, applied as described, would make `cdd analyze` stop reporting the cycle. Cycle 1 is one strongly connected component of 8 files and 17 import edges (`cdd analyze test_circular_project -v` lists them); `models/user.py → services/user_service.py → models/user.py` is only the example loop the tool prints.

## Anthropic: not measured

The Anthropic runs (`claude-opus-5-5`, the default, and `claude-sonnet-5-5`) were not made: no Console account with API credits was available when this was written. Nothing in this document describes Claude's output, latency, token use or correctness. The provider itself is covered by offline tests (`tests/test_providers.py`): fake clients, and the real SDK against a mock HTTP transport. Without credentials, `cdd explain` fails before any request is sent: `Anthropic TypeError: "Could not resolve authentication method. …"`.

To add the measurement, with an account that has credits:

```bash
ant auth login                      # or: export ANTHROPIC_API_KEY=...
LLM_PROVIDER=anthropic COLUMNS=10000 TERM=dumb cdd explain test_circular_project
LLM_PROVIDER=anthropic ANTHROPIC_MODEL=claude-sonnet-5-5 COLUMNS=10000 TERM=dumb cdd explain test_circular_project
```

Then fill each row from the last line of its output, grade it with the rule above, and add its full output as a section below.

## Raw output: Ollama (`codellama:13b`)

Finished at 2026-12-20T15:36:10Z. The stdout of `cdd explain`, unedited except that 5 progress-spinner lines were removed.

````text
Analyzing Cycle 1: models/user.py → services/user_service.py → models/user.py

💻 Using CPU (no GPU detected)
📚 Found persistent database: 42,660 chunks from https://github.com/django/django
Loading code chunks from persistent database...
  Loaded 42,660 chunks from disk
  Loading ALL 42,660 chunks
  No pre-computed embeddings found, will compute on first query
✅ Persistent database loaded: 42,660 chunks ready
Loading embedding model: all-MiniLM-L6-v2 on cpu...
✅ Embedding model loaded on cpu
✅ Indexed 46 user project chunks
⚠️ Computing embeddings for 5,000 chunks (spread across 42,660 for speed); the rest will not be searched...
[RAG] Searching: 46 user chunks, 5000 persistent chunks
[RAG] Retrieved: 10 from user, 0 from knowledge base

Explanation:


Root Cause Analysis:
The circular dependency is caused by the import statements in the `models/user.py` and `services/order_service.py` files. These files import each other, creating a cycle.

Impact Assessment:
The circular dependency has a high severity rating because it can cause a variety of issues, including:

* ImportError: The interpreter throws an ImportError when it encounters a circular import.
* AttributeError: The interpreter throws an AttributeError when it encounters a circular import.
* RuntimeError: The interpreter throws a RuntimeError when it encounters a circular import.

The circular dependency also has a high coupling density, which means that the code is highly coupled and changes in one module can have a ripple effect on other modules.

Recommended Fix:
To break the cycle, we need to reorganize the import statements in the `models/user.py` and `services/order_service.py` files. We can use the "Reorganize Import Order to Break Cycle" pattern from the Knowledge Base Sources.

Step-by-Step Plan:

1. Identify which module should have import moved. In this case, it is the `models/user.py` file.
2. Ensure the import is only used in functions (not class bodies).
3. Move the import statement to the bottom of the file.
4. Test that both modules can be imported.
5. Document why import is at bottom (add comment).

Verification Steps:

1. Run the code and verify that the circular dependency is broken.
2. Test that the code still works as expected.
3. Verify that the code is still following the principles of clean architecture.

Conclusion:
Breaking the circular dependency is a critical step in refactoring the code. By using the "Reorganize Import Order to Break Cycle" pattern, we can simplify the code and make it easier to maintain.

Ollama · codellama:13b · LLM call 317.8 s · 3,210 input / 436 output tokens · stop: stop
````
