"""Tests for CycleExplainer (the code path behind `cdd explain`)."""
import hashlib
from pathlib import Path

import numpy as np

from src.graph.builder import DependencyGraphBuilder
from src.graph.analyzer import CycleAnalyzer
from src.parser.chunker import StructureAwareChunker, CodeChunk, ChunkType
from src.knowledge.loader import PatternLoader
from src.rag.dual_kb import DualKnowledgeRAG
from src.llm.base import BaseLLM, LLMResponse
from src.explainer.generator import CycleExplainer


PATTERNS_DIR = Path(__file__).parent.parent / "knowledge_base" / "patterns"


class FakeEncoder:
    """Deterministic stand-in for EmbeddingModel, so tests need no model download."""

    def encode(self, texts, batch_size=None, show_progress=False):
        return np.array([self.encode_single(t) for t in texts])

    def encode_single(self, text):
        digest = hashlib.sha256(text.encode()).digest()
        return np.frombuffer(digest, dtype=np.uint8).astype(np.float32)


class FakeLLM(BaseLLM):
    """Records the prompt instead of calling Ollama."""

    def __init__(self):
        self.prompts = []

    async def generate(self, prompt: str, system: str = "") -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(content="fake explanation", model="fake")


def test_explain_cycle_uses_rag_context(simple_cycle_project):
    """explain_cycle should retrieve project code and patterns and return the LLM output."""
    graph = DependencyGraphBuilder(simple_cycle_project).build()
    cycle = CycleAnalyzer(graph).find_all_cycles()[0]

    # Same steps as `cdd explain`: chunk only the files in the cycle.
    chunker = StructureAwareChunker()
    chunks = []
    for file in cycle.files:
        chunks.extend(chunker.chunk_file(simple_cycle_project / file))

    rag = DualKnowledgeRAG(use_chroma=False, load_persistent_db=False)
    rag.encoder = FakeEncoder()
    rag.index_code_chunks(chunks)
    rag.index_patterns(PatternLoader(PATTERNS_DIR).load_all())

    llm = FakeLLM()
    result = CycleExplainer(rag, llm).explain_cycle_sync(cycle)

    assert result == "fake explanation"
    prompt = llm.prompts[0]
    assert "module_a.py" in prompt and "module_b.py" in prompt
    # Project code from the cycle files made it into the prompt.
    assert "def func_a" in prompt or "def func_b" in prompt
    # At least one refactoring pattern was retrieved.
    assert "Knowledge Base Sources (Cite These" in prompt


def _kb_chunk(i: int) -> CodeChunk:
    return CodeChunk(
        chunk_id=f"kb::{i}",
        chunk_type=ChunkType.FUNCTION,
        file_path=f"django/mod_{i}.py",
        start_line=1,
        end_line=2,
        source_code=f"def kb_func_{i}():\n    return {i}",
        source="persistent_db",
    )


def test_retrieve_with_capped_persistent_embeddings(tmp_path):
    """When only part of the knowledge base is embedded on demand, retrieval must
    still work and must not cache the partial embeddings (they can't be matched
    back to code_chunks.pkl on the next load)."""
    rag = DualKnowledgeRAG(use_chroma=False, load_persistent_db=False)
    rag.encoder = FakeEncoder()
    rag.DEFAULT_PERSISTENT_DB = tmp_path  # keep the cache file out of the repo
    rag.MAX_ONDEMAND_EMBEDDINGS = 3
    rag._persistent_chunks = [_kb_chunk(i) for i in range(9)]
    rag._persistent_total = 9

    context = rag.retrieve("query", n_code=9, n_patterns=0)

    # The searchable subset is spread evenly across the corpus, not its first N chunks.
    retrieved = {c.chunk_id for c in context.code_chunks}
    assert retrieved == {"kb::0", "kb::3", "kb::6"}
    assert not (tmp_path / "code_embeddings.pkl").exists()


def test_full_persistent_embeddings_are_cached(tmp_path):
    """When every knowledge-base chunk is embedded, the embeddings are saved for reuse."""
    rag = DualKnowledgeRAG(use_chroma=False, load_persistent_db=False)
    rag.encoder = FakeEncoder()
    rag.DEFAULT_PERSISTENT_DB = tmp_path
    rag._persistent_chunks = [_kb_chunk(i) for i in range(3)]
    rag._persistent_total = 3

    rag.retrieve("query", n_code=3, n_patterns=0)

    assert (tmp_path / "code_embeddings.pkl").exists()
