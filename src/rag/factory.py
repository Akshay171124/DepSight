"""Pick the RAG backend.

RAG_BACKEND=numpy or langchain chooses one. Unset, it is langchain when a complete
knowledge-base index exists (built by `python -m src.database.build_chroma_index`),
and numpy otherwise.
"""
import os
from pathlib import Path

from .base import Retriever

BACKENDS = ("numpy", "langchain")
PATTERNS_DIR = Path(__file__).parent.parent.parent / "knowledge_base" / "patterns"
_fallback_noted = False  # print the numpy fallback line once per process


def _langchain_index_status() -> tuple[bool, str]:
    try:
        from .langchain_kb import index_status
        return index_status()
    except ImportError:
        return False, "langchain-chroma is not installed (pip install -r requirements.txt)"


def resolve_backend(backend: str | None = None) -> str:
    name = (backend or os.getenv("RAG_BACKEND") or "").strip().lower()
    if name:
        if name not in BACKENDS:
            raise ValueError(f"Unknown RAG backend {name!r}; use one of: {', '.join(BACKENDS)}")
        return name

    usable, reason = _langchain_index_status()
    if usable:
        return "langchain"
    global _fallback_noted
    if not _fallback_noted:
        _fallback_noted = True
        print(f"[RAG] Using the numpy backend: {reason}. "
              "For the langchain backend, run: python -m src.database.build_chroma_index")
    return "numpy"


def get_retriever(
    load_persistent_db: bool = True,
    max_persistent_chunks: int = 0,
    backend: str | None = None,
) -> Retriever:
    """A retriever for chat, explain and the Streamlit app.

    backend (or RAG_BACKEND) chooses; unset, see resolve_backend.
    numpy:     in-memory embeddings; the Django knowledge base comes from
               persistent_db/code_chunks.pkl (5,000 chunks embedded on first
               query unless code_embeddings.pkl exists).
    langchain: LangChain + Chroma; the knowledge base is the persistent index
               built by `python -m src.database.build_chroma_index`.
    """
    name = resolve_backend(backend)
    if name == "langchain":
        try:
            from .langchain_kb import LangChainRAG
        except ImportError as e:
            raise ImportError(
                f"RAG_BACKEND=langchain needs langchain-chroma and langchain-huggingface ({e}); "
                "run: pip install -r requirements.txt"
            ) from e
        return LangChainRAG(load_persistent_db=load_persistent_db, max_persistent_chunks=max_persistent_chunks)

    from .dual_kb import DualKnowledgeRAG
    return DualKnowledgeRAG(load_persistent_db=load_persistent_db, max_persistent_chunks=max_persistent_chunks)


def create_rag_with_persistent_db(
    load_patterns: bool = True,
    max_chunks: int = 0,  # numpy backend: 0 = all 42,660 chunks
    backend: str | None = None,
) -> Retriever:
    """A retriever with the knowledge base loaded and the patterns indexed."""
    rag = get_retriever(load_persistent_db=True, max_persistent_chunks=max_chunks, backend=backend)
    if load_patterns and PATTERNS_DIR.exists():
        from ..knowledge.loader import PatternLoader
        patterns = PatternLoader(PATTERNS_DIR).load_all()
        rag.index_patterns(patterns)
        print(f"✅ Loaded {len(patterns)} refactoring patterns")

    stats = rag.get_stats()
    print(f"\n📊 RAG Database Summary ({rag.backend_name}):")
    print(f"   • Knowledge base: {stats['persistent_chunks_loaded']:,} / {stats['persistent_chunks_available']:,} chunks loaded")
    print(f"   • Patterns: {stats['patterns']}")
    print(f"   • Total searchable entries: {stats['total_entries']:,}\n")
    return rag
