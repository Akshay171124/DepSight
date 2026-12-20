"""Offline tests for the RAG backends (RAG_BACKEND=numpy|langchain).

Both backends get the same fake embedding (a hashed bag of words), so no model
is downloaded and their results can be compared exactly.
"""
import hashlib
import pickle
import re
import sys

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

from src.knowledge.loader import PatternLoader
from src.parser.chunker import ChunkType, CodeChunk
from src.rag import langchain_kb
from src.rag.base import chunk_key
from src.rag.dual_kb import DualKnowledgeRAG
from src.rag.factory import get_retriever, resolve_backend
from src.rag.langchain_kb import LangChainRAG, chunk_to_metadata, metadata_to_chunk
from src.database.build_chroma_index import build_index

PATTERNS = PatternLoader(__import__("pathlib").Path(__file__).parent.parent / "knowledge_base" / "patterns").load_all()
DIM = 256


def embed(text: str) -> list[float]:
    v = np.zeros(DIM)
    for word in re.findall(r"[a-z_]+", text.lower()):
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    n = np.linalg.norm(v)
    return (v / n if n else v).tolist()


class FakeEmbeddings(Embeddings):
    """LangChain embeddings for the langchain backend; counts what it embeds."""

    def __init__(self):
        self.documents_embedded = 0

    def embed_documents(self, texts):
        self.documents_embedded += len(texts)
        return [embed(t) for t in texts]

    def embed_query(self, text):
        return embed(text)


class FakeEncoder:
    """The same embedding for the numpy backend's EmbeddingModel interface."""

    def encode(self, texts, show_progress=False, batch_size=None):
        return np.array([embed(t) for t in texts])

    def encode_single(self, text):
        return np.array(embed(text))


TOPICS = ["user login session", "order payment invoice", "template render html",
          "database query migration", "cache timeout expire", "form field validation",
          "url route resolver", "signal handler dispatch", "admin site register"]


def kb_chunk(i: int) -> CodeChunk:
    topic = TOPICS[i % len(TOPICS)]
    return CodeChunk(
        chunk_id=f"kb{i}", chunk_type=ChunkType.FUNCTION,
        file_path=f"/tmp/repo/django/{topic.split()[0]}/mod{i}.py",
        start_line=10 * i + 1, end_line=10 * i + 8,
        source_code=f"def f{i}():\n    # {topic} " + " ".join([f"{'abcdefghij'[i % 10]}{'klmnopqrst'[i // 10]}word"] * (i % 5 + 1)) + f"\n    return {i}",
        name=f"f{i}", docstring=f"Handles {topic}." if i % 2 else None,
        imports_from=[f"django.{topic.split()[0]}"], context_header=f"# django {topic}",
        source="persistent_db",
    )


def project_chunk(i: int, text: str) -> CodeChunk:
    return CodeChunk(chunk_id=f"p{i}", chunk_type=ChunkType.CLASS, file_path=f"app/m{i}.py",
                     start_line=1, end_line=20, source_code=text, name=f"C{i}",
                     context_header=f"# app module {i}")


PROJECT = [project_chunk(0, "class User: login session token"),
           project_chunk(1, "class Order: payment invoice total"),
           project_chunk(2, "class Report: render template html")]
KB = [kb_chunk(i) for i in range(40)]


@pytest.fixture
def corpus(tmp_path):
    """A persistent_db folder with a small code_chunks.pkl, like the real one."""
    db = tmp_path / "persistent_db"
    db.mkdir()
    with open(db / "code_chunks.pkl", "wb") as f:
        pickle.dump(KB, f)
    (db / "metadata.json").write_text('{"repo_url": "https://github.com/django/django"}')
    return db


@pytest.fixture
def index(corpus, tmp_path):
    fake = FakeEmbeddings()
    result = build_index(db_path=corpus, persist_dir=tmp_path / "chroma", batch_size=7, embeddings=fake)
    return tmp_path / "chroma", result, fake


def numpy_rag(kb=KB) -> DualKnowledgeRAG:
    rag = DualKnowledgeRAG(load_persistent_db=False)
    rag.encoder = FakeEncoder()
    rag._persistent_chunks = list(kb)
    rag._persistent_embeddings = FakeEncoder().encode([c.to_embedding_text() for c in kb]).tolist()
    rag._persistent_total = len(kb)
    return rag


# ----------------------------------------------------------------------------- selection

# tests/conftest.py clears RAG_BACKEND and points RAG_CHROMA_DIR at an empty folder.

def fallback_lines(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith("[RAG] Using the numpy backend")]


def test_explicit_backend_selection(monkeypatch):
    monkeypatch.setenv("RAG_BACKEND", " LangChain ")
    assert resolve_backend() == "langchain"
    monkeypatch.setenv("RAG_BACKEND", "numpy")
    assert resolve_backend() == "numpy"
    monkeypatch.setenv("RAG_BACKEND", "faiss")
    with pytest.raises(ValueError, match="Unknown RAG backend 'faiss'"):
        resolve_backend()


def test_factory_builds_langchain_backend(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_BACKEND", "langchain")
    monkeypatch.setenv("RAG_CHROMA_DIR", str(tmp_path / "none"))
    monkeypatch.setattr(langchain_kb, "make_embeddings", lambda: FakeEmbeddings())
    rag = get_retriever(load_persistent_db=False)
    assert isinstance(rag, LangChainRAG) and rag.persist_dir == tmp_path / "none"
    assert isinstance(get_retriever(load_persistent_db=False, backend="numpy"), DualKnowledgeRAG)


def test_default_is_langchain_when_a_complete_index_exists(index, monkeypatch, capsys):
    persist_dir, _, _ = index
    monkeypatch.setenv("RAG_CHROMA_DIR", str(persist_dir))
    monkeypatch.setattr(langchain_kb, "make_embeddings", lambda: FakeEmbeddings())
    assert resolve_backend() == "langchain"
    rag = get_retriever()
    assert isinstance(rag, LangChainRAG) and rag.get_stats()["persistent_chunks_loaded"] == 40
    assert fallback_lines(capsys.readouterr().out) == []

    monkeypatch.setenv("RAG_BACKEND", "numpy")  # an explicit choice still wins
    assert isinstance(get_retriever(load_persistent_db=False), DualKnowledgeRAG)


def test_default_falls_back_to_numpy_without_an_index(capsys):
    assert resolve_backend() == "numpy"
    assert isinstance(get_retriever(load_persistent_db=False), DualKnowledgeRAG)
    lines = fallback_lines(capsys.readouterr().out)
    assert len(lines) == 1  # one line, once per process
    assert "no knowledge-base index at" in lines[0]
    assert "python -m src.database.build_chroma_index" in lines[0]


def test_default_falls_back_to_numpy_with_an_incomplete_index(index, monkeypatch, capsys):
    persist_dir, _, _ = index
    langchain_kb.chroma_client(persist_dir).get_collection(langchain_kb.KB_COLLECTION).delete(ids=["dj000000"])
    monkeypatch.setenv("RAG_CHROMA_DIR", str(persist_dir))
    assert resolve_backend() == "numpy"
    [line] = fallback_lines(capsys.readouterr().out)
    assert "is incomplete (39 of 40 chunks)" in line


def test_default_falls_back_to_numpy_without_chromadb(index, monkeypatch, capsys):
    persist_dir, _, _ = index
    monkeypatch.setenv("RAG_CHROMA_DIR", str(persist_dir))
    monkeypatch.setitem(sys.modules, "chromadb", None)  # import chromadb now raises ImportError
    assert resolve_backend() == "numpy"
    [line] = fallback_lines(capsys.readouterr().out)
    assert "langchain-chroma is not installed" in line


@pytest.mark.filterwarnings("ignore:legacy embedding function config:DeprecationWarning")
def test_ef_search_setting_is_applied_to_the_index(index, monkeypatch, capsys):
    persist_dir, _, _ = index

    def stored_ef_search():
        col = langchain_kb.chroma_client(persist_dir).get_collection(langchain_kb.KB_COLLECTION)
        return col.configuration["hnsw"]["ef_search"]

    assert stored_ef_search() == langchain_kb.DEFAULT_EF_SEARCH  # the build uses the default
    monkeypatch.setenv("RAG_HNSW_EF_SEARCH", "64")
    LangChainRAG(persist_dir=persist_dir, embeddings=FakeEmbeddings())
    assert stored_ef_search() == 64 and "ef_search 64" in capsys.readouterr().out
    for bad in ("0", "-5", "many"):
        monkeypatch.setenv("RAG_HNSW_EF_SEARCH", bad)
        with pytest.raises(ValueError, match="RAG_HNSW_EF_SEARCH"):
            langchain_kb.ef_search()


def test_chunk_round_trips_through_chroma_metadata():
    for chunk in (KB[0], KB[1]):
        meta = chunk_to_metadata(chunk)
        assert all(isinstance(v, (str, int)) for v in meta.values())  # Chroma metadata types
        assert metadata_to_chunk(meta) == chunk


# ----------------------------------------------------------------------------- persistent index

def test_build_once_then_reuse_without_reembedding(index, corpus):
    persist_dir, result, fake = index
    assert result == {"chunks": 40, "seconds": result["seconds"], "built": True}
    assert fake.documents_embedded == 40  # written in batches of 7

    again = FakeEmbeddings()
    assert build_index(db_path=corpus, persist_dir=persist_dir, embeddings=again)["built"] is False
    assert again.documents_embedded == 0

    rebuilt = FakeEmbeddings()
    assert build_index(db_path=corpus, persist_dir=persist_dir, rebuild=True, embeddings=rebuilt)["chunks"] == 40
    assert rebuilt.documents_embedded == 40


def test_query_time_reads_no_pickle_and_embeds_no_corpus(index, monkeypatch):
    persist_dir, _, _ = index

    def no_pickle(*a, **k):
        raise AssertionError("pickle must not be read at query time")

    monkeypatch.setattr(pickle, "load", no_pickle)
    monkeypatch.setattr(pickle, "loads", no_pickle)
    fake = FakeEmbeddings()
    rag = LangChainRAG(persist_dir=persist_dir, embeddings=fake)
    ctx = rag.retrieve("order payment invoice", n_code=5, n_patterns=0)

    assert fake.documents_embedded == 0  # the 40 corpus chunks come from the index
    assert rag.get_stats()["persistent_chunks_loaded"] == 40
    assert ctx.from_persistent_db == 5
    assert all(c.source == "persistent_db" and "order payment invoice" in c.source_code for c in ctx.code_chunks)


def test_missing_index_searches_project_and_patterns_only(tmp_path, capsys):
    rag = LangChainRAG(persist_dir=tmp_path / "absent", embeddings=FakeEmbeddings())
    assert "no knowledge-base index at" in capsys.readouterr().out
    rag.index_code_chunks(PROJECT)
    rag.index_patterns(PATTERNS)
    ctx = rag.retrieve("order payment", n_code=2, n_patterns=2)
    assert ctx.from_persistent_db == 0 and len(ctx.code_chunks) == 2 and len(ctx.refactoring_patterns) == 2


def test_incomplete_index_is_not_used(index, capsys):
    persist_dir, _, _ = index
    col = langchain_kb.chroma_client(persist_dir).get_collection(langchain_kb.KB_COLLECTION)
    col.delete(ids=["dj000000"])  # as if a build had been interrupted
    rag = LangChainRAG(persist_dir=persist_dir, embeddings=FakeEmbeddings())
    assert "incomplete" in capsys.readouterr().out
    assert rag.get_stats()["persistent_chunks_loaded"] == 0


def test_reindexing_project_replaces_it(tmp_path):
    rag = LangChainRAG(load_persistent_db=False, embeddings=FakeEmbeddings())
    rag.index_code_chunks(PROJECT)
    rag.index_code_chunks(PROJECT[:1])
    assert rag.get_stats()["user_chunks"] == 1
    assert [c.name for c in rag.retrieve("anything", n_code=5, n_patterns=0).code_chunks] == ["C0"]


# ----------------------------------------------------------------------------- same interface, same results

QUERIES = ["user login session", "order payment invoice total", "render template html",
           "database migration query", "circular import between models and services"]


def same_ranking(query, items_a, items_b, key, text):
    """Both rankings have the same score at every position, and the same items for each
    score, except possibly the lowest score in the list (a cut-off can split a tie)."""
    q = np.array(embed(query))

    def scored(items):
        return [(round(float(np.dot(q, embed(text(i)))), 6), key(i)) for i in items]

    a, b = scored(items_a), scored(items_b)
    assert [s for s, _ in a] == [s for s, _ in b], query
    last = a[-1][0] if a else None
    for score in {s for s, _ in a} - {last}:
        assert {k for s, k in a if s == score} == {k for s, k in b if s == score}, query


@pytest.mark.parametrize("min_from_kb", [0, 2])
def test_backends_return_the_same_results(index, min_from_kb):
    persist_dir, _, _ = index
    lc = LangChainRAG(persist_dir=persist_dir, embeddings=FakeEmbeddings())
    np_rag = numpy_rag()
    for rag in (lc, np_rag):
        rag.index_code_chunks(PROJECT)
        rag.index_patterns(PATTERNS)

    for query in QUERIES:
        a = np_rag.retrieve(query, n_code=6, n_patterns=3, min_from_kb=min_from_kb)
        b = lc.retrieve(query, n_code=6, n_patterns=3, min_from_kb=min_from_kb)
        same_ranking(query, a.code_chunks, b.code_chunks, chunk_key, lambda c: c.to_embedding_text())
        same_ranking(query, a.refactoring_patterns, b.refactoring_patterns,
                     lambda p: p.pattern_id, lambda p: p.to_embedding_text())
        assert (a.from_user_project, a.from_persistent_db) == (b.from_user_project, b.from_persistent_db)


def test_citations_render_for_langchain_results(index):
    persist_dir, _, _ = index
    rag = LangChainRAG(persist_dir=persist_dir, embeddings=FakeEmbeddings())
    rag.index_patterns(PATTERNS)
    html = rag.retrieve("cache timeout expire", n_code=2, n_patterns=1).to_streamlit_display()
    assert "https://github.com/django/django/blob/main/" in html and "(Django KB)" in html
    assert "knowledge_base/patterns/" in html
