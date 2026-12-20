"""LangChain + ChromaDB RAG backend (RAG_BACKEND=langchain).

The Django knowledge base is a persistent Chroma collection, built once with
`python -m src.database.build_chroma_index` and reused by every later run:
no re-embedding, and no pickle at query time. Each stored chunk carries its
full CodeChunk as JSON metadata, so it is rebuilt exactly from Chroma.

The analysed project's chunks and the refactoring patterns change per run, so
they go into in-memory Chroma collections for the session.

Embeddings: langchain-huggingface with the same model as the numpy backend
(sentence-transformers/all-MiniLM-L6-v2), so the two backends are comparable.
"""
import dataclasses
import json
import os
import uuid
import warnings
from pathlib import Path
from typing import Any, Callable, Optional

from .base import EMBEDDING_MODEL, RAGContext, Retriever, select_code_chunks
from ..knowledge.schemas import RefactoringPattern
from ..parser.chunker import ChunkType, CodeChunk

KB_COLLECTION = "django_code"
DEFAULT_CHROMA_DIR = Path(__file__).parent.parent.parent / "persistent_db" / "chroma"
BUILD_COMMAND = "python -m src.database.build_chroma_index"
# Cosine distance, so similarity = 1 - distance (as in the numpy backend).
COSINE = {"hnsw": {"space": "cosine"}}
# HNSW candidate-list size at query time for the knowledge base (Chroma's default is 100).
# Chosen by measuring recall@10 against exact search: docs/rag-backend-comparison.md.
DEFAULT_EF_SEARCH = 500


def ef_search() -> int:
    """The knowledge base's HNSW ef_search: RAG_HNSW_EF_SEARCH, or DEFAULT_EF_SEARCH."""
    raw = os.getenv("RAG_HNSW_EF_SEARCH", "").strip()
    if not raw:
        return DEFAULT_EF_SEARCH
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"RAG_HNSW_EF_SEARCH must be a positive integer, not {raw!r}")
    return int(raw)


def kb_configuration() -> dict:
    """Chroma configuration for the knowledge-base collection."""
    return {"hnsw": {"space": "cosine", "ef_search": ef_search()}}


def chroma_dir() -> Path:
    """Where the knowledge-base index lives: RAG_CHROMA_DIR, or persistent_db/chroma."""
    return Path(os.getenv("RAG_CHROMA_DIR") or DEFAULT_CHROMA_DIR)


def chroma_client(path: Optional[Path] = None):
    """A Chroma client with telemetry off: persistent at `path`, else in memory."""
    import chromadb
    from chromadb.config import Settings

    settings = Settings(anonymized_telemetry=False)
    if path is None:
        return chromadb.EphemeralClient(settings=settings)
    return chromadb.PersistentClient(path=str(path), settings=settings)


def _check_index(persist_dir: Path):
    """(collection, "") for a complete index built with EMBEDDING_MODEL, else (None, reason).

    Also sets the collection's ef_search. Chroma reads ef_search when it loads the
    HNSW index, which the first count() or query in a process does; a change made
    after that only applies from the next process. So it is set here, before the
    count, and every opener of the index goes through this function.
    """
    if not (persist_dir / "chroma.sqlite3").exists():
        return None, f"no knowledge-base index at {persist_dir}"
    client = chroma_client(persist_dir)
    try:
        collection = client.get_collection(KB_COLLECTION)
    except Exception:
        return None, f"{persist_dir} has no '{KB_COLLECTION}' collection"
    meta = collection.metadata or {}
    if meta.get("embedding_model") != EMBEDDING_MODEL:
        return None, (f"the index at {persist_dir} was built with {meta.get('embedding_model')!r}, "
                      f"not {EMBEDDING_MODEL!r}")
    want = ef_search()
    with warnings.catch_warnings():  # Chroma warns that the stored config has no embedding
        warnings.simplefilter("ignore", DeprecationWarning)  # function: LangChain embeds instead
        current = (collection.configuration or {}).get("hnsw", {}).get("ef_search")
    if current != want:  # stored with the collection: written only when it differs
        collection.modify(configuration={"hnsw": {"ef_search": want}})
    count = collection.count()
    if count != meta.get("num_chunks"):
        return None, f"the index at {persist_dir} is incomplete ({count:,} of {meta.get('num_chunks')} chunks)"
    return collection, ""


def index_status(persist_dir: Optional[Path] = None) -> tuple[bool, str]:
    """Whether a complete knowledge-base index exists, and if not, why.

    Needs chromadb (raises ImportError without it) but loads no embedding model.
    Like every opener, it applies the ef_search setting to the index (see _check_index).
    """
    collection, reason = _check_index(Path(persist_dir) if persist_dir else chroma_dir())
    return collection is not None, reason


def make_embeddings(device: Optional[str] = None):
    """HuggingFace embeddings with the numpy backend's model, device and batch size."""
    from langchain_huggingface import HuggingFaceEmbeddings

    if device is None:
        from .embeddings import EmbeddingModel
        device = EmbeddingModel(EMBEDDING_MODEL, device="auto").device  # CUDA if available, else CPU
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"batch_size": 256 if device == "cuda" else 32, "normalize_embeddings": True},
    )


def chunk_to_metadata(chunk: CodeChunk) -> dict:
    """Chroma metadata for a chunk: filterable location fields plus the whole chunk as JSON."""
    data = dataclasses.asdict(chunk)
    data["chunk_type"] = chunk.chunk_type.value
    data["file_path"] = str(chunk.file_path)
    return {
        "file_path": data["file_path"],
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "chunk": json.dumps(data),
    }


def metadata_to_chunk(metadata: dict, source: str = "persistent_db") -> CodeChunk:
    """Rebuild the CodeChunk stored by chunk_to_metadata."""
    data = json.loads(metadata["chunk"])
    data["chunk_type"] = ChunkType(data["chunk_type"])
    data["source"] = source
    return CodeChunk(**data)


class LangChainRAG(Retriever):
    """Retriever backed by LangChain's Chroma vector store."""

    backend_name = "langchain"

    def __init__(
        self,
        load_persistent_db: bool = True,
        max_persistent_chunks: int = 0,  # numpy-backend sampling; the index is always searched whole
        persist_dir: Optional[Path] = None,
        embeddings: Any = None,  # a LangChain Embeddings; tests pass a fake
    ):
        from langchain_chroma import Chroma

        self._Chroma = Chroma
        self.embeddings = embeddings or make_embeddings()
        self.persist_dir = Path(persist_dir) if persist_dir else chroma_dir()

        session = chroma_client()
        sid = uuid.uuid4().hex[:8]  # in-memory clients share a process; keep names unique
        self._user_store = Chroma(collection_name=f"project_{sid}", embedding_function=self.embeddings,
                                  client=session, collection_configuration=COSINE)
        self._pattern_store = Chroma(collection_name=f"patterns_{sid}", embedding_function=self.embeddings,
                                     client=session, collection_configuration=COSINE)
        self._user_chunks: dict[str, CodeChunk] = {}
        self._patterns: dict[str, RefactoringPattern] = {}

        self._kb_store = None
        self._kb_count = 0
        self.metadata: dict = {}
        if load_persistent_db:
            self._open_knowledge_base()

    # ------------------------------------------------------------------ knowledge base

    def _open_knowledge_base(self) -> bool:
        collection, reason = _check_index(self.persist_dir)
        if collection is None:
            # The build command also replaces an incomplete or outdated index.
            print(f"⚠️ Not using the knowledge base: {reason}. Build it with: {BUILD_COMMAND}. "
                  "Searching project code and patterns only.")
            return False
        meta = collection.metadata or {}
        self._kb_store = self._Chroma(collection_name=KB_COLLECTION, embedding_function=self.embeddings,
                                      client=chroma_client(self.persist_dir), create_collection_if_not_exists=False)
        self._kb_count = collection.count()
        self.metadata = {"num_chunks": self._kb_count, "repo_url": meta.get("repo_url", "")}
        print(f"📚 Knowledge-base index: {self._kb_count:,} chunks from {meta.get('repo_url', 'unknown')} "
              f"(ef_search {ef_search()}, {self.persist_dir})")
        return True

    # ------------------------------------------------------------------ indexing

    def index_code_chunks(self, chunks: list[CodeChunk], replace: bool = True) -> None:
        if not chunks:
            return
        if replace and self._user_chunks:
            self._user_store.reset_collection()
            self._user_chunks = {}
        start = len(self._user_chunks)
        ids = [f"u{start + i}" for i in range(len(chunks))]
        self._user_store.add_texts([c.to_embedding_text() for c in chunks],
                                   metadatas=[chunk_to_metadata(c) for c in chunks], ids=ids)
        self._user_chunks.update(zip(ids, chunks))
        print(f"✅ Indexed {len(chunks)} user project chunks")

    def index_patterns(self, patterns: list[RefactoringPattern]) -> None:
        if not patterns:
            return
        if self._patterns:
            self._pattern_store.reset_collection()
        ids = [f"p{i}" for i in range(len(patterns))]
        self._pattern_store.add_texts([p.to_embedding_text() for p in patterns],
                                      metadatas=[{"pattern_id": p.pattern_id} for p in patterns], ids=ids)
        self._patterns = dict(zip(ids, patterns))

    # ------------------------------------------------------------------ search

    @staticmethod
    def _search(store, query_vector: list[float], k: int, to_item: Callable) -> list[tuple[float, Any]]:
        """(cosine similarity, item) pairs, best first."""
        if store is None or k <= 0:
            return []
        hits = store.similarity_search_by_vector_with_relevance_scores(query_vector, k=k)
        # The "score" here is Chroma's cosine distance (lower = closer).
        return [(1.0 - distance, to_item(doc)) for doc, distance in hits]

    def retrieve(self, query: str, n_code: int = 5, n_patterns: int = 3, min_from_kb: int = 0) -> RAGContext:
        query_vector = self.embeddings.embed_query(query)
        k = n_code + max(min_from_kb, 0)
        print(f"[RAG] Searching: {len(self._user_chunks)} user chunks, {self._kb_count} persistent chunks")

        user_results = self._search(self._user_store, query_vector, min(k, len(self._user_chunks)),
                                    lambda doc: self._user_chunks[doc.id])
        kb_results = self._search(self._kb_store, query_vector, min(k, self._kb_count),
                                  lambda doc: metadata_to_chunk(doc.metadata))
        chunks = select_code_chunks(user_results, kb_results, n_code, min_from_kb)

        pattern_hits = self._search(self._pattern_store, query_vector, min(n_patterns, len(self._patterns)),
                                    lambda doc: self._patterns[doc.id])
        patterns = [p for _, p in pattern_hits]

        from_user = sum(1 for c in chunks if c.source == "user")
        from_kb = sum(1 for c in chunks if c.source == "persistent_db")
        print(f"[RAG] Retrieved: {from_user} from user, {from_kb} from knowledge base")
        return RAGContext(code_chunks=chunks, refactoring_patterns=patterns,
                          from_user_project=from_user, from_persistent_db=from_kb)

    def get_stats(self) -> dict:
        return {
            "persistent_chunks_available": self._kb_count,
            "persistent_chunks_loaded": self._kb_count,
            "user_chunks": len(self._user_chunks),
            "total_code_chunks": self._kb_count + len(self._user_chunks),
            "patterns": len(self._patterns),
            "total_entries": self._kb_count + len(self._user_chunks) + len(self._patterns),
        }
