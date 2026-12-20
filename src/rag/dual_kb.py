"""NumPy RAG backend (RAG_BACKEND=numpy, the default).

Embeddings are kept in memory and ranked by cosine similarity with numpy. The
Django knowledge base comes from persistent_db/code_chunks.pkl; its embeddings
come from code_embeddings.pkl if present, otherwise 5,000 chunks are embedded
on the first query.
"""
from pathlib import Path
from typing import Optional
import json
import pickle
import logging
import numpy as np

from .base import EMBEDDING_MODEL, RAGContext, Retriever, select_code_chunks
from .embeddings import EmbeddingModel
from ..parser.chunker import CodeChunk
from ..knowledge.schemas import RefactoringPattern

logger = logging.getLogger(__name__)


class DualKnowledgeRAG(Retriever):
    """RAG system with persistent database support (42k+ code chunks)."""

    backend_name = "numpy"
    
    DEFAULT_PERSISTENT_DB = Path(__file__).parent.parent.parent / "persistent_db"
    # Cap on knowledge-base chunks embedded at query time when no
    # code_embeddings.pkl exists (keeps start-up time bounded).
    MAX_ONDEMAND_EMBEDDINGS = 5000

    def __init__(
        self, 
        load_persistent_db: bool = True,
        max_persistent_chunks: int = 0,  # 0 = load ALL chunks (42,660)
    ):
        # Auto-detect GPU (CUDA) if available, use GPU for T4 acceleration
        self.encoder = EmbeddingModel(EMBEDDING_MODEL, device="auto")
        self.max_persistent_chunks = max_persistent_chunks
        
        # Separate storage for pre-built vs user chunks
        self._persistent_chunks: list[CodeChunk] = []
        self._persistent_embeddings: list[list[float]] = []
        self._persistent_loaded = False
        self._persistent_total = 0  # chunks in code_chunks.pkl, before sampling

        self._user_chunks: list[CodeChunk] = []
        self._user_embeddings: list[list[float]] = []
        
        self._patterns: list[RefactoringPattern] = []
        self._pattern_embeddings: list[list[float]] = []
        
        # Metadata
        self.metadata = {}
        
        # Stats
        self.stats = {
            "persistent_chunks_available": 0,
            "persistent_chunks_loaded": 0,
            "user_chunks": 0,
            "patterns": 0,
        }
        
        if load_persistent_db:
            self._load_persistent_database()
    
    def _load_persistent_database(self) -> bool:
        """Load pre-built database with 42k+ code chunks."""
        db_path = self.DEFAULT_PERSISTENT_DB
        
        if not db_path.exists():
            logger.warning(f"Persistent database not found at {db_path}")
            return False
        
        chunks_file = db_path / "code_chunks.pkl"
        embeddings_file = db_path / "code_embeddings.pkl"
        metadata_file = db_path / "metadata.json"
        
        if not chunks_file.exists():
            logger.warning(f"Code chunks file not found: {chunks_file}")
            return False
        
        try:
            # Load metadata
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    self.metadata = json.load(f)
                self.stats["persistent_chunks_available"] = self.metadata.get('num_chunks', 0)
                print(f"📚 Found persistent database: {self.metadata.get('num_chunks', 0):,} chunks from {self.metadata.get('repo_url', 'unknown')}")
            
            # Load chunks (with progress for large files)
            print(f"Loading code chunks from persistent database...")
            import sys
            file_size = chunks_file.stat().st_size / (1024 * 1024)  # Size in MB
            if file_size > 50:  # Large file, show progress
                print(f"  File size: {file_size:.1f} MB - this may take a moment on GCP...")
            
            with open(chunks_file, 'rb') as f:
                all_chunks = pickle.load(f)
            
            print(f"  Loaded {len(all_chunks):,} chunks from disk")
            
            if not all_chunks:
                logger.warning("Persistent database is empty")
                return False
            
            self._persistent_total = len(all_chunks)

            # Set the source for each chunk
            for chunk in all_chunks:
                chunk.source = "persistent_db"
            
            # Load chunks (0 = all, otherwise limit)
            if self.max_persistent_chunks > 0 and len(all_chunks) > self.max_persistent_chunks:
                # Sample diverse chunks (every Nth chunk)
                step = len(all_chunks) // self.max_persistent_chunks
                self._persistent_chunks = all_chunks[::step][:self.max_persistent_chunks]
                print(f"  Sampled {len(self._persistent_chunks):,} chunks from {len(all_chunks):,} available")
            else:
                # Load ALL chunks
                self._persistent_chunks = all_chunks
                print(f"  Loading ALL {len(all_chunks):,} chunks")
            
            self.stats["persistent_chunks_loaded"] = len(self._persistent_chunks)
            
            # Try to load pre-computed embeddings
            if embeddings_file.exists():
                print(f"Loading pre-computed embeddings...")
                emb_size = embeddings_file.stat().st_size / (1024 * 1024)  # Size in MB
                if emb_size > 50:
                    print(f"  Embedding file size: {emb_size:.1f} MB - loading...")
                
                with open(embeddings_file, 'rb') as f:
                    saved_embeddings = pickle.load(f)
                
                # Match embeddings to loaded chunks
                if len(saved_embeddings) == len(self._persistent_chunks):
                    self._persistent_embeddings = saved_embeddings
                    print(f"  Loaded {len(self._persistent_embeddings):,} pre-computed embeddings")
                elif len(saved_embeddings) >= len(self._persistent_chunks):
                    # We sampled chunks, need to sample embeddings too
                    if self.max_persistent_chunks > 0:
                        step = len(all_chunks) // self.max_persistent_chunks
                        self._persistent_embeddings = saved_embeddings[::step][:len(self._persistent_chunks)]
                    else:
                        self._persistent_embeddings = saved_embeddings[:len(self._persistent_chunks)]
                    print(f"  Loaded {len(self._persistent_embeddings):,} pre-computed embeddings")
                else:
                    print(f"  Embedding count mismatch ({len(saved_embeddings)} vs {len(self._persistent_chunks)}), will compute on-demand")
                    self._persistent_embeddings = []
            else:
                print(f"  No pre-computed embeddings found, will compute on first query")
                self._persistent_embeddings = []
            
            self._persistent_loaded = True
            print(f"✅ Persistent database loaded: {len(self._persistent_chunks):,} chunks ready")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load persistent database: {e}")
            print(f"⚠️ Could not load persistent database: {e}")
            return False
    
    def _ensure_persistent_embeddings(self):
        """Compute embeddings for persistent chunks if not already loaded.

        At most MAX_ONDEMAND_EMBEDDINGS chunks are embedded. Above the cap, an
        evenly spaced subset is kept and the rest are dropped from the
        searchable set, so every searchable chunk has exactly one embedding.
        """
        if self._persistent_chunks and not self._persistent_embeddings:
            max_embeddings = self.MAX_ONDEMAND_EMBEDDINGS
            if len(self._persistent_chunks) > max_embeddings:
                print(f"⚠️ Computing embeddings for {max_embeddings:,} chunks (spread across "
                      f"{len(self._persistent_chunks):,} for speed); the rest will not be searched...")
                # Spread the subset evenly across the corpus. The chunks are in
                # file-walk order, so the first N would cover only a few packages.
                total = len(self._persistent_chunks)
                self._persistent_chunks = [
                    self._persistent_chunks[(i * total) // max_embeddings]
                    for i in range(max_embeddings)
                ]
                self.stats["persistent_chunks_loaded"] = len(self._persistent_chunks)
            else:
                print(f"Computing embeddings for {len(self._persistent_chunks):,} persistent chunks...")

            texts = [c.to_embedding_text() for c in self._persistent_chunks]
            embeddings = self.encoder.encode(texts, show_progress=True)
            self._persistent_embeddings = embeddings.tolist()

            # Cache only a complete set. The loader matches embeddings to
            # code_chunks.pkl by position, so a partial or sampled set would be
            # misaligned with the chunks on the next load.
            if len(self._persistent_embeddings) != self._persistent_total:
                return
            embeddings_file = self.DEFAULT_PERSISTENT_DB / "code_embeddings.pkl"
            try:
                with open(embeddings_file, 'wb') as f:
                    pickle.dump(self._persistent_embeddings, f)
                print(f"  Saved embeddings to {embeddings_file}")
            except Exception as e:
                print(f"  Could not save embeddings: {e}")
    
    def index_code_chunks(self, chunks: list[CodeChunk], replace: bool = True) -> None:
        """Index user's project code chunks."""
        if not chunks:
            return
        
        if replace:
            self._user_chunks = chunks
        else:
            self._user_chunks.extend(chunks)
        
        self.stats["user_chunks"] = len(self._user_chunks)
        
        # Generate embeddings for user chunks
        texts = [c.to_embedding_text() for c in self._user_chunks]
        embeddings = self.encoder.encode(texts)
        self._user_embeddings = embeddings.tolist()
        
        print(f"✅ Indexed {len(chunks)} user project chunks")
    
    def index_patterns(self, patterns: list[RefactoringPattern]) -> None:
        """Index refactoring patterns."""
        if not patterns:
            return
        
        self._patterns = patterns
        self.stats["patterns"] = len(patterns)
        
        texts = [p.to_embedding_text() for p in patterns]
        embeddings = self.encoder.encode(texts)
        self._pattern_embeddings = embeddings.tolist()
    
    def get_stats(self) -> dict:
        """Get database statistics."""
        return {
            "persistent_chunks_available": self.metadata.get('num_chunks', 0) if self.metadata else 0,
            "persistent_chunks_loaded": len(self._persistent_chunks),
            "user_chunks": len(self._user_chunks),
            "total_code_chunks": len(self._persistent_chunks) + len(self._user_chunks),
            "patterns": len(self._patterns),
            "total_entries": len(self._persistent_chunks) + len(self._user_chunks) + len(self._patterns)
        }

    def retrieve(
        self, 
        query: str,
        n_code: int = 5,
        n_patterns: int = 3,
        min_from_kb: int = 0,  # Ensure at least N results from knowledge base
    ) -> RAGContext:
        """Retrieve relevant context for a query.
        
        Searches BOTH user project chunks AND persistent knowledge base,
        ensuring diversity in sources for better citations.
        """
        query_embedding = self.encoder.encode_single(query)
        
        # Ensure persistent embeddings are computed
        self._ensure_persistent_embeddings()
        
        # Debug: print what we have
        print(f"[RAG] Searching: {len(self._user_chunks)} user chunks, {len(self._persistent_chunks)} persistent chunks")
        
        # Get top results from EACH source separately
        user_results = []
        persistent_results = []
        
        # Search user chunks
        if self._user_chunks and self._user_embeddings:
            user_scores = self._get_similarity_scores(query_embedding, self._user_embeddings)
            user_indexed = [(score, self._user_chunks[i]) for i, score in enumerate(user_scores)]
            user_indexed.sort(key=lambda x: -x[0])  # Sort by score descending
            user_results = user_indexed
        
        # Search persistent chunks
        if self._persistent_chunks and self._persistent_embeddings:
            persistent_scores = self._get_similarity_scores(query_embedding, self._persistent_embeddings)
            persistent_indexed = [(score, self._persistent_chunks[i]) for i, score in enumerate(persistent_scores)]
            persistent_indexed.sort(key=lambda x: -x[0])  # Sort by score descending
            persistent_results = persistent_indexed
        
        final_code_chunks = select_code_chunks(user_results, persistent_results, n_code, min_from_kb)

        # Pattern retrieval
        pattern_results = []
        if self._patterns and self._pattern_embeddings:
            pattern_scores = self._get_similarity_scores(query_embedding, self._pattern_embeddings)
            pattern_results = sorted(zip(pattern_scores, self._patterns), key=lambda x: -x[0])
            final_patterns = [pattern for score, pattern in pattern_results[:n_patterns]]
        else:
            final_patterns = []

        # Count sources
        from_user = sum(1 for chunk in final_code_chunks if chunk.source == 'user')
        from_kb = sum(1 for chunk in final_code_chunks if chunk.source == 'persistent_db')

        print(f"[RAG] Retrieved: {from_user} from user, {from_kb} from knowledge base")

        return RAGContext(
            code_chunks=final_code_chunks,
            refactoring_patterns=final_patterns,
            from_user_project=from_user,
            from_persistent_db=from_kb
        )

    def _get_similarity_scores(self, query_embedding: list[float], chunk_embeddings: list[list[float]]) -> list[float]:
        """Calculates cosine similarity between a query and a list of chunk embeddings."""
        if not chunk_embeddings:
            return []
        
        # Convert to numpy for efficient computation
        query_np = np.array(query_embedding, dtype=np.float32)
        chunk_np = np.array(chunk_embeddings, dtype=np.float32)

        # Normalize vectors
        query_norm = query_np / np.linalg.norm(query_np)
        chunk_norms = np.linalg.norm(chunk_np, axis=1)
        
        # Avoid division by zero for zero-length vectors
        chunk_norms[chunk_norms == 0] = 1e-9
        
        normalized_chunks = chunk_np / chunk_norms[:, np.newaxis]
        
        # Compute cosine similarity (dot product of normalized vectors)
        similarities = np.dot(normalized_chunks, query_norm)
        
        return similarities.tolist()
