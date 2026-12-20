"""RAG module for retrieval-augmented generation."""
from .base import RAGContext, Retriever
from .dual_kb import DualKnowledgeRAG
from .embeddings import EmbeddingModel
from .factory import BACKENDS, create_rag_with_persistent_db, get_retriever, resolve_backend

__all__ = [
    "RAGContext", "Retriever", "DualKnowledgeRAG", "EmbeddingModel",
    "BACKENDS", "create_rag_with_persistent_db", "get_retriever", "resolve_backend",
]
