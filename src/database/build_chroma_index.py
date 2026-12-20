#!/usr/bin/env python3
"""Build the persistent Chroma index of the Django knowledge base, once.

Used by RAG_BACKEND=langchain. Embeds all chunks in persistent_db/code_chunks.pkl
with sentence-transformers/all-MiniLM-L6-v2 and stores them, with their full
chunk data, in persistent_db/chroma (or RAG_CHROMA_DIR). Later runs open the
index without re-embedding and without reading any pickle; this build is the
only step that reads code_chunks.pkl, which is the corpus' only source.

    python -m src.database.build_chroma_index            # skips if already complete
    python -m src.database.build_chroma_index --rebuild  # start over
"""
import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any, Optional

from ..rag.base import EMBEDDING_MODEL
from ..rag.langchain_kb import KB_COLLECTION, chroma_client, chroma_dir, chunk_to_metadata, kb_configuration, make_embeddings

DEFAULT_DB = Path(__file__).parent.parent.parent / "persistent_db"


def build_index(
    db_path: Optional[Path] = None,
    persist_dir: Optional[Path] = None,
    rebuild: bool = False,
    batch_size: int = 2000,
    embeddings: Any = None,  # tests pass a fake LangChain Embeddings
) -> dict:
    """Build (or confirm) the index. Returns {"chunks", "seconds", "built"}."""
    from langchain_chroma import Chroma

    db_path = Path(db_path or DEFAULT_DB)
    persist_dir = Path(persist_dir or chroma_dir())
    with open(db_path / "code_chunks.pkl", "rb") as f:  # trusted, repository-provided corpus
        chunks = pickle.load(f)
    meta_file = db_path / "metadata.json"
    repo_url = json.loads(meta_file.read_text()).get("repo_url", "") if meta_file.exists() else ""

    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chroma_client(persist_dir)
    existing = {c.name for c in client.list_collections()}
    if KB_COLLECTION in existing:
        col = client.get_collection(KB_COLLECTION)
        meta = col.metadata or {}
        complete = (col.count() == len(chunks) == meta.get("num_chunks")
                    and meta.get("embedding_model") == EMBEDDING_MODEL)
        if complete and not rebuild:
            print(f"Index already complete: {col.count():,} chunks in {persist_dir}")
            return {"chunks": col.count(), "seconds": 0.0, "built": False}
        print("Removing the existing index (incomplete, outdated or --rebuild)...")
        client.delete_collection(KB_COLLECTION)

    store = Chroma(
        collection_name=KB_COLLECTION,
        embedding_function=embeddings or make_embeddings(),
        client=client,
        collection_configuration=kb_configuration(),
        collection_metadata={"embedding_model": EMBEDDING_MODEL, "num_chunks": len(chunks), "repo_url": repo_url},
    )
    batch_size = max(1, min(batch_size, client.get_max_batch_size()))
    start = time.perf_counter()
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        store.add_texts(
            [c.to_embedding_text() for c in batch],
            metadatas=[chunk_to_metadata(c) for c in batch],
            ids=[f"dj{i + j:06d}" for j in range(len(batch))],
        )
        done = i + len(batch)
        print(f"  {done:,} / {len(chunks):,} chunks ({done / len(chunks):.0%}), "
              f"{time.perf_counter() - start:.0f} s")
    seconds = time.perf_counter() - start
    count = client.get_collection(KB_COLLECTION).count()
    if count != len(chunks):
        raise RuntimeError(f"Index has {count:,} chunks, expected {len(chunks):,}")
    print(f"✅ Indexed {count:,} chunks in {seconds:.1f} s → {persist_dir}")
    return {"chunks": count, "seconds": seconds, "built": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="delete and rebuild the index")
    parser.add_argument("--batch-size", type=int, default=2000, help="chunks per write (default 2000)")
    args = parser.parse_args()
    build_index(rebuild=args.rebuild, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
