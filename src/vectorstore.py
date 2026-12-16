
"""Vectorstore module: ChromaDB persistent client wrapper."""

from pathlib import Path

import chromadb
from langchain_core.documents import Document


# Resolve the project root independently of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_PATH = str(PROJECT_ROOT / "chroma_db")

COLLECTION_NAME = "arxiv_abstracts"


def get_client() -> chromadb.ClientAPI:
    """Return a persistent ChromaDB client."""
    return chromadb.PersistentClient(path=CHROMA_PATH)


def get_or_create_collection(client: chromadb.ClientAPI,collection_name: str = COLLECTION_NAME):
    """Get or create a collection using cosine similarity."""
    return client.get_or_create_collection(
        name=collection_name,
        configuration={"hnsw": {"space": "cosine"}}
    )


def add_chunks(collection, chunks: list[Document], embeddings) -> None:
    """Add document chunks and their embeddings."""
    collection.add(
        ids=[make_chunk_id(c) for c in chunks],
        documents=[c.page_content for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[c.metadata for c in chunks])


def query(collection, query_embedding, n_results: int = 3):
    """Retrieve the most similar chunks."""
    return collection.query(query_embeddings=[query_embedding.tolist()],n_results=n_results)


def make_chunk_id(chunk) -> str:
    """Generate a unique ID for each chunk."""
    safe_id = chunk.metadata["arxiv_id"].split("/")[-1]
    return f"{safe_id}_{chunk.metadata['chunk_index']}"


def reset_collection(client,collection_name: str = COLLECTION_NAME) -> None:
    """Delete a collection."""
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
