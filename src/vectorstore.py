"""Vectorstore module: ChromaDB persistent client wrapper."""

import chromadb
from langchain_core.documents import Document

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "arxiv_abstracts"


def get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=CHROMA_PATH)

# We create a collection with HNSW index and cosine similarity.
def get_or_create_collection(client: chromadb.ClientAPI,collection_name: str = COLLECTION_NAME):
    return client.get_or_create_collection(
        name=collection_name,
        configuration={"hnsw": {"space": "cosine"}})


def add_chunks(collection, chunks: list[Document], embeddings) -> None:
    collection.add(
        ids=[make_chunk_id(c) for c in chunks],
        documents=[c.page_content for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[c.metadata for c in chunks])


#This is our query function, retrieves the top n_results most similar documents to the query_embedding.
def query(collection, query_embedding, n_results: int = 3):
    return collection.query(query_embeddings=[query_embedding.tolist()], n_results=n_results)

#This function generates a unique ID for each chunk based on its metadata
def make_chunk_id(chunk) -> str:
    safe_id = chunk.metadata["arxiv_id"].split("/")[-1]
    return f"{safe_id}_{chunk.metadata['chunk_index']}"

#Just a function to reset the collection.
def reset_collection(client, collection_name: str = COLLECTION_NAME) -> None:
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass