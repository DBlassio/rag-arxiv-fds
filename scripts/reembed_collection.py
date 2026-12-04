
#This script reads an EXISTING ChromaDB collection and generates new embeddings using Title + Abstract
#Stores the results in a new collection.
import argparse
from xmlrpc import client
from src.embeddings import embed_texts
from src.vectorstore import COLLECTION_NAME,get_client,get_or_create_collection,reset_collection


DEFAULT_TARGET_COLLECTION = "arxiv_abstracts_title_abstract"

#Function to build the embedding text from title and abstract.
def build_embedding_text(title: str, abstract: str) -> str:

    title = (title or "").strip()
    if not title:
        raise ValueError("A document is missing its title metadata.")

    return f"Title: {title}\n\nAbstract: {abstract}"


def main(source_collection_name: str = COLLECTION_NAME, target_collection_name: str = DEFAULT_TARGET_COLLECTION):

    if source_collection_name == target_collection_name:
        raise ValueError("Source and target collections must be different.")

    client = get_client()

    # Read the existing baseline collection.
    print(f"1. Reading source collection: {source_collection_name}")
    source_collection = client.get_collection(name=source_collection_name)
    source_data = source_collection.get(include=["documents", "metadatas"])
    ids = source_data["ids"]
    documents = source_data["documents"]
    metadatas = source_data["metadatas"]

    if not ids:
        raise RuntimeError("The source collection is empty.")

    print(f"   Retrieved {len(ids)} chunks.")

    # Build Title + Abstract texts.
    print("2. Building Title + Abstract inputs...")

    embedding_texts = []

    for chunk_id, abstract, metadata in zip(ids, documents, metadatas):
        
        metadata = metadata or {}
        title = metadata.get("title", "")

        try:
            text = build_embedding_text(title, abstract)
        except ValueError as exc:
            raise ValueError(f"Error in chunk {chunk_id}: {exc}") from exc

        embedding_texts.append(text)

    # Now we generate new embeddings.
    print("3. Generating embeddings with BGE...")
    embeddings = embed_texts(embedding_texts)

    # Create a clean target collection.
    print(f"4. Preparing target collection: {target_collection_name}")

    reset_collection(client,collection_name=target_collection_name,)
    target_collection = get_or_create_collection(client,collection_name=target_collection_name,)

    # Add the new embeddings to the target collection.
    print("5. Indexing new embeddings...")

    target_collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas)

    # Final validation to ensure the result is correct
    target_count = target_collection.count()

    print("\n========== INDEXING SUMMARY ==========")
    print(f"Source collection: {source_collection_name}")
    print(f"Target collection: {target_collection_name}")
    print(f"Source chunks: {len(ids)}")
    print(f"Target chunks: {target_count}")
    print("Embedding input: Title + Abstract")

    if target_count != len(ids):
        raise RuntimeError("Target collection count does not match source count.")

    print("\nRe-embedding completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",default=COLLECTION_NAME,)
    parser.add_argument("--target",default=DEFAULT_TARGET_COLLECTION,)
    args = parser.parse_args()

    main(source_collection_name=args.source,
         target_collection_name=args.target)
