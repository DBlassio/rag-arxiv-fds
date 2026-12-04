# Our Orchestration to run the entire pipeline: fetch -> chunk -> embed -> index into ChromaDB.
import argparse
from src.ingestion import fetch_arxiv_papers
from src.chunking import chunk_documents
from src.embeddings import embed_texts
from src.vectorstore import COLLECTION_NAME,get_client, get_or_create_collection, add_chunks, reset_collection

 #Categories: Computer Vision, NLP, AI, ML, IR
DEFAULT_QUERY = ("cat:cs.CL OR cat:cs.CV OR cat:cs.AI OR cat:cs.LG OR cat:cs.IR")

#Since ChromaDB only accepts scalar metadata, we need to serialize any list metadata into strings.
def _serialize_metadata(chunks):
    """Chroma solo acepta metadata escalar — listas se convierten a string."""
    for chunk in chunks:
        for key, value in chunk.metadata.items():
            if isinstance(value, list):
                chunk.metadata[key] = ", ".join(value)
    return chunks

# Builds the text that will be sent to the embedding model.
def build_embedding_text(chunk, include_title: bool = False) -> str:

    # This is our Baseline: only the abstract.
    if not include_title:
        return chunk.page_content

    # This is our first experiment: Title + abstract.
    title = chunk.metadata.get("title", "").strip()

    if not title:
        raise ValueError(
            "A chunk is missing its title metadata. "
            "Cannot create Title + Abstract embeddings.")

    return f"Title: {title}\n\nAbstract: {chunk.page_content}"


def main(query: str = "cat:cs.CL OR cat:cs.CV OR cat:cs.AI OR cat:cs.LG OR cat:cs.IR",
         max_results: int = 500,
         reset: bool = True,
         collection_name: str = COLLECTION_NAME,
         include_title_in_embedding: bool = False):
    
    client = get_client()

    if reset:
        print(f"0. Resetting collection: {collection_name}...")
        reset_collection(client, collection_name=collection_name)

    print(f"1. Fetching {max_results} papers (query: {query})...")
    docs = fetch_arxiv_papers(query=query, max_results=max_results, batch_size=100)

    print("2. Chunking...")
    chunks = chunk_documents(docs)
    chunks = _serialize_metadata(chunks)

    print("3. Building embedding texts...")
    embedding_texts = [build_embedding_text(chunk,include_title=include_title_in_embedding) for chunk in chunks]
    embedding_mode = ("Title + Abstract" if include_title_in_embedding else "Abstract only")


    print(f"4. Generating embeddings ({embedding_mode})...")
    embeddings = embed_texts(embedding_texts)

    print(f"5. Indexing into ChromaDB: {collection_name}...")
    collection = get_or_create_collection(client,collection_name=collection_name,)
    add_chunks(collection, chunks, embeddings)

    print(f"Done. Collection has {collection.count()} chunks.")


# For automation, we can run this script with command line arguments as following:
def _parse_args():
    parser = argparse.ArgumentParser(description="Build an arXiv vector index.")

    parser.add_argument("--query",type=str,default=DEFAULT_QUERY)

    parser.add_argument("--max-results",type=int,default=500)

    parser.add_argument("--collection-name",type=str,default=COLLECTION_NAME)

    parser.add_argument("--include-title-in-embedding",action="store_true",help="Generate embeddings using Title + Abstract.",)

    parser.add_argument("--no-reset",action="store_true",help="Do not delete the target collection before indexing.",)

    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    main(
        query=args.query,
        max_results=args.max_results,
        reset=not args.no_reset,
        collection_name=args.collection_name,
        include_title_in_embedding=args.include_title_in_embedding,
    )