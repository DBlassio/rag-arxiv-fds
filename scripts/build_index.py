#This is our script to build or incrementally expand an arXiv vector index
# The pipeline is: fetch -> deduplicate -> chunk -> embed -> index

#libraries
import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion import fetch_arxiv_papers
from src.chunking import chunk_documents
from src.embeddings import embed_texts
from src.vectorstore import COLLECTION_NAME,get_client, get_or_create_collection, add_chunks, reset_collection


#Our Categories include: Computer Vision, NLP, AI, ML, IR
DEFAULT_QUERY = ("cat:cs.CL OR cat:cs.CV OR cat:cs.AI " "OR cat:cs.LG OR cat:cs.IR")


# Id normalization and deduplication
def normalize_arxiv_id(arxiv_id: str) -> str:
    paper_id = (str(arxiv_id or "").strip().rstrip("/").split("/")[-1])
    return re.sub(r"v\d+$", "", paper_id)


# function to return a unique arXiv paper ID
def get_indexed_paper_ids(collection) -> set[str]:
    
    data = collection.get(include=["metadatas"])
    paper_ids = set()

    for metadata in data["metadatas"]:
        metadata = metadata or {}
        paper_id = normalize_arxiv_id(metadata.get("arxiv_id", ""))
    
        if paper_id:
            paper_ids.add(paper_id)
    
    return paper_ids


#This is a new function to remove papers that already indexex or duplicated in the new batch
def filter_new_documents(documents,indexed_paper_ids: set[str]):
    
    seen_ids = set(indexed_paper_ids)

    new_documents = []
    skipped_count = 0

    for document in documents:

        paper_id = normalize_arxiv_id(document.metadata.get("arxiv_id", ""))

        if not paper_id:
            raise ValueError("An arXiv document is missing its arxiv_id.")

        if paper_id in seen_ids:
            skipped_count += 1
            continue

        new_documents.append(document)
        seen_ids.add(paper_id)

    return new_documents, skipped_count



def serialize_metadata(chunks):

    for chunk in chunks:

        for key, value in chunk.metadata.items():

            if isinstance(value, list):
                chunk.metadata[key] = ", ".join(value)

    return chunks


# Embedding text construction

def build_embedding_text(chunk,include_title: bool = False) -> str:

    # Baseline: Abstract only.
    if not include_title:
        return chunk.page_content

    # Experiment: Title + Abstract.
    title = chunk.metadata.get("title", "").strip()

    if not title:
        raise ValueError("A chunk is missing its title metadata.")

    return f"Title: {title}\n\nAbstract: {chunk.page_content}"


# Main indexing pipeline
def main(query: str = DEFAULT_QUERY,max_results: int = 500,reset: bool = True,
         collection_name: str = COLLECTION_NAME,include_title_in_embedding: bool = False):

    client = get_client()

    # 1. Reset only when explicitly requested.
    if reset:

        print(f"Resetting collection: {collection_name}")

        reset_collection(client,collection_name=collection_name)

    # 2. Connect to the target collection.
    collection = get_or_create_collection(client,collection_name=collection_name)
    initial_chunks = collection.count()

    # 3. Read already indexed papers.
    indexed_paper_ids = (set() if reset else get_indexed_paper_ids(collection))

    print("\n========== INDEXING CONFIGURATION ==========")
    print(f"Collection: {collection_name}")
    print(f"Initial chunks: {initial_chunks}")
    print(f"Existing unique papers: {len(indexed_paper_ids)}")
    print(f"Maximum arXiv results to fetch: {max_results}")
    print(f"Title in embeddings: {include_title_in_embedding}")

    # 4. Fetch papers from arXiv.
    print("\n1. Fetching papers from arXiv...")

    documents = fetch_arxiv_papers(query=query,max_results=max_results,batch_size=100)
    print(f"Fetched papers: {len(documents)}")

    # 5. Remove existing papers and duplicates.
    print("\n2. Filtering existing papers...")
    new_documents, skipped_count = filter_new_documents(documents,indexed_paper_ids,)
    print(f"New papers to index: {len(new_documents)}")
    print(f"Skipped duplicates/existing papers: {skipped_count}")

    if not new_documents:
        print("\nNo new papers to index.")
        print(f"Collection remains at {collection.count()} chunks.")
        return

    # 6. Chunk new documents.
    print("\n3. Chunking new papers...")

    chunks = chunk_documents(new_documents)

    chunks = serialize_metadata(chunks)

    print(f"New chunks generated: {len(chunks)}")

    # 7. Build embedding texts.
    print("\n4. Building embedding texts...")

    embedding_texts = [build_embedding_text(chunk,include_title=include_title_in_embedding) for chunk in chunks]

    embedding_mode = ("Title + Abstract" if include_title_in_embedding else "Abstract only")

    # 8. Generate embeddings.
    print(f"\n5. Generating embeddings ({embedding_mode})...")

    embeddings = embed_texts(embedding_texts)

    # 9. Add new chunks to Chroma.
    print("\n6. Adding new chunks to ChromaDB...")

    add_chunks(collection,chunks,embeddings)

    # 10. Final statistics.
    final_chunks = collection.count()
    final_papers = len(get_indexed_paper_ids(collection))

    print("\n========== INDEXING COMPLETED ==========")
    print(f"New papers indexed: {len(new_documents)}")
    print(f"New chunks indexed: {len(chunks)}")
    print(f"Final unique papers: {final_papers}")
    print(f"Final total chunks: {final_chunks}")


def parse_args():

    parser = argparse.ArgumentParser(
        description="Build or incrementally expand an arXiv vector index.")

    parser.add_argument(
        "--query",
        type=str,
        default=DEFAULT_QUERY,)

    parser.add_argument(
        "--max-results",
        type=int,
        default=500)

    parser.add_argument(
        "--collection-name",
        type=str,
        default=COLLECTION_NAME)

    parser.add_argument(
        "--include-title-in-embedding",
        action="store_true")

    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Preserve the existing collection and add only new papers.")

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()

    main(
        query=args.query,
        max_results=args.max_results,
        reset=not args.no_reset,
        collection_name=args.collection_name,
        include_title_in_embedding=args.include_title_in_embedding)
