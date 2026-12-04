
# We inspect the distribution of chunks per arXiv paper in the existing ChromaDB collection.

from collections import Counter, defaultdict
from src.vectorstore import get_client, COLLECTION_NAME


# Auxiliar function, percentage
def percentage(part: int, total: int) -> float:
    return (part / total * 100) if total else 0.0


def main():

    # 1. Connect to the existing ChromaDB collection.

    # We first connect to the existing ChromaDB collection
    client = get_client()
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(f"Could not find ChromaDB collection: {COLLECTION_NAME}") from exc

    total_chunks = collection.count()


    # We read our collection get the chunk IDs and metadata for all chunks.
    data = collection.get(include=["metadatas"])
    chunk_ids = data["ids"]
    metadatas = data["metadatas"]


    # Then we group chunks by arXiv document ID.
    chunks_by_document = defaultdict(list)
    missing_arxiv_ids = 0
    missing_titles = 0

    for chunk_id, metadata in zip(chunk_ids, metadatas):
        metadata = metadata or {}
        arxiv_id = metadata.get("arxiv_id")
        title = metadata.get("title", "Unknown title")

        if not arxiv_id:
            missing_arxiv_ids += 1
            continue

        if not title:
            missing_titles += 1

        chunks_by_document[arxiv_id].append({
            "chunk_id": chunk_id,
            "title": title,
            "chunk_index": metadata.get("chunk_index")})


    # We calculate the number of chunks per document and the distribution 
    chunks_per_document = [len(chunks) for chunks in chunks_by_document.values()]
    total_documents = len(chunks_by_document)
    distribution = Counter(chunks_per_document)

    # General Statistics
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Total chunks: {total_chunks}")
    print(f"Unique documents: {total_documents}")

    average_chunks = (
        total_chunks / total_documents
        if total_documents else 0)

    print(f"Average chunks per document: {average_chunks:.2f}")

    print("\n DISTRIBUTION OF CHUNKS: ")

    for number_of_chunks, number_of_documents in sorted(distribution.items()):

        pct = percentage(number_of_documents, total_documents)

        print(
            f"{number_of_chunks} chunk(s): "
            f"{number_of_documents} documents ({pct:.2f}%)")

    # We then group the documents into categories
    one_chunk = sum(count for n, count in distribution.items() if n == 1)

    two_chunks = sum(count for n, count in distribution.items() if n == 2)

    three_to_five = sum(count for n, count in distribution.items() if 3 <= n <= 5)

    more_than_five = sum(count for n, count in distribution.items() if n > 5)

    print("\n DOCUMENT CATEGORIES: ")

    categories = [
        ("1 chunk", one_chunk),
        ("2 chunks", two_chunks),
        ("3-5 chunks", three_to_five),
        ("More than 5 chunks", more_than_five)]

    for label, count in categories:
        print(
            f"{label}: {count} documents "
            f"({percentage(count, total_documents):.2f}%)")

    # We show the documents with the most chunks
    multi_chunk_documents = [
        (arxiv_id, chunks)
        for arxiv_id, chunks in chunks_by_document.items()
        if len(chunks) > 1]

    multi_chunk_documents.sort(key=lambda item: len(item[1]),reverse=True)

    print("\n MULTI-CHUNK DOCUMENTS ")

    if not multi_chunk_documents:
        print("No documents with multiple chunks.")
    else:
        for arxiv_id, chunks in multi_chunk_documents[:15]:

            print(f"\nTitle: {chunks[0]['title']}")
            print(f"arXiv ID: {arxiv_id}")
            print(f"Number of chunks: {len(chunks)}")
            print("Chunk IDs:")

            for chunk in chunks:
                print(
                    f"  - {chunk['chunk_id']} "
                    f"(chunk_index={chunk['chunk_index']})")
                
if __name__ == "__main__":
    main()
