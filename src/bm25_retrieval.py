
# BM25 Retrieval module
# Builds a lexical index from our existing ChromaDB collection using Title + Abstract 

import re
from dataclasses import dataclass
from rank_bm25 import BM25Okapi
from src.vectorstore import get_client


COLLECTION_NAME = "arxiv_abstracts_title_abstract"


@dataclass
class BM25Result:
    chunk_id: str
    text: str
    title: str
    arxiv_id: str
    bm25_score: float


# We lowercase and split text into lexical tokens using a simple regex.
def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.casefold())


def normalize_arxiv_id(arxiv_id: str) -> str:
    """Extract the arXiv identifier from a URL or plain ID."""
    return str(arxiv_id or "").rstrip("/").split("/")[-1]


class BM25Retriever:
    """BM25 retriever built from an existing ChromaDB collection."""

    def __init__(self, collection_name: str = COLLECTION_NAME):

        # Connect to the existing ChromaDB collection.
        client = get_client()
        collection = client.get_collection(name=collection_name)

        # Retrieve all indexed chunks and their metadata.
        data = collection.get(include=["documents", "metadatas"])


        self.records = []
        tokenized_corpus = []
        # Build the lexical corpus using Title + Abstract.
        for chunk_id, document, metadata in zip(data["ids"],data["documents"],data["metadatas"]):

            metadata = metadata or {}
            document = document or ""

            title = metadata.get("title", "")
            text = f"Title: {title}\n\nAbstract: {document}"
            tokens = tokenize(text)

            if not tokens:
                continue

            self.records.append({
                "chunk_id": chunk_id,
                "text": document,
                "title": title,
                "arxiv_id": normalize_arxiv_id(
                    metadata.get("arxiv_id", ""))})

            tokenized_corpus.append(tokens)

        if not tokenized_corpus:
            raise ValueError(
                f"No documents found in collection: {collection_name}")

        # Build BM25 index.
        self.index = BM25Okapi(tokenized_corpus)

        print(
            f"BM25 index ready: {len(self.records)} chunks "
            f"from '{collection_name}'")


#Function to search the BM25 index for the top-k documents based on a query.
    def search(self,query: str,top_k: int = 20) -> list[BM25Result]:
        query_tokens = tokenize(query)

        scores = self.index.get_scores(query_tokens)

        # Sort by descending score
        ranked_indices = sorted(range(len(scores)),key=lambda i: (-float(scores[i]), i))

        results = []
        for index in ranked_indices:

            score = float(scores[index])

            # Ignore documents without a positive lexical match.
            if score <= 0:
                break

            record = self.records[index]

            results.append(
                BM25Result(
                    chunk_id=record["chunk_id"],
                    text=record["text"],
                    title=record["title"],
                    arxiv_id=record["arxiv_id"],
                    bm25_score=score))

            if len(results) >= top_k:
                break

        return results
