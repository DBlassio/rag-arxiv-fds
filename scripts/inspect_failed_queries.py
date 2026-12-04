# This script is important because it helps to identify problems in the retrieval pipeline
# such as missing documents or chunks, and provides insights into why certain queries may have failed. 

import json
from pathlib import Path
from src.retrieval import retrieve_with_trace
from src.vectorstore import get_client, COLLECTION_NAME


# general configuration
EVAL_PATH = Path("eval/eval_set_v2.json")
N_CANDIDATES = 20
TEXT_PREVIEW_LENGTH = 180


# auxiliar functions 

# function to shorten text for terminal output
def shorten(text: str, max_length: int = TEXT_PREVIEW_LENGTH) -> str:
    text = " ".join((text or "").split())
    if len(text) > max_length:
        return text[:max_length] + "..."
    return text

# funciton to normalize text for comparison
def normalize_text(text: str) -> str:
    return " ".join((text or "").split()).casefold()

# function to retrieve the reference chunks from the ChromaDB colleciton
def get_reference_chunks(collection, reference_doc_ids: list[str]) -> list[dict]:
    
    reference_chunks = []

    for doc_id in reference_doc_ids:

        result = collection.get(where={"arxiv_id": doc_id},include=["documents", "metadatas"])

        for chunk_id, text, metadata in zip(result["ids"], result["documents"], result["metadatas"]):
            reference_chunks.append({
                "chunk_id": chunk_id,
                "text": text,
                "metadata": metadata or {}})
            
    return reference_chunks


# --------------------------------------------------
# Inspect one failed query
# --------------------------------------------------

# Inspect a single failed query and print detailed information about it: 
# (question, expected answer, reference document, and retrieval results)

def inspect_query(item: dict, collection) -> dict:

    question = item["question"]

    reference_doc_ids = set(item.get("reference_doc_ids", []))
    reference_chunk_ids = set(item.get("reference_chunk_ids", []))

    print("\n" + "=" * 90)
    print("QUESTION")
    print(question)

    print("\nEXPECTED ANSWER")
    print(item.get("ground_truth", ""))

    print("\nREFERENCE PAPER")
    print(item.get("source_title", ""))

    print("\nREFERENCE DOCUMENT IDS")
    print(sorted(reference_doc_ids))

    print("\nREFERENCE CHUNK IDS")
    print(sorted(reference_chunk_ids))

    print("\nREFERENCE CONTEXT")
    print(shorten(item.get("reference_context", ""), 700))

    # First, we inspect if the reference document is present in the current index:
    indexed_reference_chunks = get_reference_chunks(collection,list(reference_doc_ids),)

    
    print("\n REFERENCE IN CURRENT INDEX ")

    if not indexed_reference_chunks:
        print("WARNING: Reference document NOT FOUND in ChromaDB.")
    else:
        print(
            f"Reference document found. "
            f"Indexed chunks: {len(indexed_reference_chunks)}")

        for chunk in indexed_reference_chunks:

            metadata = chunk["metadata"]

            print(f"\nChunk ID: {chunk['chunk_id']}")
            print(f"Chunk index: {metadata.get('chunk_index')}")
            print(f"Title: {metadata.get('title', 'Unknown')}")
            print(f"Text: {shorten(chunk['text'], 350)}")

    reference_context = normalize_text(item.get("reference_context", ""))

    context_matches = [
        chunk["chunk_id"]
        for chunk in indexed_reference_chunks
        if normalize_text(chunk["text"]) == reference_context]

    if context_matches:
        print("\nReference context matches indexed chunk(s): "f"{context_matches}")
    else:
        print("\nReference context does not exactly match an indexed chunk.")

    # Second, we perform the retrieval using the question and get the top candidates from the index.
    trace = retrieve_with_trace(
        question=question,
        n_results=3,
        use_reranking=False,
        n_candidates=N_CANDIDATES)

    candidates = trace.candidates
    retrieved_doc_ids = {chunk.arxiv_id for chunk in candidates}
    retrieved_chunk_ids = {chunk.chunk_id for chunk in candidates}
    document_hits = reference_doc_ids & retrieved_doc_ids
    chunk_hits = reference_chunk_ids & retrieved_chunk_ids

    # 3. Classify the retrieval result.
    
    #Third, we classify the retrieval result based on the presence of the reference document and chunk
    if not indexed_reference_chunks:
        status = "REFERENCE_DOCUMENT_NOT_IN_INDEX"
    elif not document_hits:
        status = "DOCUMENT_NOT_FOUND_IN_TOP20"
    elif not chunk_hits:
        status = "DOCUMENT_FOUND_BUT_EXACT_CHUNK_MISSING"
    else:
        status = "EXACT_REFERENCE_CHUNK_FOUND"

    print("\n========== RETRIEVAL DIAGNOSIS ==========")
    print(f"Status: {status}")
    print(f"Document found in top 20: {bool(document_hits)}")
    print(f"Exact chunk found in top 20: {bool(chunk_hits)}")
    print(f"Retrieved candidates: {len(candidates)}")

    # We display the complete initial ranking of candidates 
    print("\n========== INITIAL BI-ENCODER TOP 20 ==========")

    for rank, chunk in enumerate(candidates, start=1):

        markers = []

        if chunk.chunk_id in reference_chunk_ids:
            markers.append("REFERENCE CHUNK")

        if chunk.arxiv_id in reference_doc_ids:
            markers.append("REFERENCE DOCUMENT")

        marker_text = (" [" + ", ".join(markers) + "]" if markers else "")

        print(
            f"\n#{rank:02d}{marker_text}"
            f"\nChunk ID: {chunk.chunk_id}"
            f"\nDistance: {chunk.distance:.4f}"
            f"\nTitle: {chunk.title}"
            f"\nText: {shorten(chunk.text)}")

    return {
        "question": question,
        "status": status,
        "document_hit": bool(document_hits),
        "chunk_hit": bool(chunk_hits),
        "reference_document_in_index": bool(indexed_reference_chunks),
        "candidate_count": len(candidates)}


#Main function
def main():

    #We load evualuation examples
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
    
        all_examples = json.load(f)

    eval_set = [item for item in all_examples if item.get("review_status") == "approved"]


    # We match to the existing ChromaDB collection
    client = get_client()
    collection = client.get_collection(name=COLLECTION_NAME)

    print("========== FAILED QUERY INSPECTION ==========")
    print(f"Evaluation examples: {len(eval_set)}")
    print(f"ChromaDB chunks: {collection.count()}")
    print(f"Candidate pool: {N_CANDIDATES}")

    diagnostics = []

    # We start inspecting all approved questions and print the results of the inspection
    for i, item in enumerate(eval_set, start=1):

        print(f"\n\nProcessing question {i}/{len(eval_set)}...")

        result = inspect_query(item, collection)
        diagnostics.append(result)

    # Compact summary 
    print("\n\n========== FINAL DIAGNOSTIC SUMMARY ==========")

    for status in sorted({item["status"] for item in diagnostics}):

        count = sum(item["status"] == status for item in diagnostics)
        print(f"{status}: {count}")

    print("\nQuestions requiring inspection:")

    for item in diagnostics:

        if item["status"] != "EXACT_REFERENCE_CHUNK_FOUND":
            print(f"- [{item['status']}] {item['question']}")

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
