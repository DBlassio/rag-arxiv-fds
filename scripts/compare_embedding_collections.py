#This script evaluates retrieval performance between our two different embedding collections: 
# Abstract-only and Title + Abstract. 

import csv
import json
from pathlib import Path
from statistics import mean
from src.retrieval import retrieve_with_trace
from src.retrieval_metrics import calculate_ranking_metrics
from src.vectorstore import get_client


EVAL_PATH = Path("eval/eval_set_v2.json")
OUTPUT_PATH = Path("eval/title_abstract_retrieval_comparison.csv")

COLLECTIONS = {
    "baseline": "arxiv_abstracts",
    "title_abstract": "arxiv_abstracts_title_abstract"}

N_CANDIDATES = 20
N_RESULTS = 3


# Function to verify that the two collections have the same documents and metadata
# the embedding is the only that differs.
def validate_collections(client):
    print("1. Validating collections...")

    source = client.get_collection(COLLECTIONS["baseline"])
    target = client.get_collection(COLLECTIONS["title_abstract"])

    source_data = source.get(include=["documents", "metadatas"])
    target_data = target.get(include=["documents", "metadatas"])

    if set(source_data["ids"]) != set(target_data["ids"]):
        raise ValueError("Collection IDs do not match.")

    def build_mapping(data):
        return {chunk_id: (document, metadata) for chunk_id, document, metadata in zip(data["ids"],data["documents"],data["metadatas"])}

    source_mapping = build_mapping(source_data)
    target_mapping = build_mapping(target_data)

    # Check if the documents and metadata match for each chunk ID
    if source_mapping != target_mapping:
        raise ValueError("Documents or metadata differ between collections.")

    print(f"   Baseline chunks: {source.count()}")
    print(f"   Experiment chunks: {target.count()}")
    print("   IDs, documents and metadata match.")

    return source.count()


#Function to evaluate a single question against a specific collection and return the results
def evaluate_question(item, collection_name):

    trace = retrieve_with_trace(
        question=item["question"],
        n_results=N_RESULTS,
        use_reranking=False,
        n_candidates=N_CANDIDATES,
        collection_name=collection_name)

    candidates = trace.candidates

    retrieved_doc_ids = [chunk.arxiv_id for chunk in candidates]
    retrieved_chunk_ids = [chunk.chunk_id for chunk in candidates]

    reference_doc_ids = item["reference_doc_ids"]
    reference_chunk_ids = item["reference_chunk_ids"]

    # Document-level metrics.
    doc_metrics_20 = calculate_ranking_metrics(
        retrieved_doc_ids,
        reference_doc_ids,
        k=20)

    doc_metrics_3 = calculate_ranking_metrics(
        retrieved_doc_ids,
        reference_doc_ids,
        k=3)

    # Chunk-level metrics.
    chunk_metrics_20 = calculate_ranking_metrics(
        retrieved_chunk_ids,
        reference_chunk_ids,
        k=20)

    chunk_metrics_3 = calculate_ranking_metrics(
        retrieved_chunk_ids,
        reference_chunk_ids,
        k=3)

    # Find the exact rank of the first relevant document and chunk.

    # We find the exact rank of the first relevant document and chunk
    doc_rank = next(
        (
            rank
            for rank, chunk in enumerate(candidates, start=1)
            if chunk.arxiv_id in reference_doc_ids
        ),
        None,
    )

    chunk_rank = next(
        (
            rank
            for rank, chunk in enumerate(candidates, start=1)
            if chunk.chunk_id in reference_chunk_ids
        ),
        None,
    )

    result = {
        "configuration": collection_name,
        "question": item["question"],
        "source_title": item.get("source_title", ""),
        "document_rank": doc_rank,
        "chunk_rank": chunk_rank,
        "top1_title": candidates[0].title if candidates else "",
        "top3_titles": " | ".join(
            chunk.title for chunk in candidates[:3]
        )}

    #Format
    result.update({
        "doc_recall_at_20": doc_metrics_20["recall_at_k"],
        "doc_hit_rate_at_20": doc_metrics_20["hit_rate_at_k"],
        "doc_mrr_at_20": doc_metrics_20["mrr_at_k"],
        "doc_recall_at_3": doc_metrics_3["recall_at_k"],
        "doc_hit_rate_at_3": doc_metrics_3["hit_rate_at_k"],
        "doc_mrr_at_3": doc_metrics_3["mrr_at_k"],
        "chunk_recall_at_20": chunk_metrics_20["recall_at_k"],
        "chunk_hit_rate_at_20": chunk_metrics_20["hit_rate_at_k"],
        "chunk_mrr_at_20": chunk_metrics_20["mrr_at_k"],
        "chunk_recall_at_3": chunk_metrics_3["recall_at_k"],
        "chunk_hit_rate_at_3": chunk_metrics_3["hit_rate_at_k"],
        "chunk_mrr_at_3": chunk_metrics_3["mrr_at_k"]})

    return result


#Function to print average retrieval metrics
def print_summary(results, label):
    print(f"\n========== {label.upper()} ==========")

    metric_names = [
        "doc_recall_at_20",
        "doc_recall_at_3",
        "doc_mrr_at_20",
        "doc_mrr_at_3",
        "chunk_recall_at_20",
        "chunk_recall_at_3",
        "chunk_mrr_at_20",
        "chunk_mrr_at_3",
    ]

    for metric in metric_names:
        score = mean(row[metric] for row in results)
        print(f"{metric}: {score:.3f}")


def main():

    # We load approved evaluation questions.
    with open(EVAL_PATH, "r", encoding="utf-8") as file:
        all_examples = json.load(file)

    eval_set = [item for item in all_examples if item.get("review_status") == "approved"]

    if not eval_set:
        raise ValueError("No approved evaluation examples found.")

    print(f"Approved evaluation questions: {len(eval_set)}")

    client = get_client()

    # Validate that the collections differ only in embeddings.
    validate_collections(client)

    all_results = {
        "baseline": [],
        "title_abstract": []}

    # Evaluate both collections with identical questions
    for label, collection_name in COLLECTIONS.items():

        print(f"\nEvaluating: {collection_name}")

        for index, item in enumerate(eval_set, start=1):

            print(f"  [{index}/{len(eval_set)}] " f"{item['question'][:65]}...")
            result = evaluate_question(item,collection_name,)
            result["configuration"] = label
            all_results[label].append(result)

    # Print aggregate results.
    print_summary(all_results["baseline"], "Baseline")
    print_summary(all_results["title_abstract"], "Title + Abstract")

    # Calculate deltas for primary document-level metrics.
    print("\n========== EXPERIMENT DELTAS ==========")

    primary_metrics = [
        "doc_recall_at_20",
        "doc_recall_at_3",
        "doc_mrr_at_20",
        "doc_mrr_at_3"]

    for metric in primary_metrics:

        baseline_score = mean(row[metric] for row in all_results["baseline"])
        experiment_score = mean(row[metric] for row in all_results["title_abstract"])
        delta = experiment_score - baseline_score

        print(
            f"{metric}: "
            f"{baseline_score:.3f} -> {experiment_score:.3f} "
            f"({'+' if delta >= 0 else ''}{delta:.3f})"
        )

    # Save per-question results.
    rows = (all_results["baseline"] + all_results["title_abstract"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH,"w",encoding="utf-8-sig",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nPer-question results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
