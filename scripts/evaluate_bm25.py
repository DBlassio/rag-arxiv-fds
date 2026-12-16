
# We evaluate BM25 retrieval on the approved evaluation dataset and compute ranking metrics.
import csv
import json
import sys
from pathlib import Path
from statistics import mean

# Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bm25_retrieval import BM25Retriever
from src.retrieval_metrics import calculate_ranking_metrics


EVAL_PATH = PROJECT_ROOT / "eval" / "eval_set_v2.json"
OUTPUT_PATH = PROJECT_ROOT / "eval" / "bm25_results.csv"

# Number of top-k candidates to retrieve for evaluation.
TOP_K = 20

# Position values for which to compute ranking metrics (e.g., Precision@k, Recall@k, MRR@k) 
EVALUATION_K_VALUES = [3, 20]


# Helpers Functions
#Return the rank of the first relevant result in the retrieved list
def get_rank(retrieved_ids: list[str], reference_ids: set[str]):
    for rank, retrieved_id in enumerate(retrieved_ids, start=1):
        if retrieved_id in reference_ids:
            return rank
    return None

# Load the evaluation set from the JSON file and filter for approved examples.
def load_evaluation_set() -> list[dict]:
    with open(EVAL_PATH, "r", encoding="utf-8") as file:
        examples = json.load(file)
    return [item for item in examples if item.get("review_status") == "approved"]


# Main evaluation
def main():

    #We load our evaluation set
    eval_set = load_evaluation_set()

    #We initialize the BM25 retriever
    retriever = BM25Retriever()

    print("\n========== BM25 EVALUATION ==========")
    print(f"Approved questions: {len(eval_set)}")
    print(f"Indexed chunks: {len(retriever.records)}")
    print(f"Candidate pool: {TOP_K}")

    evaluation_rows = []

    for item in eval_set:

        question = item["question"]

        reference_doc_ids = {retriever_id for retriever_id in (item.get("reference_doc_ids", []))}

        # Normalize reference arXiv IDs.
        reference_doc_ids = {str(doc_id).rstrip("/").split("/")[-1] for doc_id in reference_doc_ids}
        reference_chunk_ids = set(item.get("reference_chunk_ids", []))

        # BM25 retrieval.
        results = retriever.search(query=question,top_k=TOP_K)
        retrieved_doc_ids = [result.arxiv_id for result in results]
        retrieved_chunk_ids = [result.chunk_id for result in results]

        # First relevant ranks.
        doc_rank = get_rank(retrieved_doc_ids,reference_doc_ids)
        chunk_rank = get_rank(retrieved_chunk_ids,reference_chunk_ids)

        row = {
            "question": question,
            "source_title": item.get("source_title", ""),
            "bm25_doc_rank": doc_rank or "",
            "bm25_chunk_rank": chunk_rank or ""}

        # Calculate document-level and chunk-level metrics.
        for k in EVALUATION_K_VALUES:

            doc_metrics = calculate_ranking_metrics(
                retrieved_ids=retrieved_doc_ids,
                reference_ids=list(reference_doc_ids),
                k=k)

            chunk_metrics = calculate_ranking_metrics(
                retrieved_ids=retrieved_chunk_ids,
                reference_ids=list(reference_chunk_ids),
                k=k)

            for metric, value in doc_metrics.items():
                row[f"doc_{metric}_{k}"] = value

            for metric, value in chunk_metrics.items():
                row[f"chunk_{metric}_{k}"] = value

        evaluation_rows.append(row)


    #Results 
    metric_columns = [
        column
        for column in evaluation_rows[0]
        if column.startswith(("doc_", "chunk_"))]

    print("\n========== AGGREGATED RESULTS ==========")

    aggregate_results = {}

    for metric in metric_columns:

        value = mean(row[metric] for row in evaluation_rows)
        aggregate_results[metric] = value
        print(f"{metric}: {value:.4f}")

    # --------------------------------------------------
    # Inspect STA query
    # --------------------------------------------------

    print("\n========== STA QUERY ==========")

    for item, results in zip(eval_set, evaluation_rows):

        if "sta" in item["question"].casefold():

            print("Question:", item["question"])
            print("Expected paper:", item.get("source_title"))
            print("Document rank:", results["bm25_doc_rank"])
            print("Chunk rank:", results["bm25_chunk_rank"])

            break

    # Save the evaluation results to a CSV file.
    OUTPUT_PATH.parent.mkdir(parents=True,exist_ok=True)

    fieldnames = list(evaluation_rows[0].keys())

    with open(OUTPUT_PATH,"w",encoding="utf-8-sig",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(evaluation_rows)

    print("\nResults saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
