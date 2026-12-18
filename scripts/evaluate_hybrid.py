
# Our script to evaluate Hybrid Retrieval using Dense + BM25 + RRF
import csv
import json
import sys
from pathlib import Path
from statistics import mean

#Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hybrid_retrieval import HybridRetriever, COLLECTION_NAME as HYBRID_COLLECTION_NAME
from src.retrieval_metrics import calculate_ranking_metrics
from src.vectorstore import get_client

#Paths
EVAL_PATH = PROJECT_ROOT / "eval" / "eval_set_v2.json"
OUTPUT_PATH = PROJECT_ROOT / "eval" / "hybrid_results.csv"

#Top K
TOP_K = 20
#Sensibiliity (RRF)
RRF_K = 60

#Metrics
EVALUATION_K_VALUES = [3, 20]


# Helper functions
def normalize_arxiv_id(arxiv_id: str) -> str:
    return str(arxiv_id or "").rstrip("/").split("/")[-1]


def get_rank(retrieved_ids: list[str],reference_ids: set[str]) -> int | None:
    for rank, retrieved_id in enumerate(retrieved_ids, start=1):
        if retrieved_id in reference_ids:
            return rank
    return None


def load_evaluation_set() -> list[dict]:
    with open(EVAL_PATH, "r", encoding="utf-8") as file:
        examples = json.load(file)
    return [item for item in examples if item.get("review_status") == "approved"]


# Main evaluation
def main():
    eval_set = load_evaluation_set()

    # Initialize Hybrid Retriever once.
    retriever = HybridRetriever(collection_name=HYBRID_COLLECTION_NAME,rrf_k=RRF_K)

    # Verify Dense and BM25 use the same collection
    dense_collection = get_client().get_collection(HYBRID_COLLECTION_NAME)

    dense_count = dense_collection.count()
    bm25_count = len(retriever.bm25_retriever.records)

    print("\n========== HYBRID CONFIGURATION ==========")
    print("Collection:", HYBRID_COLLECTION_NAME)
    print("Dense chunks:", dense_count)
    print("BM25 chunks:", bm25_count)
    print("RRF k:", RRF_K)

    if dense_count != bm25_count:
        raise RuntimeError("Dense and BM25 are using different corpus sizes.")

    print("\n========== HYBRID RETRIEVAL EVALUATION ==========")
    print(f"Approved questions: {len(eval_set)}")
    print(f"Indexed chunks: {len(retriever.bm25_retriever.records)}")
    print(f"Candidates per retriever: {TOP_K}")
    print(f"RRF k: {RRF_K}")

    evaluation_rows = []
    query_results = []

    # Evaluate each question
    for i, item in enumerate(eval_set, start=1):
        question = item["question"]

        reference_doc_ids = {normalize_arxiv_id(doc_id) for doc_id in item.get("reference_doc_ids", [])}
        reference_chunk_ids = set(item.get("reference_chunk_ids", []))

        # Hybrid retrieval.
        results = retriever.search(question=question,top_k=TOP_K)

        
        query_results.append(results)

        retrieved_doc_ids = [result.arxiv_id for result in results]
        retrieved_chunk_ids = [result.chunk_id for result in results]

        # First relevant ranks.
        doc_rank = get_rank(retrieved_doc_ids,reference_doc_ids)
        chunk_rank = get_rank(retrieved_chunk_ids,reference_chunk_ids)

        row = {
            "question": question,
            "source_title": item.get("source_title", ""),
            "hybrid_doc_rank": doc_rank or "",
            "hybrid_chunk_rank": chunk_rank or ""}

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

        print(
            f"[{i:02d}/{len(eval_set)}] "
            f"Document rank: {doc_rank or 'Not found'} | "
            f"Chunk rank: {chunk_rank or 'Not found'}"
        )

    # Our aggregate results:
    metric_columns = [
        column
        for column in evaluation_rows[0]
        if column.startswith(("doc_", "chunk_"))]

    print("\n========== AGGREGATED RESULTS ==========")

    for metric in metric_columns:
        value = mean(row[metric] for row in evaluation_rows)
        print(f"{metric}: {value:.4f}")

    
    # Inspect STA query (Example)
    print("\n========== STA QUERY ==========")
    for item, row, results in zip(eval_set,evaluation_rows,query_results):

        if "sta" in item["question"].casefold():
            print("Question:", item["question"])
            print("Expected paper:", item.get("source_title"))
            print("Hybrid document rank:", row["hybrid_doc_rank"])
            print("Hybrid chunk rank:", row["hybrid_chunk_rank"])
            reference_chunk_ids = set(item.get("reference_chunk_ids", []))

            reference_result = next((result 
                                     for result in results
                                     if result.chunk_id in reference_chunk_ids),
                                     None)

            if reference_result:

                print("RRF score:", round(reference_result.rrf_score, 6))
                print("Dense rank:", reference_result.dense_rank)
                print("BM25 rank:", reference_result.bm25_rank)

            break

    # Save results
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
