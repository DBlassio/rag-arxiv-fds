
# Hybrid Retrieval Module
from dataclasses import dataclass
from src.retrieval import RetrievedChunk, retrieve_with_trace
from src.bm25_retrieval import BM25Retriever, BM25Result, normalize_arxiv_id


#Config
COLLECTION_NAME = "arxiv_abstracts_title_abstract"

#Sensibility
RRF_K = 60


# Hybrid result
@dataclass
class HybridResult:
    chunk_id: str
    text: str
    title: str
    arxiv_id: str

    # Final RRF score
    rrf_score: float

    # Original rankings
    dense_rank: int | None = None
    bm25_rank: int | None = None

    # Original retrieval scores (for inspection)
    dense_distance: float | None = None
    bm25_score: float | None = None


#Our Reciprocal Rank Fusion
def fuse_rankings(dense_results: list[RetrievedChunk],bm25_results: list[BM25Result],rrf_k: int = RRF_K) -> list[HybridResult]:

    fused_results: dict[str, HybridResult] = {}

    # 1. Add Dense contributions
    for rank, chunk in enumerate(dense_results, start=1):
        score = 1.0 / (rrf_k + rank)

        fused_results[chunk.chunk_id] = HybridResult(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            title=chunk.title,
            arxiv_id=normalize_arxiv_id(chunk.arxiv_id),
            rrf_score=score,
            dense_rank=rank,
            dense_distance=chunk.distance)

    # 2. Add BM25 contributions 
    for rank, chunk in enumerate(bm25_results, start=1):
        
        score = 1.0 / (rrf_k + rank)

        # If the chunk already exists in Dense Results
        if chunk.chunk_id in fused_results:
            result = fused_results[chunk.chunk_id]
            result.rrf_score += score
            result.bm25_rank = rank
            result.bm25_score = chunk.bm25_score
        
        # If the chunk was found only by BM25    
        else:
                fused_results[chunk.chunk_id] = HybridResult(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                title=chunk.title,
                arxiv_id=normalize_arxiv_id(chunk.arxiv_id),
                rrf_score=score,
                bm25_rank=rank,
                bm25_score=chunk.bm25_score)

    # 3. Sort by final RRF score
    def sorting_key(result: HybridResult):

        available_ranks = [rank for rank in (result.dense_rank, result.bm25_rank) if rank is not None]

        return (
            -result.rrf_score,
            min(available_ranks),
            result.chunk_id)

    return sorted(fused_results.values(),key=sorting_key)


# Hybrid Retriever
class HybridRetriever:
    def __init__(self,collection_name: str = COLLECTION_NAME,rrf_k: int = RRF_K):

        self.collection_name = collection_name
        self.rrf_k = rrf_k

        # Build BM25 index once, not for every query.
        self.bm25_retriever = BM25Retriever(collection_name=collection_name)

    def search(self,question: str,top_k: int = 20,) -> list[HybridResult]:
        """Retrieve and fuse Dense and BM25 results."""
    
        # 1. Dense Retrieval
        dense_trace = retrieve_with_trace(
            question=question,
            n_results=top_k,
            use_reranking=False,
            n_candidates=top_k,
            collection_name=self.collection_name)
        dense_results = dense_trace.candidates

        # 2. BM25 Retrieval
        bm25_results = self.bm25_retriever.search(
            query=question,
            top_k=top_k)

        # 3. Reciprocal Rank Fusion
        hybrid_results = fuse_rankings(
            dense_results=dense_results,
            bm25_results=bm25_results,
            rrf_k=self.rrf_k)

        # Return the final hybrid ranking.
        return hybrid_results[:top_k]
