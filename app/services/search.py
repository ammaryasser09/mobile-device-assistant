
from app.utils.bm25_index import bm25_search
from app.utils.embeddings import dense_search


def hybrid_search(query: str, top_k: int = 3):

    bm25_results = bm25_search(query, top_k=top_k)
    dense_results = dense_search(query, top_k=top_k)

    fused_scores = {}

    k = 60

    for rank, result in enumerate(bm25_results, start=1):
        document = result["document"]

        fused_scores[document] = (
            fused_scores.get(document, 0) +
            1 / (k + rank)
        )

    for rank, result in enumerate(dense_results, start=1):
        document = result["document"]

        fused_scores[document] = (
            fused_scores.get(document, 0) +
            1 / (k + rank)
        )

    sorted_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        {
            "document": document,
            "score": float(score)
        }
        for document, score in sorted_results[:top_k]
    ]
