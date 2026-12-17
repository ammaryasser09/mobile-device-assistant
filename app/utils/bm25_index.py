
from rank_bm25 import BM25Okapi
from app.data.devices import DEVICE_DOCUMENTS



tokenized_documents = [
    document.lower().split()
    for document in DEVICE_DOCUMENTS
]


bm25_index = BM25Okapi(tokenized_documents)


def bm25_search(query: str, top_k: int = 3):
    tokenized_query = query.lower().split()

    scores = bm25_index.get_scores(tokenized_query)

    top_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "document": DEVICE_DOCUMENTS[index],
            "score": float(scores[index])
        })

    return results
