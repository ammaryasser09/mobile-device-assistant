
from sentence_transformers import SentenceTransformer
from app.data.devices import DEVICE_DOCUMENTS
import numpy as np


embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


document_embeddings = embedding_model.encode(
    DEVICE_DOCUMENTS,
    convert_to_numpy=True,
    normalize_embeddings=True
)


def dense_search(query: str, top_k: int = 3):

    query_embedding = embedding_model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores = np.dot(
        document_embeddings,
        query_embedding
    )

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "document": DEVICE_DOCUMENTS[index],
            "score": float(scores[index])
        })

    return results
