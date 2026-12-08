import os
import chromadb

from sentence_transformers import SentenceTransformer


# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHROMA_DB_PATH = os.path.join(
    BASE_DIR,
    "Data",
    "chroma_db"
)


# Load embedding model
MODEL_NAME = "intfloat/multilingual-e5-small"

model = SentenceTransformer(MODEL_NAME)


# Connect to ChromaDB
client = chromadb.PersistentClient(
    path=CHROMA_DB_PATH
)

collection = client.get_collection(
    name="sakanak_documents"
)


def semantic_search(
    query,
    n_results=3,
    document_type=None,
    gender_policy=None,
    university=None,
    max_price=None,
    available_only=False
):
    query_embedding = model.encode(
        ["query: " + query],
        normalize_embeddings=True
    )

    filters = []

    if document_type:
        filters.append({"document_type": document_type})

    if gender_policy:
        filters.append({"gender_policy": gender_policy})

    if university:
        filters.append({"university": university})

    if max_price is not None:
        filters.append({"price": {"$lte": float(max_price)}})

    if available_only and document_type == "bed":
        filters.append({"bed_status": "available"})
        filters.append({"property_status": "active"})

    where_filter = None

    if len(filters) == 1:
        where_filter = filters[0]

    elif len(filters) > 1:
        where_filter = {"$and": filters}

    query_params = {
        "query_embeddings": query_embedding.tolist(),
        "n_results": n_results,
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    if where_filter:
        query_params["where"] = where_filter

    results = collection.query(**query_params)

    return results



def format_search_results(results):
    formatted_results = []

    ids = results["ids"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc_id, metadata, distance in zip(
        ids,
        metadatas,
        distances
    ):
        formatted_results.append({
            "id": doc_id,
            "document_type": metadata.get("document_type"),
            "metadata": metadata,
            "distance": distance
        })

    return formatted_results