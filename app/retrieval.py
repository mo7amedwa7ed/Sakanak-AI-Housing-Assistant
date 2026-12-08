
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


# Supported document types
ALLOWED_DOCUMENT_TYPES = {
    "apartment",
    "bed",
    "faq"
}


def get_vector_id(document_type, document_id):
    """
    Create a unique ChromaDB ID.
    """
    return f"{document_type}_{document_id}"


def upsert_document(
    document_type,
    document_id,
    text,
    metadata
):
    """
    Add a new document or update an existing one.
    """

    if document_type not in ALLOWED_DOCUMENT_TYPES:
        raise ValueError("Invalid document type")

    if not document_id or not isinstance(document_id, str):
        raise ValueError("Invalid document ID")

    if not text or not isinstance(text, str):
        raise ValueError("Document text cannot be empty")

    metadata = dict(metadata)

    # Keep MongoDB ID and document type consistent
    metadata["document_id"] = document_id
    metadata["document_type"] = document_type

    # ChromaDB accepts only simple metadata values
    for key, value in metadata.items():
        if not isinstance(value, (str, int, float, bool)):
            raise ValueError(
                f"Invalid metadata value for: {key}"
            )

    # E5 passage embedding
    embedding = model.encode(
        ["passage: " + text],
        normalize_embeddings=True
    )

    vector_id = get_vector_id(
        document_type,
        document_id
    )

    collection.upsert(
        ids=[vector_id],
        documents=[text],
        embeddings=embedding.tolist(),
        metadatas=[metadata]
    )

    return {
        "id": document_id,
        "document_type": document_type,
        "message": "Document indexed successfully"
    }


def delete_document(document_type, document_id):
    """
    Delete a document from ChromaDB.
    """

    if document_type not in ALLOWED_DOCUMENT_TYPES:
        raise ValueError("Invalid document type")

    vector_id = get_vector_id(
        document_type,
        document_id
    )

    collection.delete(
        ids=[vector_id]
    )

    return {
        "id": document_id,
        "document_type": document_type,
        "message": "Document deleted successfully"
    }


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
            "id": metadata.get("document_id", doc_id),
            "document_type": metadata.get("document_type"),
            "metadata": metadata,
            "distance": distance
        })

    return formatted_results




def rebuild_index(documents):
    """
    Add or update multiple documents in ChromaDB.
    Existing documents not included in the request are preserved.
    """

    if not documents:
        raise ValueError("Documents list cannot be empty")

    ids = []
    texts = []
    metadatas = []

    for item in documents:
        document_type = item["document_type"]
        document_id = item["document_id"]
        text = item["text"]
        metadata = dict(item["metadata"])

        if document_type not in ALLOWED_DOCUMENT_TYPES:
            raise ValueError(
                f"Invalid document type: {document_type}"
            )

        if not isinstance(document_id, str) or not document_id:
            raise ValueError("Invalid document ID")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Document text cannot be empty")

        metadata["document_id"] = document_id
        metadata["document_type"] = document_type

        for key, value in metadata.items():
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(
                    f"Invalid metadata value for: {key}"
                )

        ids.append(get_vector_id(document_type, document_id))
        texts.append(text)
        metadatas.append(metadata)

    embeddings = model.encode(
        ["passage: " + text for text in texts],
        normalize_embeddings=True,
        show_progress_bar=False
    )

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return {
        "indexed_count": len(ids),
        "message": "Index rebuilt successfully"
    }
