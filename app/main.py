
import os
import hmac

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, Depends, Header
from pydantic import BaseModel, Field

from app.retrieval import (
    semantic_search,
    format_search_results,
    upsert_document,
    delete_document,
    rebuild_index
)


app = FastAPI(
    title="SAKANAK AI Service",
    description="Retrieval-based AI Housing Assistant",
    version="1.0.0"
)


# =========================
# Request Models
# =========================

class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    n_results: int = Field(default=3, ge=1, le=10)
    document_type: str | None = None
    gender_policy: str | None = None
    university: str | None = None
    max_price: float | None = Field(default=None, gt=0)
    available_only: bool = False


class IndexRequest(BaseModel):
    text: str = Field(min_length=1)
    metadata: dict[str, str | int | float | bool]


class IndexDocument(BaseModel):
    document_type: str
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: dict[str, str | int | float | bool]


class RebuildRequest(BaseModel):
    documents: list[IndexDocument] = Field(min_length=1)


# =========================
# API Key Authentication
# =========================

def verify_api_key(
    x_api_key: str = Header(..., alias="X-API-Key")
):
    expected_key = os.getenv("SAKANAK_API_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured"
        )

    if not hmac.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid API Key"
        )


# =========================
# Basic Endpoints
# =========================

@app.get("/")
def home():
    return {
        "message": "SAKANAK AI Service is running!"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# =========================
# Search Endpoint
# =========================

@app.post("/search")
def search(
    request: SearchRequest,
    _: None = Depends(verify_api_key)
):
    try:
        results = semantic_search(
            query=request.query,
            n_results=request.n_results,
            document_type=request.document_type,
            gender_policy=request.gender_policy,
            university=request.university,
            max_price=request.max_price,
            available_only=request.available_only
        )

        return {
            "query": request.query,
            "total_results": len(results["ids"][0]),
            "results": format_search_results(results)
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the search"
        )


# =========================
# Index Upsert Endpoint
# =========================

@app.put("/index/{document_type}/{document_id}")
def index_document(
    document_type: str,
    document_id: str,
    request: IndexRequest,
    _: None = Depends(verify_api_key)
):
    try:
        result = upsert_document(
            document_type=document_type,
            document_id=document_id,
            text=request.text,
            metadata=request.metadata
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while indexing the document"
        )


# =========================
# Index Delete Endpoint
# =========================

@app.delete("/index/{document_type}/{document_id}")
def remove_indexed_document(
    document_type: str,
    document_id: str,
    _: None = Depends(verify_api_key)
):
    try:
        result = delete_document(
            document_type=document_type,
            document_id=document_id
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while deleting the document"
        )


# =========================
# Bulk Index Rebuild Endpoint
# =========================

@app.post("/index/rebuild")
def rebuild(
    request: RebuildRequest,
    _: None = Depends(verify_api_key)
):
    try:
        documents = [
            document.model_dump()
            for document in request.documents
        ]

        return rebuild_index(documents)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while rebuilding the index"
        )
