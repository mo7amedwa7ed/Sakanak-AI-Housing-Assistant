
import os
import hmac

from fastapi import FastAPI, HTTPException, Depends, Header
from pydantic import BaseModel, Field

from app.retrieval import semantic_search, format_search_results

from dotenv import load_dotenv

load_dotenv()


app = FastAPI(
    title="SAKANAK AI Service",
    description="Retrieval-based AI Housing Assistant",
    version="1.0.0"
)




class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    n_results: int = Field(default=3, ge=1, le=10)
    document_type: str | None = None
    gender_policy: str | None = None
    university: str | None = None
    max_price: float | None = Field(default=None, gt=0)
    available_only: bool = False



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
