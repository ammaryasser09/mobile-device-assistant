
import logging
import os

from fastapi import FastAPI, HTTPException
from dotenv import load_dotenv

from app.schema.device import (
    ExtractRequest,
    ExtractResponse,
    SearchRequest,
    SearchResponse
)

from app.services.extraction import extract_device_info
from app.services.search import hybrid_search


# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Load environment variables
load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "qwen2.5:7b")


# Create FastAPI application
app = FastAPI(
    title="Mobile Device Assistant API",
    description="API for device information extraction and hybrid search",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Mobile Device Assistant API is running"
    }


@app.post("/extract", response_model=ExtractResponse)
def extract_device(request: ExtractRequest):

    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )

    if len(request.text) > 500:
        raise HTTPException(
            status_code=400,
            detail="Text must not exceed 500 characters"
        )

    try:
        result = extract_device_info(
            request.text,
            MODEL_NAME
        )
        return result

    except Exception:
        logger.exception("Device extraction error")
        raise HTTPException(
            status_code=500,
            detail="Device extraction failed"
        )


@app.post("/search", response_model=SearchResponse)
def search_devices(request: SearchRequest):

    if not request.q.strip():
        raise HTTPException(
            status_code=400,
            detail="Search query cannot be empty"
        )

    if len(request.q) > 500:
        raise HTTPException(
            status_code=400,
            detail="Query must not exceed 500 characters"
        )

    try:
        results = hybrid_search(request.q)
        return {"results": results}

    except Exception:
        logger.exception("Device search error")
        raise HTTPException(
            status_code=500,
            detail="Search operation failed"
        )
