from contextlib import asynccontextmanager
import time

from fastapi import FastAPI
from qdrant_client.http.exceptions import ResponseHandlingException

from app.logger import setup_logging, get_logger
from app.qdrant_db import init_collection
from app.api.v1.api import api_router

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("Starting RAG API...")
    
    max_retries = 10
    for i in range(max_retries):
        try:
            init_collection()
            break
        except Exception as e:
            logger.warning(f"Failed to connect to Qdrant (attempt {i+1}/{max_retries}): {e}")
            if i == max_retries - 1:
                logger.error("Could not connect to Qdrant after retries")
                raise e
            time.sleep(2)
            
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="RAG System API",
    description="API untuk tanya jawab berdasarkan dokumen PDF",
    lifespan=lifespan,
)

@app.get("/")
def health():
    return {"status": "ok"}

app.include_router(api_router, prefix="/api/v1")
