from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.logger import setup_logging, get_logger
from app.qdrant_db import init_collection, check_doc_exists, save_chunks
from app.pdf_utils import get_file_hash, extract_text, create_chunks
from app.rag import get_embeddings_batch, ask

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("Starting RAG API...")
    
    import time
    from qdrant_client.http.exceptions import ResponseHandlingException
    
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

# === Request/Response Models ===

class AskRequest(BaseModel):
    question: str
    top_k: int = 5

class AskResponse(BaseModel):
    answer: str
    sources: list
    retrieval_ms: float
    generation_ms: float

# === Endpoints ===

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/documents")
async def upload_documents(files: list[UploadFile] = File(...)):
    """Upload dan index dokumen PDF"""
    results = []

    for file in files:
        # Validasi tipe file
        if not file.filename.lower().endswith(".pdf"):
            results.append(
                {
                    "filename": file.filename,
                    "status": "error",
                    "message": "Bukan file PDF",
                }
            )
            continue

        try:
            content = await file.read()

            # Cek hash untuk idempotency
            doc_hash = get_file_hash(content)

            if check_doc_exists(doc_hash):
                results.append(
                    {
                        "filename": file.filename,
                        "status": "skipped",
                        "message": "Dokumen sudah pernah diupload",
                    }
                )
                continue

            # Proses PDF
            pages = extract_text(content)
            if not pages:
                results.append(
                    {
                        "filename": file.filename,
                        "status": "error",
                        "message": "Tidak bisa ekstrak teks dari PDF",
                    }
                )
                continue

            # Buat chunks
            chunks = create_chunks(pages, doc_hash, file.filename)

            # Generate embeddings
            texts = [c["text"] for c in chunks]
            vectors = get_embeddings_batch(texts)

            # Simpan ke Qdrant
            save_chunks(chunks, vectors)

            results.append(
                {
                    "filename": file.filename,
                    "status": "indexed",
                    "chunks": len(chunks),
                    "document_id": doc_hash[:12] + "...",
                }
            )

        except Exception as e:
            logger.error(f"Error processing {file.filename}: {e}")
            results.append(
                {"filename": file.filename, "status": "error", "message": str(e)}
            )

    return {"results": results}


@app.post("/ask", response_model=AskResponse)
def ask_question(req: AskRequest):
    """Tanya jawab berdasarkan dokumen yang sudah diupload"""
    if not req.question.strip():
        raise HTTPException(400, "Pertanyaan tidak boleh kosong")

    result = ask(req.question, req.top_k)
    return result
