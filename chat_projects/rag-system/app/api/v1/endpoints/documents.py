from fastapi import APIRouter, UploadFile, File
from app.core.logging import get_logger
from app.db.qdrant import check_doc_exists, save_chunks
from app.services.pdf_service import get_file_hash, extract_text, create_chunks
from app.services.rag_service import get_embeddings_batch

router = APIRouter()
logger = get_logger(__name__)

@router.post("/documents")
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
