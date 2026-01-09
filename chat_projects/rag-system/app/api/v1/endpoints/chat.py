from fastapi import APIRouter, HTTPException
from app.schemas import AskRequest, AskResponse
from app.services.rag_service import ask

router = APIRouter()

@router.post("/ask", response_model=AskResponse)
def ask_question(req: AskRequest):
    """Tanya jawab berdasarkan dokumen yang sudah diupload"""
    if not req.question.strip():
        raise HTTPException(400, "Pertanyaan tidak boleh kosong")

    result = ask(req.question, req.top_k)
    return result
