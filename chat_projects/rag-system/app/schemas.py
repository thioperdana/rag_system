from pydantic import BaseModel

class AskRequest(BaseModel):
    question: str
    top_k: int = 5

class AskResponse(BaseModel):
    answer: str
    sources: list
    retrieval_ms: float
    generation_ms: float
