from fastapi import APIRouter
from app.api.v1.endpoints import documents, chat

api_router = APIRouter()

api_router.include_router(documents.router, tags=["documents"])
api_router.include_router(chat.router, tags=["chat"])
