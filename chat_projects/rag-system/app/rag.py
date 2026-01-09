import time
from openai import OpenAI
from app.config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    LLM_MODEL,
    TOP_K,
    SCORE_THRESHOLD,
)
from app.qdrant_db import search_similar
from app.logger import get_logger

logger = get_logger("rag")

# OpenAI client
openai_client = OpenAI(api_key=OPENAI_API_KEY)

SYSTEM_PROMPT = """Anda adalah asisten yang menjawab pertanyaan berdasarkan dokumen.

Aturan:
- Jawab HANYA dari konteks yang diberikan
- Jika tidak ada info relevan, katakan "Maaf, tidak ditemukan dalam dokumen"
- Jawab dengan ringkas dan jelas"""

NO_CONTEXT_MSG = "Maaf, tidak ditemukan dokumen yang relevan untuk pertanyaan Anda."


def get_embedding(text: str) -> list:
    """Generate embedding dari teks"""
    response = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return response.data[0].embedding


def get_embeddings_batch(texts: list) -> list:
    """Generate embedding untuk banyak teks sekaligus"""
    response = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [r.embedding for r in response.data]


def ask(question: str, top_k: int = None):
    """Main RAG function - cari dokumen relevan lalu generate jawaban"""
    top_k = top_k or TOP_K

    logger.info(f"Question: {question[:100]}...")

    # 1. Embed question
    start = time.time()
    query_vector = get_embedding(question)

    # 2. Search similar docs
    results = search_similar(query_vector, top_k, SCORE_THRESHOLD)
    retrieval_time = (time.time() - start) * 1000

    logger.info(f"Found {len(results)} chunks in {retrieval_time:.0f}ms")

    # 3. Kalau ga ada hasil, return early
    if not results:
        logger.warning("No relevant context found")
        return {
            "answer": NO_CONTEXT_MSG,
            "sources": [],
            "retrieval_ms": retrieval_time,
            "generation_ms": 0,
        }

    # 4. Build context dari hasil search
    context_parts = []
    sources = []

    for r in results:
        payload = r.payload
        context_parts.append(
            f"[{payload['filename']}, hal {payload['page']}]\n{payload['text']}"
        )
        sources.append(
            {
                "filename": payload["filename"],
                "page": payload["page"],
                "score": round(r.score, 3),
                "snippet": payload["text"][:150] + "...",
            }
        )

    context = "\n\n".join(context_parts)

    # Log dokumen yang dipakai
    for s in sources:
        logger.info(f"  - {s['filename']} p{s['page']} (score={s['score']})")

    # 5. Generate answer dengan LLM
    start = time.time()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Konteks:\n{context}\n\nPertanyaan: {question}"},
    ]

    response = openai_client.chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=0.1  # biar lebih konsisten
    )

    answer = response.choices[0].message.content
    generation_time = (time.time() - start) * 1000

    logger.info(f"Generated answer in {generation_time:.0f}ms")

    return {
        "answer": answer,
        "sources": sources,
        "retrieval_ms": round(retrieval_time, 2),
        "generation_ms": round(generation_time, 2),
    }
