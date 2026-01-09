import time
from openai import OpenAI
from app.core.config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    LLM_MODEL,
    TOP_K,
    SCORE_THRESHOLD,
    MAX_CONTEXT_CHARS,
    MAX_RESPONSE_TOKENS,
)
from app.core.constants import SYSTEM_PROMPT_TEMPLATE, NO_CONTEXT_MSG
from app.db.qdrant import search_similar
from app.core.logging import get_logger

logger = get_logger("rag")

# OpenAI client
openai_client = OpenAI(api_key=OPENAI_API_KEY)


def get_embedding(text: str) -> list:
    """Generate embedding dari teks"""
    response = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return response.data[0].embedding


def get_embeddings_batch(texts: list) -> list:
    """Generate embedding untuk banyak teks sekaligus"""
    response = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [r.embedding for r in response.data]


def build_context_with_limit(results, max_chars: int = MAX_CONTEXT_CHARS):
    """Build context dengan character limit (approx 4 chars = 1 token)"""
    context_parts = []
    sources = []
    total_chars = 0

    for r in results:
        payload = r.payload
        chunk_text = f"[{payload['filename']}, hal {payload['page']}]\n{payload['text']}"
        chunk_chars = len(chunk_text)

        # Kalau sudah melebihi limit, stop
        if total_chars + chunk_chars > max_chars:
            break

        context_parts.append(chunk_text)
        total_chars += chunk_chars
        sources.append(
            {
                "filename": payload["filename"],
                "page": payload["page"],
                "score": round(r.score, 3),
                "snippet": payload["text"][:150] + "...",
            }
        )

    context = "\n\n".join(context_parts)
    return context, sources, total_chars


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

    # 4. Build context dengan limit
    context, sources, context_chars = build_context_with_limit(results, MAX_CONTEXT_CHARS)

    logger.info(f"Built context with {context_chars} chars (~{context_chars // 4} tokens) from {len(sources)} chunks")

    # Log dokumen yang dipakai
    for s in sources:
        logger.info(f"  - {s['filename']} p{s['page']} (score={s['score']})")

    # 5. Generate answer dengan LLM
    start = time.time()

    # Build system prompt dengan token limit
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(max_tokens=MAX_RESPONSE_TOKENS)

    messages = [
        {"role": "system", "content": system_prompt},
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
