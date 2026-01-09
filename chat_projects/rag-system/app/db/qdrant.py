from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.core.config import QDRANT_URL, QDRANT_COLLECTION
from app.core.logging import get_logger

logger = get_logger(__name__)

# Client global - init sekali aja
client = QdrantClient(url=QDRANT_URL)


def init_collection():
    """Buat collection kalau belum ada. Dimensi 1536 untuk text-embedding-3-small"""
    collections = client.get_collections().collections
    exists = any(c.name == QDRANT_COLLECTION for c in collections)

    if not exists:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=models.VectorParams(
                size=1536, distance=models.Distance.COSINE  # dimensi embedding OpenAI
            ),
        )
        logger.info(f"Created collection: {QDRANT_COLLECTION}")
    else:
        logger.info(f"Collection {QDRANT_COLLECTION} sudah ada")


def check_doc_exists(doc_hash: str) -> bool:
    """Cek apakah dokumen sudah pernah diindex berdasarkan hash"""
    result = client.scroll(
        collection_name=QDRANT_COLLECTION,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id", match=models.MatchValue(value=doc_hash)
                )
            ]
        ),
        limit=1,
    )
    return len(result[0]) > 0


def save_chunks(chunks: list, vectors: list):
    """Simpan chunks ke Qdrant"""
    points = []
    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        points.append(
            models.PointStruct(id=chunk["chunk_id"], vector=vector, payload=chunk)
        )

    client.upsert(collection_name=QDRANT_COLLECTION, points=points)
    logger.info(f"Saved {len(points)} chunks to Qdrant")


def search_similar(query_vector: list, top_k: int, threshold: float):
    """Cari dokumen yang mirip dengan query"""
    results = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        limit=top_k,
        score_threshold=threshold,
    ).points
    return results
