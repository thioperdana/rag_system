import hashlib
import uuid
from io import BytesIO

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.core.logging import get_logger

logger = get_logger(__name__)


def get_file_hash(content: bytes) -> str:
    """Hash SHA256 untuk cek duplikat dokumen"""
    return hashlib.sha256(content).hexdigest()


def extract_text(content: bytes) -> list:
    """Ekstrak teks dari PDF per halaman"""
    pages = []
    reader = PdfReader(BytesIO(content))

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            pages.append({"page": i, "text": text.strip()})

    logger.info(f"Extracted {len(pages)} pages")
    return pages


def create_chunks(pages: list, doc_id: str, filename: str) -> list:
    """Split teks jadi chunks dengan overlap"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )

    all_chunks = []
    for page in pages:
        texts = splitter.split_text(page["text"])

        for text in texts:
            all_chunks.append(
                {
                    "chunk_id": str(uuid.uuid4()),
                    "document_id": doc_id,
                    "filename": filename,
                    "page": page["page"],
                    "text": text,
                }
            )

    logger.info(f"Created {len(all_chunks)} chunks")
    return all_chunks
