import logging
import os
from logging.handlers import RotatingFileHandler

# Buat folder logs kalau belum ada
os.makedirs("logs", exist_ok=True)


def setup_logging():
    """Setup logging dengan file terpisah untuk tiap kategori"""

    # Format sederhana tapi informatif
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    # Handler untuk app.log - log umum
    app_handler = RotatingFileHandler(
        "logs/app.log", maxBytes=5 * 1024 * 1024, backupCount=3  # 5MB
    )
    app_handler.setFormatter(formatter)

    # Handler untuk rag.log - khusus proses RAG
    rag_handler = RotatingFileHandler(
        "logs/rag.log", maxBytes=5 * 1024 * 1024, backupCount=3
    )
    rag_handler.setFormatter(formatter)

    # Setup root logger
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(app_handler)
    root.addHandler(logging.StreamHandler())  # console juga

    # Setup logger khusus RAG
    rag_logger = logging.getLogger("rag")
    rag_logger.addHandler(rag_handler)

    # Biar ga berisik dari library
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


def get_logger(name: str):
    return logging.getLogger(name)
