# RAG System API (Simplified)

Implementasi sederhana Retrieval-Augmented Generation (RAG) System menggunakan Python, FastAPI, dan Qdrant. Proyek ini dirancang untuk mensimulasikan hasil kerja 8-10 jam development, fokus pada fungsionalitas inti dan kemudahan pemahaman.

---

## 1. Arsitektur & Alur RAG

Sistem ini mengubah dokumen PDF menjadi knowledge base yang bisa ditanya-tanya (chat).

### Alur Data (Architecture Flow)
1.  **Ingestion (Upload)**:
    *   User upload PDF -> `pdf_utils.py` mengekstrak teks.
    *   Teks dipecah (chunking) agar muat di memori LLM.
    *   Teks diubah menjadi angka (vector embedding) via OpenAI.
    *   Vector disimpan di **Qdrant** (Vector Database).
2.  **Retrieval (Tanya Jawab)**:
    *   User bertanya -> Pertanyaan diubah jadi vector.
    *   Sistem mencari potongan teks paling mirip di Qdrant (`Cosine Similarity`).
    *   Potongan teks tersebut dijadikan "Konteks".
    *   Konteks + Pertanyaan dikirim ke GPT-4o-mini untuk dijawab.

### Tech Stack
*   **Core**: Python 3.12, FastAPI
*   **Database**: Qdrant (Docker Image)
*   **AI/ML**: OpenAI (Embedding & Chat Completion)
*   **Tools**: UV (Package Manager), Docker

---

## 2. Cara Menjalankan Aplikasi

Pastikan sudah install **Docker** dan **Python 3.12**.

### A. Menggunakan Docker (Recommended)
Cara termudah, tidak perlu install python libs manual.

1.  **Setup Environment**
    ```bash
    cp .env.example .env
    # Buka .env dan isi OPENAI_API_KEY Anda
    ```

2.  **Jalankan Services**
    ```bash
    docker compose up --build -d
    ```
    *API akan berjalan di `http://localhost:8000` dan Qdrant di `http://localhost:6333`.*

3.  **Testing**
    Gunakan script test otomatis untuk memverifikasi sistem:
    ```bash
    # Install dependencies test (jika belum ada)
    pip install requests

    # Jalankan
    python test_rag.py
    ```

### B. Menjalankan Lokal (Development)
Gunakan opsi ini jika ingin edit kode tanpa rebuild docker terus-menerus.

1.  **Nyalakan Database Saja**
    ```bash
    docker compose up qdrant -d
    ```

2.  **Install & Jalan API**
    ```bash
    uv sync
    uv run uvicorn app.main:app --reload
    ```

---

## 3. Trade-off & Asumsi Desain

Karena keterbatasan waktu development (simulasi 8-10 jam), diambil beberapa keputusan teknis:

*   **Structure Flat**: Kode disatukan dalam folder `app/` tanpa lapisan abstraksi berlebihan (seperti Clean Architecture) agar mudah dibaca dan di-debug oleh pemula.
*   **Naive RAG**: Menggunakan strategi RAG dasar (Chunking -> Embedding -> Search). Belum menerapkan teknik advance seperti *Re-ranking* atau *Hybrid Search* demi kesederhanaan.
*   **Hardcoded Prompts**: Prompt sistem disimpan langsung di kode, bukan di database atau config external.

---

## 4. Roadmap Menuju Production (Future Improvements)

Sistem ini adalah MVP (*Minimum Viable Product*). Untuk deployment ke production skala besar, berikut adalah area yang WAJIB dikembangkan:

1.  **Struktur Kode Lebih Modular**:
    *   Saat ini kode cukup flat. Perlu dipisah menggunakan *Clean Architecture* (Service, Repository, UseCase Layer) agar lebih testable dan maintainable.
2.  **Logging & Monitoring**:
    *   Log saat ini hanya ke file lokal. Perlu integrasi ke sistem monitoring terpusat (seperti ELK Stack atau Loki) dan *Tracing* (OpenTelemetry) untuk melacak performa tiap request.
3.  **API Versioning & Standard**:
    *   Endpoint perlu dirapikan dengan versioning jelas (misal `/api/v1/...`) dan standarisasi error response (RFC 7807) agar mudah dikonsumsi frontend/mobile apps.
4.  **Decoupling Model & Database**:
    *   Logic Qdrant dan OpenAI perlu dipisah menggunakan *Dependency Injection*. Ini memungkinkan kita mengganti Vector DB (misal ke Pinecone) atau LLM (ke Claude/Llama) tanpa membongkar logic utama.
5.  **Prompt Management**:
    *   Prompt sebaiknya tidak di-hardcode. Gunakan *Prompt Registry* atau simpan di file konfigurasi (YAML/Database) agar Tim Product/Bisnis bisa tuning prompt tanpa deploy kode ulang.
6.  **Advanced RAG Techniques**:
    *   Untuk akurasi lebih tinggi, implementasikan:
        *   **Hybrid Search**: Kombinasi keyword search + vector search.
        *   **Re-ranking**: Mengurutkan ulang hasil pencarian vector agar yang paling relevan ada di atas.
        *   **Query Expansion**: Memperkaya pertanyaan user agar lebih matching dengan dokumen.
