# Minimal RAG FastAPI

This repository provides a clean, minimal FastAPI backend for a simple RAG (Retrieval-Augmented Generation) pipeline.

Features:
- Upload PDF documents
- Extract and chunk text (PyMuPDF)
- Generate embeddings (OpenAI or Ollama)
- Store vectors in Qdrant
- Ask questions over uploaded documents with grounded answers + citations

Quick start

1. Copy `.env.example` to `.env` and configure keys. Optionally set `OPENROUTER_API_KEY` and `OPENROUTER_URL` to use OpenRouter (OpenAI-compatible) instead of direct OpenAI.
2. Start Qdrant locally (see Qdrant docs).
3. Install dependencies:

```bash
uv sync
```

4. Run the app:

```bash
uv run uvicorn app.main:app --reload
```

API endpoints
- `POST /api/documents/upload` — upload a PDF
- `POST /api/qa` — ask a question (JSON body: `{"query": "..."}`)

Notes
- This is intentionally minimal and synchronous-blocking client calls are run in threadpool executors when used inside async functions.
- No auth, DB, or background workers included — by design for simplicity.

Local embeddings
----------------
You can use local embeddings with `sentence-transformers` instead of the OpenAI API. The default model is `all-MiniLM-L6-v2` (384-dim). After switching to local embeddings, install with:

```bash
uv sync
# For CPU-only PyTorch on Windows you may need the PyTorch CPU wheel:
uv pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
```

Adjust `EMBEDDING_MODEL` and `EMBEDDING_DIM` in the `.env` or `app/core/config.py` if you change models.
