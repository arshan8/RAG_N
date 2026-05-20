# Minimal RAG FastAPI

A clean, production-grade, and fully **SOLID-compliant** FastAPI backend implementing a local Retrieval-Augmented Generation (RAG) pipeline.

---

## 🛠️ System Architecture

This codebase is structured around **Clean Architecture** and **Dependency Inversion Principles (DIP)**. High-level orchestrators depend strictly on abstract interfaces rather than concrete libraries, allowing seamless swapping of implementations (e.g., swapping a chunker or embedding model).

```mermaid
graph TD
    subgraph API Endpoints (Controllers)
        api_docs["POST /api/documents/upload"]
        api_qa["POST /api/qa"]
    end

    subgraph Central Dependency Container
        get_doc_proc["get_document_processor()"]
        get_qa_service["get_qa_service()"]
    end

    subgraph Domain Services (Orchestrators)
        DocProc["DocumentProcessor"]
        QAService["QAService"]
    end

    subgraph Abstract Interfaces & Implementations
        ITextExtractor["ITextExtractor"] --> PyMuPDFExtractor["PyMuPDFExtractor"]
        ITextChunker["ITextChunker"] --> LangchainSemanticChunker["LangchainSemanticChunker"]
        IEmbeddingService["IEmbeddingService"] --> EmbeddingService["EmbeddingService"]
        ILLMService["ILLMService"] --> OpenRouterLLMService["OpenRouterLLMService"]
        IVectorDatabaseManager["IVectorDatabaseManager"] --> QdrantManager["QdrantManager"]
    end

    api_docs -->|Depends| get_doc_proc
    api_qa -->|Depends| get_qa_service

    get_doc_proc --> DocProc
    get_qa_service --> QAService

    DocProc -->|Injects| ITextExtractor
    DocProc -->|Injects| ITextChunker
    DocProc -->|Injects| IEmbeddingService
    DocProc -->|Injects| IVectorDatabaseManager

    QAService -->|Injects| IEmbeddingService
    QAService -->|Injects| ILLMService
    QAService -->|Injects| IVectorDatabaseManager
```

---

## 📂 Project Blueprint

```text
rag/
├── app/                  # Main application source code
│   ├── api/              # Controllers (HTTP requests & response routing)
│   ├── core/             # Configuration & Dependency Injection Container
│   ├── rag/              # Infrastructure (Vector DB, LLMs, Embedding engines)
│   ├── schemas/          # Data Transfer Objects (Pydantic schemas)
│   ├── services/         # Domain business logic (RAG pipeline orchestrators)
│   ├── utils/            # Specialized Utility libraries (Text extraction & chunkers)
│   └── main.py           # Application bootloader
├── pyproject.toml        # Declarative dependencies & environment configuration
└── uv.lock               # Deterministic dependency lock file
```

---

## ✨ Features

- **Semantic Chunking:** Leverages a local huggingface model provider adapted to LangChain's experimental `SemanticChunker` via the **Adapter Pattern** (avoids duplicate PyTorch model loads and high memory usage).
- **CPU Inference Offloading:** Heavy local embedding generation runs on a dedicated `ThreadPoolExecutor` worker pool to keep the `asyncio` event loop fully responsive.
- **FastAPI Dependency Injection:** Lifetime management of services (like singleton database clients and model loaders) handled by the core container.
- **Overwrites Protection:** Deterministic vector UUID generation avoids duplicates when re-uploading identical PDF files.

---

## 🚀 Quick Start

### 1. Configure Environment
Copy `.env.example` to `.env` and set your API keys:
```bash
cp .env.example .env
```

### 2. Install Dependencies
This project uses `uv` for fast dependency management:
```bash
uv sync
```

*Note: For Windows CPU-only environments, install the optimized PyTorch CPU wheel:*
```bash
uv pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
```

### 3. Run FastAPI Server
Start your local server on port `8000`:
```bash
uv run uvicorn app.main:app --reload
```

---

## 📡 API Endpoints

* **`POST /api/documents/upload`**
  - Expects a `multipart/form-data` file containing a PDF.
  - Extracts, semantically splits, embeds, and uploads segments to Qdrant.
* **`POST /api/qa`**
  - Expects JSON: `{"query": "string", "collection": "string", "top_k": 5}`.
  - Generates prompt context, queries Qdrant, and retrieves LLM-grounded answers with full citations.
