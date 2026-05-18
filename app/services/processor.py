import asyncio
from typing import Dict
from app.utils.pdf import extract_text_from_bytes
from app.utils.chunker import chunk_text
from app.rag.embeddings import get_embeddings
from app.rag.qdrant_client import QdrantManager
from app.core.config import settings


class DocumentProcessor:
    def __init__(self) -> None:
        self.qdrant = QdrantManager()

    async def process_pdf(self, pdf_bytes: bytes, filename: str) -> Dict:
        """Full processing pipeline: extract -> chunk -> embed -> store"""
        text = extract_text_from_bytes(pdf_bytes)
        chunks = chunk_text(text, chunk_size=settings.CHUNK_SIZE, overlap=settings.CHUNK_OVERLAP)
        if not chunks:
            return {"collection": self.qdrant.collection, "num_chunks": 0}

        vectors = await get_embeddings(chunks)

        # qdrant client is blocking; run in thread
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, lambda: self.qdrant.upsert(chunks, vectors, filename))

        return {"collection": self.qdrant.collection, "num_chunks": len(chunks)}
