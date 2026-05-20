import asyncio
from typing import Dict
from app.utils.pdf import ITextExtractor
from app.utils.chunker import ITextChunker
from app.rag.embeddings import IEmbeddingService
from app.rag.qdrant_client import IVectorDatabaseManager


class DocumentProcessor:
    """Processes uploaded documents through an injection-based SOLID pipeline."""

    def __init__(
        self,
        extractor: ITextExtractor,
        chunker: ITextChunker,
        embedding_service: IEmbeddingService,
        vector_db: IVectorDatabaseManager
    ) -> None:
        self.extractor = extractor
        self.chunker = chunker
        self.embedding_service = embedding_service
        self.vector_db = vector_db

    async def process_pdf(self, pdf_bytes: bytes, filename: str) -> Dict:
        """Full processing pipeline: extract -> chunk -> embed -> store."""
        text = self.extractor.extract_text_from_bytes(pdf_bytes)
        chunks = self.chunker.chunk_text(text)
        if not chunks:
            return {"collection": self.vector_db.collection, "num_chunks": 0}

        vectors = await self.embedding_service.get_embeddings(chunks)

        # Vector DB manager is blocking; run in thread pool
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            lambda: self.vector_db.upsert(chunks, vectors, filename)
        )

        return {"collection": self.vector_db.collection, "num_chunks": len(chunks)}
