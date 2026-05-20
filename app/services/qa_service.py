from typing import List, Optional
import asyncio
from app.rag.qdrant_client import IVectorDatabaseManager
from app.rag.embeddings import IEmbeddingService
from app.rag.llm import ILLMService
from app.schemas.api import QAResponse, Citation


class QAService:
    """Answers user queries by performing vector retrieval and generating responses via LLM."""

    def __init__(
        self,
        vector_db: IVectorDatabaseManager,
        embedding_service: IEmbeddingService,
        llm_service: ILLMService
    ) -> None:
        self.vector_db = vector_db
        self.embedding_service = embedding_service
        self.llm_service = llm_service

    async def answer(self, query: str, collection: Optional[str] = None, top_k: int = 5) -> QAResponse:
        coll = collection or self.vector_db.collection

        # Embed the query
        vecs = await self.embedding_service.get_embeddings([query])
        qvec = vecs[0]

        loop = asyncio.get_running_loop()
        # Qdrant client query is blocking; run in thread pool
        results = await loop.run_in_executor(
            None,
            lambda: self.vector_db.search(qvec, top_k=top_k)
        )

        citations: List[Citation] = []
        context_parts: List[str] = []
        for r in results:
            payload = getattr(r, "payload", {})
            text = payload.get("text", "")
            source = payload.get("source", "")
            score = getattr(r, "score", 0.0)
            citations.append(Citation(text=text, source=source, score=score))
            context_parts.append(f"Source: {source}\n{text}\n---\n")

        prompt = (
            "Use the following document chunks to answer the question. If the answer is not contained, say you don't know."
            f"\n\nContext:\n{''.join(context_parts)}\nQuestion: {query}\nAnswer:"
        )

        answer = await self.llm_service.generate_answer(prompt)

        return QAResponse(answer=answer, citations=citations)
