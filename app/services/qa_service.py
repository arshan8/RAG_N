from typing import List
from app.rag.qdrant_client import QdrantManager
from app.rag.llm import generate_answer
from app.rag.embeddings import get_embeddings
from app.schemas.api import QAResponse, Citation
import asyncio


class QAService:
    def __init__(self) -> None:
        self.qdrant = QdrantManager()

    async def answer(self, query: str, collection: str = None, top_k: int = 5) -> QAResponse:
        collection = collection or self.qdrant.collection

        # Embed the query
        vecs = await get_embeddings([query])
        qvec = vecs[0]

        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(None, lambda: self.qdrant.search(qvec, top_k=top_k))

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
            "Use the following document chunks to answer the question. If the answer is not contained, say you don't know."\
            f"\n\nContext:\n{''.join(context_parts)}\nQuestion: {query}\nAnswer:"
        )

        answer = await generate_answer(prompt)

        return QAResponse(answer=answer, citations=citations)
