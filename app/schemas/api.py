from pydantic import BaseModel
from typing import List, Optional


class DocumentUploadResponse(BaseModel):
    collection: str
    num_chunks: int


class QARequest(BaseModel):
    query: str
    collection: Optional[str] = None
    top_k: int = 5


class Citation(BaseModel):
    text: str
    source: str
    score: float


class QAResponse(BaseModel):
    answer: str
    citations: List[Citation]
