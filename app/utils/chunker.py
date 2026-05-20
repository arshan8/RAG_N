from abc import ABC, abstractmethod
from typing import List
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker as LTSemanticChunker
from app.rag.embeddings import EmbeddingModelProvider


class ITextChunker(ABC):
    """Abstract interface for splitting text into smaller chunks."""

    @abstractmethod
    def chunk_text(self, text: str) -> List[str]:
        """Split raw text into smaller parts."""
        pass


class SimpleOverlapChunker(ITextChunker):
    """Simple sliding window chunker with overlapping characters."""

    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> List[str]:
        """Split text using character indexing with a fixed overlap."""
        if not text:
            return []
        start = 0
        length = len(text)
        chunks: List[str] = []
        while start < length:
            end = min(start + self.chunk_size, length)
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - self.overlap
            if start < 0:
                start = 0
            if end == length:
                break
        return chunks


class LocalEmbeddingsWrapper(Embeddings):
    """LangChain Embeddings interface adapter for our local model provider."""

    def __init__(self, provider: EmbeddingModelProvider):
        self.provider = provider

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        model = self.provider.get_model()
        arr = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return arr.tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


class LangchainSemanticChunker(ITextChunker):
    """LangChain implementation of ITextChunker using semantic similarity."""

    def __init__(self, provider: EmbeddingModelProvider, breakpoint_threshold_type: str = "percentile"):
        # Wrap our model provider in the LangChain-compatible adapter
        embeddings_adapter = LocalEmbeddingsWrapper(provider)
        self.chunker = LTSemanticChunker(
            embeddings_adapter,
            breakpoint_threshold_type=breakpoint_threshold_type
        )

    def chunk_text(self, text: str) -> List[str]:
        """Split text semantically based on sentence similarity."""
        if not text:
            return []
        docs = self.chunker.create_documents([text])
        return [doc.page_content for doc in docs]
