from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from app.core.config import settings
from app.rag.embeddings import EmbeddingModelProvider, EmbeddingService, IEmbeddingService
from app.rag.llm import OpenRouterLLMService, ILLMService
from app.rag.qdrant_client import QdrantManager, IVectorDatabaseManager
from app.utils.pdf import PyMuPDFExtractor, ITextExtractor
from app.utils.chunker import SimpleOverlapChunker, LangchainSemanticChunker, ITextChunker
from app.services.processor import DocumentProcessor
from app.services.qa_service import QAService


@lru_cache()
def get_thread_executor() -> ThreadPoolExecutor:
    """Provide a shared thread pool executor to handle CPU-bound inference tasks."""
    return ThreadPoolExecutor(max_workers=2)


@lru_cache()
def get_embedding_provider() -> EmbeddingModelProvider:
    """Provide the embedding model provider singleton (lazily loads SentenceTransformers)."""
    return EmbeddingModelProvider(settings.EMBEDDING_MODEL)


@lru_cache()
def get_embedding_service() -> IEmbeddingService:
    """Provide the embedding service singleton."""
    return EmbeddingService(
        provider=get_embedding_provider(),
        executor=get_thread_executor()
    )


@lru_cache()
def get_llm_service() -> ILLMService:
    """Provide the LLM service instance."""
    return OpenRouterLLMService(
        api_key=settings.OPENROUTER_API_KEY,
        base_url=settings.OPENROUTER_URL,
        model_name=settings.MODEL_CHAT
    )


@lru_cache()
def get_vector_db() -> IVectorDatabaseManager:
    """Provide the Qdrant vector database manager singleton."""
    return QdrantManager(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT,
        collection=settings.QDRANT_COLLECTION,
        embedding_dim=settings.EMBEDDING_DIM
    )


def get_text_extractor() -> ITextExtractor:
    """Provide the PyMuPDF text extractor instance."""
    return PyMuPDFExtractor()


def get_text_chunker() -> ITextChunker:
    """Provide the text chunker instance (switching seamlessly to semantic chunking)."""
    # Simply swap implementations! That's the SOLID Open-Closed Principle at work.
    return LangchainSemanticChunker(
        provider=get_embedding_provider()
    )


def get_document_processor() -> DocumentProcessor:
    """Provide a DocumentProcessor instance configured with its dependencies."""
    return DocumentProcessor(
        extractor=get_text_extractor(),
        chunker=get_text_chunker(),
        embedding_service=get_embedding_service(),
        vector_db=get_vector_db()
    )


def get_qa_service() -> QAService:
    """Provide a QAService instance configured with its dependencies."""
    return QAService(
        vector_db=get_vector_db(),
        embedding_service=get_embedding_service(),
        llm_service=get_llm_service()
    )
