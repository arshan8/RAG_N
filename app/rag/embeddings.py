from abc import ABC, abstractmethod
import asyncio
from typing import List
from concurrent.futures import ThreadPoolExecutor
from sentence_transformers import SentenceTransformer


class IEmbeddingService(ABC):
    """Abstract interface for generating vector embeddings."""

    @abstractmethod
    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of string texts."""
        pass


class EmbeddingModelProvider:
    """Manages lazy-loading and reuse of the embedding model instance."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model


class EmbeddingService(IEmbeddingService):
    """OOP implementation of IEmbeddingService offloading work to a ThreadPoolExecutor."""

    def __init__(
        self,
        provider: EmbeddingModelProvider,
        executor: ThreadPoolExecutor
    ):
        self.provider = provider
        self.executor = executor

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        model = self.provider.get_model()
        loop = asyncio.get_running_loop()

        def _call():
            arr = model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            return arr.tolist()

        return await loop.run_in_executor(
            self.executor,
            _call
        )