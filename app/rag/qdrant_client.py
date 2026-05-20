from abc import ABC, abstractmethod
from typing import List, Any
import uuid
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, Distance


class IVectorDatabaseManager(ABC):
    """Abstract interface for managing vector database operations."""

    @property
    @abstractmethod
    def collection(self) -> str:
        """Get the active collection name."""
        pass

    @abstractmethod
    def upsert(self, texts: List[str], vectors: List[List[float]], filename: str) -> None:
        """Upsert embedded text chunks into the collection."""
        pass

    @abstractmethod
    def search(self, query_vector: List[float], top_k: int = 5) -> List[Any]:
        """Search the collection for similar documents given a query vector."""
        pass


class QdrantManager(IVectorDatabaseManager):
    """Qdrant implementation of IVectorDatabaseManager."""

    def __init__(self, host: str, port: int, collection: str, embedding_dim: int):
        self.client = QdrantClient(host=host, port=port, check_compatibility=False)
        self._collection = collection
        self.embedding_dim = embedding_dim
        self._ensure_collection()

    @property
    def collection(self) -> str:
        return self._collection

    def _ensure_collection(self) -> None:
        try:
            self.client.get_collection(self._collection)
        except Exception:
            self.client.recreate_collection(
                collection_name=self._collection,
                vectors_config={"size": self.embedding_dim, "distance": Distance.COSINE},
            )

    def upsert(self, texts: List[str], vectors: List[List[float]], filename: str) -> None:
        points = []
        for i, (t, v) in enumerate(zip(texts, vectors)):
            payload = {"text": t, "source": filename, "chunk_id": i}
            # Use deterministic UUID so re-uploading the same file overwrites instead of duplicating
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{self._collection}-{filename}-{i}"))
            points.append(PointStruct(id=point_id, vector=v, payload=payload))
        self.client.upsert(collection_name=self._collection, points=points)

    def search(self, query_vector: List[float], top_k: int = 5) -> List[Any]:
        return self.client.query_points(collection_name=self._collection, query=query_vector, limit=top_k).points
