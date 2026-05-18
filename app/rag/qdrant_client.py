from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, Distance
from app.core.config import settings


class QdrantManager:
    def __init__(self):
        self.client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT, check_compatibility=False)
        self.collection = settings.QDRANT_COLLECTION
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        from app.core.config import settings

        try:
            self.client.get_collection(self.collection)
        except Exception:
            self.client.recreate_collection(
                collection_name=self.collection,
                vectors_config={"size": settings.EMBEDDING_DIM, "distance": Distance.COSINE},
            )

    def upsert(self, texts, vectors, filename: str) -> None:
        import uuid
        points = []
        for i, (t, v) in enumerate(zip(texts, vectors)):
            payload = {"text": t, "source": filename, "chunk_id": i}
            # Use deterministic UUID so re-uploading the same file overwrites instead of duplicating
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{self.collection}-{filename}-{i}"))
            points.append(PointStruct(id=point_id, vector=v, payload=payload))
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector, top_k: int = 5):
        return self.client.query_points(collection_name=self.collection, query=query_vector, limit=top_k).points
