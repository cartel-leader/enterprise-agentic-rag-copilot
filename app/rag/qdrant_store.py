from threading import RLock
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.core.exceptions import (
    CollectionNotFoundError,
    EmbeddingCompatibilityError,
    VectorStoreError,
)
from app.rag.embeddings import DIMENSION, identity, validate_collection


class QdrantStore:
    def __init__(self, settings: Settings, embeddings: Embeddings, *, create=False):
        self.name = settings.qdrant_collection
        self.embeddings = embeddings
        self.lock = RLock()
        if not create and not settings.qdrant_path.is_dir():
            raise CollectionNotFoundError(self.name)
        try:
            self.client = QdrantClient(path=str(settings.qdrant_path))
        except RuntimeError as exc:
            raise VectorStoreError(
                "Cannot open local Qdrant. Stop other processes using this directory."
            ) from exc
        try:
            if not self.client.collection_exists(self.name):
                if not create:
                    raise CollectionNotFoundError(self.name)
                self.client.create_collection(
                    self.name,
                    vectors_config=models.VectorParams(
                        size=DIMENSION, distance=models.Distance.COSINE
                    ),
                    metadata=identity(settings),
                )
            config = self.client.get_collection(self.name).config
            vectors = config.params.vectors
            if not isinstance(vectors, models.VectorParams):
                raise EmbeddingCompatibilityError("Expected a single unnamed dense vector.")
            validate_collection(
                settings, vectors.size, vectors.distance.value.lower(), config.metadata
            )
        except Exception:
            self.close()
            raise

    def add_documents(self, chunks: list[Document]) -> list[str]:
        if not chunks:
            return []
        vectors = self.embeddings.embed_documents([doc.page_content for doc in chunks])
        points = [
            models.PointStruct(
                id=doc.id or str(uuid4()),
                vector=vector,
                payload={"text": doc.page_content, "metadata": doc.metadata},
            )
            for doc, vector in zip(chunks, vectors, strict=True)
        ]
        with self.lock:
            self.client.upsert(self.name, points=points, wait=True)
        return [str(point.id) for point in points]

    def existing_ids(self, ids: list[str]) -> set[str]:
        with self.lock:
            return (
                {
                    str(point.id)
                    for point in self.client.retrieve(
                        self.name, ids=ids, with_payload=False, with_vectors=False
                    )
                }
                if ids
                else set()
            )

    def delete_ids(self, ids: list[str]):
        if ids:
            with self.lock:
                self.client.delete(
                    self.name, points_selector=models.PointIdsList(points=ids), wait=True
                )

    def similarity_search(self, query: str, k: int) -> list[Document]:
        return [doc for doc, _ in self.similarity_search_with_score(query, k)]

    def similarity_search_with_score(self, query: str, k: int) -> list[tuple[Document, float]]:
        vector = self.embeddings.embed_query(query)
        with self.lock:
            hits = self.client.query_points(
                self.name, query=vector, limit=k, with_payload=True
            ).points
        return [
            (
                Document(
                    id=str(hit.id),
                    page_content=hit.payload["text"],
                    metadata=hit.payload["metadata"],
                ),
                float(hit.score),
            )
            for hit in hits
        ]

    def documents(self):
        """Scan the small local KB without loading vectors."""
        offset = None
        with self.lock:
            while True:
                page, offset = self.client.scroll(
                    self.name, limit=128, offset=offset, with_payload=True, with_vectors=False
                )
                for point in page:
                    yield Document(
                        id=str(point.id),
                        page_content=point.payload["text"],
                        metadata=point.payload["metadata"],
                    )
                if offset is None:
                    break

    def close(self):
        with self.lock:
            self.client.close()
