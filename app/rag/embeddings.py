from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import Settings
from app.core.exceptions import EmbeddingCompatibilityError

DIMENSION = 384
METRIC = "cosine"


def load_embeddings(settings: Settings) -> Embeddings:
    model = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"revision": settings.embedding_revision, "device": "cpu"},
    )
    if len(model.embed_query("dimension check")) != DIMENSION:
        raise EmbeddingCompatibilityError("Expected 384 dimensions from MiniLM.")
    return model


def identity(settings: Settings) -> dict[str, str]:
    # Pinecone tags have stricter character limits than model repository names.
    return {
        "model": settings.embedding_model.split("/")[-1],
        "revision": settings.embedding_revision,
    }


def validate_collection(settings: Settings, dimension: int, metric: str, metadata: dict | None):
    if dimension != DIMENSION or metric != METRIC:
        raise EmbeddingCompatibilityError(
            f"Expected {DIMENSION} dimensions and {METRIC}, found {dimension} and {metric}. "
            "Provision a new collection and re-embed the documents."
        )
    if not metadata or not identity(settings).items() <= metadata.items():
        raise EmbeddingCompatibilityError(
            "Unverified or different embedding model/revision. Provision a new collection "
            "and re-embed the documents."
        )
