import time

from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from pinecone.control.request_factory import PineconeDBControlRequestFactory
from pinecone.exceptions import NotFoundException
from urllib3.exceptions import TimeoutError as TransportTimeout

from app.core.config import Settings
from app.core.exceptions import CollectionNotFoundError, VectorStoreTimeoutError
from app.rag.embeddings import DIMENSION, METRIC, identity, validate_collection


def open_pinecone(settings: Settings, embeddings: Embeddings, *, create=False):
    pc = Pinecone(api_key=settings.pinecone_api_key)
    name = settings.pinecone_index_name
    deadline = time.monotonic() + settings.index_timeout_seconds
    requested = False
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            # The SDK's high-level describe_index does not forward a request timeout.
            info = pc.index_api.describe_index(name, _request_timeout=remaining).to_dict()
        except NotFoundException as exc:
            if not create:
                raise CollectionNotFoundError(name) from exc
            if not requested:
                request = PineconeDBControlRequestFactory.create_index_request(
                    name=name,
                    dimension=DIMENSION,
                    metric=METRIC,
                    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
                    tags=identity(settings),
                )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    pc.index_api.create_index(
                        create_index_request=request, _request_timeout=remaining
                    )
                except (TimeoutError, TransportTimeout) as error:
                    raise VectorStoreTimeoutError(f"Timed out provisioning {name}") from error
                requested = True
        except (TimeoutError, TransportTimeout) as exc:
            raise VectorStoreTimeoutError(f"Timed out describing {name}") from exc
        else:
            validate_collection(settings, info["dimension"], info["metric"], info.get("tags"))
            if info["status"]["ready"]:
                return PineconeVectorStore(
                    index=pc.Index(host=info["host"]),
                    embedding=embeddings,
                    namespace=settings.pinecone_namespace,
                )
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    raise VectorStoreTimeoutError(f"{name} was not ready within {settings.index_timeout_seconds}s")
