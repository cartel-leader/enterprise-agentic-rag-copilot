from functools import cache
from threading import Lock

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from app.core.config import Settings, get_settings
from app.rag.embeddings import load_embeddings
from app.rag.pinecone_store import open_pinecone
from app.rag.qdrant_store import QdrantStore

_init_lock = Lock()


def open_store(settings: Settings, *, create=False):
    embeddings = load_embeddings(settings)
    if settings.vector_backend == "pinecone":
        return open_pinecone(settings, embeddings, create=create)
    return QdrantStore(settings, embeddings, create=create)


@cache
def _store():
    return open_store(get_settings())


def get_vectorstore():
    # Two simultaneous first requests must not open the same embedded database twice.
    with _init_lock:
        return _store()


def get_retriever():
    store = get_vectorstore()
    k = get_settings().top_k
    return RunnableLambda(lambda query: store.similarity_search(query, k=k))


def add_documents(chunks: list[Document]) -> list[str]:
    return get_vectorstore().add_documents(chunks)
