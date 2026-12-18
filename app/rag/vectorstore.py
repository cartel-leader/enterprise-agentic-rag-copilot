import atexit
from functools import cache, cached_property
from threading import Lock, RLock

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from app.core.config import Settings, get_settings
from app.rag.embeddings import load_embeddings
from app.rag.pinecone_store import open_pinecone
from app.rag.qdrant_store import QdrantStore
from app.services.manifest import Manifest

_init_lock = Lock()


# Embedded Qdrant and the manifest share one process. Serialize read/write transitions.
index_lock = RLock()


class DeferredEmbeddings(Embeddings):
    """An unchanged import needs only vector IDs, even on a cold start."""

    def __init__(self, settings):
        self.settings = settings

    @cached_property
    def model(self):
        return load_embeddings(self.settings)

    def embed_documents(self, texts):
        return self.model.embed_documents(texts)

    def embed_query(self, text):
        return self.model.embed_query(text)


def open_store(settings: Settings, *, create=False):
    embeddings = load_embeddings(settings) if create else DeferredEmbeddings(settings)
    if settings.vector_backend == "pinecone":
        return open_pinecone(settings, embeddings, create=create)
    return QdrantStore(settings, embeddings, create=create)


@cache
def _store():
    return open_store(get_settings())


@atexit.register
def close_vectorstore():
    # Release the embedded file lock before Python tears down SQLite and portalocker.
    with _init_lock:
        if _store.cache_info().currsize:
            store = _store()
            if isinstance(store, QdrantStore):
                store.close()
            _store.cache_clear()


def get_vectorstore():
    # Two simultaneous first requests must not open the same embedded database twice.
    with _init_lock:
        return _store()


def scored_search(query: str):
    store = get_vectorstore()
    k = get_settings().top_k
    manifest = Manifest(get_settings())

    with index_lock:
        hidden = manifest.hidden_ids()
        if get_settings().extractive and isinstance(store, QdrantStore):
            from app.rag.hybrid import BM25, fuse

            limit = max(k, 10)
            dense = [
                d.id
                for d, _ in store.similarity_search_with_score(query, k=limit + len(hidden))
                if d.id not in hidden
            ][:limit]
            docs = {d.id: d for d in store.documents() if d.id not in hidden}
            lexical = BM25({i: d.page_content for i, d in docs.items()})
            ranks = fuse(dense, lexical.search(query, limit))[:k]
            return [(docs[i], None) for i in ranks]
        hits = store.similarity_search_with_score(query, k=k + len(hidden))
        return [
            (doc, score)
            for doc, score in hits
            if doc.metadata.get("chunk_id", doc.id) not in hidden
        ][:k]


def get_retriever():
    return RunnableLambda(lambda query: [doc for doc, _ in scored_search(query)])
