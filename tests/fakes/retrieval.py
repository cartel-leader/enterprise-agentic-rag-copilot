from unittest.mock import Mock

from langchain_core.embeddings import Embeddings

from app.rag.embeddings import DIMENSION
from app.rag.retrieval import Evidence


class TopicEmbeddings(Embeddings):
    """Two orthogonal vectors make the expected search order unambiguous."""

    def embed_query(self, text):
        topic = [1.0, 0.0] if "vpn" in text.lower() else [0.0, 1.0]
        return topic + [0.0] * (DIMENSION - 2)

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def fake_retriever(searches):
    return Mock(side_effect=searches)


def hit(topic="vpn", rank=1, score=0.6):
    return Evidence(f"{topic}-{rank}", topic, f"Use {topic.upper()}", f"{topic}.md", rank, score)
