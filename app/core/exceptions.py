class ConfigurationError(ValueError):
    """An enabled service is missing required settings."""


class VectorStoreError(RuntimeError):
    """The configured vector store cannot serve this operation."""


class CollectionNotFoundError(VectorStoreError):
    def __init__(self, name: str):
        super().__init__(f"{name} is missing. Run python -m scripts.provision_index first.")


class EmbeddingCompatibilityError(VectorStoreError):
    """Stored vectors cannot be safely compared with the configured embeddings."""


class VectorStoreTimeoutError(VectorStoreError):
    """The index did not become ready in time."""


class IngestionError(ValueError):
    """The document could not be parsed or traced back to its source."""


class ProviderError(RuntimeError):
    """Safe to report without including the provider body or prompt."""

    def __init__(self, message: str):
        super().__init__(message)
        self.calls = []


class ProviderTimeout(ProviderError):
    """The model did not respond before the request timeout."""


class InvalidModelOutput(ProviderError):
    """The model exhausted its response validation attempts."""
