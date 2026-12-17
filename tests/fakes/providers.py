"""Script model and search responses without mocking provider SDK internals."""

from unittest.mock import Mock

from app.rag.providers import Reply


class ScriptedModel:
    def __init__(self, replies):
        self.complete = Mock(side_effect=[Reply(x) if isinstance(x, str) else x for x in replies])


def fake_web(response=None):
    if isinstance(response, Exception):
        return Mock(side_effect=response)
    return Mock(return_value=response)
