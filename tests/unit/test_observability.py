from unittest.mock import Mock

import pytest
from fakes.observability import Recorder

from app.core import observability as obs
from app.core.config import Settings
from app.core.exceptions import ProviderTimeout
from app.rag.retrieval import web_evidence


def test_configuration_is_opt_in_and_fails_closed(monkeypatch, caplog):
    constructor = Mock(side_effect=RuntimeError("hidden"))
    monkeypatch.setattr("langfuse.Langfuse", constructor)
    config = Settings(langfuse_public_key="pk-test", langfuse_secret_key="hidden")
    assert "hidden" not in repr(config)
    assert obs.create_client(config) is None
    assert obs.create_client(Settings(langfuse_enabled=True)) is None
    config.langfuse_enabled = True
    assert (
        obs.create_client(
            config.model_copy(update={"langfuse_base_url": "https://unknown.invalid"})
        )
        is None
    )
    constructor.assert_not_called()
    assert obs.create_client(config) is None
    constructor.assert_called_once()
    assert "hidden" not in caplog.text


@pytest.mark.parametrize("method", ["start_observation", "update", "end", "flush"])
def test_telemetry_failures_do_not_mask_application_errors(method, monkeypatch, caplog):
    client = Mock()
    client.start_observation.return_value = client
    getattr(client, method).side_effect = RuntimeError("hidden")
    monkeypatch.setattr(obs, "get_client", lambda: client)
    with pytest.raises(ProviderTimeout):
        with obs.observation("query", client=client, trace_id="a" * 32):
            raise ProviderTimeout("hidden")
    obs.flush()
    assert "hidden" not in caplog.text
    if method != "start_observation":
        client.end.assert_called_once()
        assert client.update.call_args.kwargs["metadata"]["outcome"] == "timeout"


def test_web_urls_are_not_exported():
    hits = web_evidence(
        {
            "results": [
                {"url": "https://example.org/private", "title": "private", "content": "private"}
            ]
        }
    )
    data = obs.node_metadata("search_web", {"evidence": hits})
    assert "private" not in str(data)
    assert data["hits"][0]["score"] is None


def test_observations_reset_and_keep_zero_usage():
    client = Recorder()
    with obs.observation("query", client=client, trace_id="f" * 32):
        with obs.observation("attempt", "generation") as fields:
            obs.record_generation(
                fields,
                dict(
                    input_tokens=0,
                    output_tokens=None,
                    model="test",
                    provider="ollama",
                    outcome="timeout",
                ),
                1,
            )
    with obs.observation("outside"):
        pass
    (root,) = client.children
    (child,) = root.children
    assert root.ended and child.ended
    assert child.fields["usage_details"] == {"input": 0}
    assert child.fields["level"] == "ERROR"
