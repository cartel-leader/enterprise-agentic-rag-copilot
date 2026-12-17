from unittest.mock import Mock

import groq
import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import InvalidModelOutput, ProviderError, ProviderTimeout
from app.rag import providers
from app.rag.providers import Inference, Reply
from app.rag.state import RouteDecision

pytestmark = pytest.mark.usefixtures("offline_settings", "block_network")


@pytest.fixture(autouse=True)
def no_delay(monkeypatch):
    monkeypatch.setattr(providers, "sleep", Mock())


def test_ollama_defaults(offline_settings, monkeypatch):
    response = Mock()
    response.json.return_value = {
        "message": {"content": '{"route":"kb"}'},
        "prompt_eval_count": 30,
        "eval_count": 8,
    }
    post = Mock(return_value=response)
    monkeypatch.setattr(httpx, "post", post)
    result, calls = Inference(offline_settings).invoke("route", "VPN?", RouteDecision)
    assert result.route == "kb"
    assert post.call_args.args[0] == "http://127.0.0.1:11434/api/chat"
    options = post.call_args.kwargs
    assert options["trust_env"] is False
    assert options["timeout"] == 60
    assert options["json"]["format"] == RouteDecision.model_json_schema()
    assert calls[0]["input_tokens"] == 30 and calls[0]["output_tokens"] == 8
    assert calls[0]["model"] == "llama3.2:3b"


@pytest.mark.parametrize("bad", ["", "not json", '{"route":"other"}'])
def test_structured_recovery(offline_settings, bad):
    fake = Mock()
    fake.complete.side_effect = [Reply(bad, 10, 3), Reply('{"route":"kb"}', 14, 9)]
    result, calls = Inference(offline_settings, fake).invoke("route", "vpn", RouteDecision)
    assert result.route == "kb"
    assert [c["outcome"] for c in calls] == ["invalid_output", "ok"]
    assert sum(c["output_tokens"] for c in calls) == 12


@pytest.mark.parametrize(
    "data", [{}, {"message": {}}, {"message": {"content": "cut"}, "done_reason": "length"}]
)
def test_malformed_ollama_responses(offline_settings, monkeypatch, data):
    response = Mock()
    response.json.return_value = data
    post = Mock(return_value=response)
    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(InvalidModelOutput):
        Inference(offline_settings).invoke("answer", "VPN?")
    assert post.call_count == 2


@pytest.mark.parametrize(
    "exception,expected",
    [
        (httpx.ReadTimeout("sensitive"), ProviderTimeout),
        (httpx.ConnectError("sensitive"), ProviderError),
        (
            groq.APITimeoutError(request=httpx.Request("POST", "https://example.invalid")),
            ProviderTimeout,
        ),
    ],
)
def test_bounded_retries(offline_settings, exception, expected):
    fake = Mock()
    fake.complete.side_effect = exception
    with pytest.raises(expected) as error:
        Inference(offline_settings, fake).invoke("answer", "private question")
    assert fake.complete.call_count == 2
    assert len(error.value.calls) == 2
    assert "private" not in str(error.value.calls)
    assert "sensitive" not in str(error.value) and "private" not in str(error.value)


@pytest.mark.parametrize("status,attempts", [(400, 1), (401, 1), (404, 1), (429, 2), (503, 2)])
def test_http_failures(offline_settings, status, attempts):
    fake = Mock()
    response = httpx.Response(status, request=httpx.Request("POST", "http://localhost"))
    fake.complete.side_effect = httpx.HTTPStatusError(
        "secret", request=response.request, response=response
    )
    with pytest.raises(ProviderError, match=str(status)):
        Inference(offline_settings, fake).invoke("answer", "test")
    assert fake.complete.call_count == attempts


@pytest.mark.parametrize(
    "values",
    [
        dict(llm_provider="groq"),
        dict(llm_provider="unknown"),
        dict(llm_retries=3),
        dict(llm_timeout_seconds=0),
        dict(ollama_model="model:cloud"),
    ],
)
def test_config_rejects_invalid_provider_settings(values):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


def test_groq_json_and_text(monkeypatch):
    settings = Settings(
        _env_file=None, llm_provider="groq", groq_api_key="dummy", llm_timeout_seconds=17
    )
    constructor = Mock()
    monkeypatch.setattr(providers, "ChatGroq", constructor)
    client = constructor.return_value
    client.bind.return_value.invoke.return_value = Mock(
        content='{"route":"direct"}', usage_metadata={"input_tokens": 7, "output_tokens": 3}
    )
    client.invoke.return_value = Mock(content="Hello", usage_metadata=None)
    llm = Inference(settings)
    route, calls = llm.invoke("route", "Hi", RouteDecision)
    assert route.route == "direct" and calls[0]["input_tokens"] == 7
    client.bind.assert_called_once_with(response_format={"type": "json_object"})
    assert constructor.call_args.kwargs["max_retries"] == 0
    assert constructor.call_args.kwargs["timeout"] == 17
    text, calls = llm.invoke("direct", "Hi")
    assert text == "Hello" and calls[0]["output_tokens"] is None


def test_graph_injects_provider_and_keeps_per_request_usage(offline_settings):
    from app.rag.workflow import build_graph

    fake = Mock()
    fake.complete.side_effect = [Reply('{"route":"direct"}'), Reply("Hi!")] * 2
    graph = build_graph(Inference(offline_settings, fake))
    for _ in range(2):
        result = graph.invoke({"question": "hello"})
        assert result["answer"] == "Hi!"
        assert [c["node"] for c in result["model_calls"]] == ["route_question", "direct_answer"]
