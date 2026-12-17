"""One retry budget per graph node, independent of retrieval rewrites."""

from dataclasses import dataclass
from functools import cached_property
from json import dumps
from time import perf_counter, sleep
from typing import Protocol

import groq
import httpx
from langchain_groq import ChatGroq
from pydantic import BaseModel, SecretStr, ValidationError

from app.core.config import Settings
from app.core.exceptions import InvalidModelOutput, ProviderError, ProviderTimeout
from app.core.observability import observation, record_generation
from app.rag.state import ModelCall


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class Provider(Protocol):
    def complete(self, prompt: str, schema: type[BaseModel] | None) -> Reply: ...


class Ollama:
    def __init__(self, settings: Settings):
        self.settings = settings

    def complete(self, prompt: str, schema: type[BaseModel] | None) -> Reply:
        body = {
            "model": self.settings.ollama_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0, "num_predict": 512},
        }
        if schema:
            body["format"] = schema.model_json_schema()
        response = httpx.post(
            f"{self.settings.ollama_base_url}/api/chat",
            json=body,
            timeout=self.settings.llm_timeout_seconds,
            trust_env=False,
        )
        response.raise_for_status()
        try:
            data = response.json()
            if data.get("done_reason") == "length":
                raise InvalidModelOutput("Ollama response exceeded the generation limit")
            return Reply(
                data["message"]["content"], data.get("prompt_eval_count"), data.get("eval_count")
            )
        except (ValueError, KeyError, AttributeError, TypeError) as exc:
            raise InvalidModelOutput("Malformed Ollama response") from exc


class Groq:
    def __init__(self, settings: Settings):
        self.settings = settings

    @cached_property
    def client(self):
        return ChatGroq(
            model=self.settings.groq_model,
            temperature=0,
            api_key=SecretStr(self.settings.groq_api_key),
            timeout=self.settings.llm_timeout_seconds,
            max_retries=0,
        )

    def complete(self, prompt: str, schema: type[BaseModel] | None) -> Reply:
        client = self.client
        if schema:
            client = client.bind(response_format={"type": "json_object"})
        message = client.invoke(prompt)
        usage = message.usage_metadata or {}
        return Reply(message.content, usage.get("input_tokens"), usage.get("output_tokens"))


class Inference:
    def __init__(self, settings: Settings, provider: Provider | None = None):
        self.name = settings.llm_provider
        self.model = settings.ollama_model if self.name == "ollama" else settings.groq_model
        self.provider = provider or (Ollama(settings) if self.name == "ollama" else Groq(settings))
        self.retries = settings.llm_retries

    def invoke(self, node: str, prompt: str, schema: type[BaseModel] | None = None):
        calls: list[ModelCall] = []
        if schema:
            prompt += f"\nReturn only valid JSON matching this schema: {dumps(schema.model_json_schema())}"
        for attempt in range(self.retries + 1):
            with observation(node, "generation") as fields:
                started = perf_counter()
                reply = None
                outcome = "ok"
                retryable = True
                try:
                    reply = self.provider.complete(prompt, schema)
                    if not isinstance(reply.text, str) or not reply.text.strip():
                        raise InvalidModelOutput("Expected a nonempty model response")
                    value = schema.model_validate_json(reply.text) if schema else reply.text.strip()
                except (InvalidModelOutput, ValidationError):
                    outcome = "invalid_output"
                    error = InvalidModelOutput(f"{node}: invalid model output")
                    prompt += (
                        "\nThe previous response was invalid. Follow the requested format exactly."
                    )
                except (httpx.TimeoutException, groq.APITimeoutError):
                    outcome = "timeout"
                    error = ProviderTimeout(f"{node}: model request timed out")
                except (httpx.HTTPStatusError, groq.APIStatusError) as exc:
                    status = exc.response.status_code
                    outcome = f"http_{status}"
                    error = ProviderError(f"{node}: provider returned HTTP {status}")
                    retryable = status in (408, 429) or status >= 500
                except (httpx.RequestError, groq.APIConnectionError):
                    outcome = "unavailable"
                    error = ProviderError(f"{node}: model service unavailable")
                finally:
                    calls.append(
                        ModelCall(
                            node=node,
                            provider=self.name,
                            model=self.model,
                            input_tokens=reply.input_tokens if reply else None,
                            output_tokens=reply.output_tokens if reply else None,
                            latency_ms=round((perf_counter() - started) * 1000, 2),
                            outcome=outcome,
                        )
                    )
                    record_generation(fields, calls[-1], attempt + 1)
            if outcome == "ok":
                return value, calls
            if not retryable or attempt == self.retries:
                error.calls = calls
                raise error
            if outcome != "invalid_output":
                sleep(0.25 * 2**attempt)
