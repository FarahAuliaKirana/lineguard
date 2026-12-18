"""Provider-agnostic chat client for the OpenAI-compatible `/chat/completions` API.

Ollama (local), Groq, Gemini, DeepSeek and OpenRouter all expose this API with
tool calling, so one small client covers them; switching provider is a matter of
environment variables. Only the standard library is used.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

# provider -> (base URL, default model, env var holding the API key or None)
# Default model names change often; override them with LINEGUARD_LLM_MODEL.
PROVIDERS: dict[str, tuple[str, str, str | None]] = {
    "ollama": ("http://localhost:11434/v1", "qwen2.5:7b-instruct", None),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash", "GEMINI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat", "DEEPSEEK_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "qwen/qwen-2.5-72b-instruct", "OPENROUTER_API_KEY"),
}


class LLMConfigError(RuntimeError):
    """The LLM provider is not configured (unknown provider, missing API key)."""


class LLMError(RuntimeError):
    """The provider returned an error or an unusable response."""


class LLMGenerationError(LLMError):
    """The model produced output the provider could not parse (e.g. a malformed tool call); retrying may help."""


@dataclass
class Completion:
    message: dict  # OpenAI-style assistant message: content and/or tool_calls
    usage: dict = field(default_factory=dict)  # prompt_tokens, completion_tokens


class ChatModel(Protocol):
    name: str

    def complete(self, messages: list[dict], tools: list[dict], tool_choice: str = "auto") -> Completion: ...


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader (KEY=value lines); never overrides variables already set."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class OpenAICompatible:
    """Chat completions with tool calling over plain HTTPS, with retry on rate limits."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        provider: str = "custom",
        temperature: float = 0.0,
        timeout_s: float = 180.0,
        max_retries: int = 5,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.name = f"{provider}/{model}"
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def complete(self, messages: list[dict], tools: list[dict], tool_choice: str = "auto") -> Completion:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice
        headers = {"Content-Type": "application/json", "User-Agent": "lineguard/0.1"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body).encode("utf-8")
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                if exc.code in (429, 500, 502, 503) and attempt < self.max_retries:
                    retry_after = exc.headers.get("Retry-After")
                    time.sleep(
                        min(60.0, float(retry_after) if retry_after and retry_after.isdigit() else 2.0 * 2**attempt)
                    )
                    continue
                if exc.code == 400 and ("output_parse_failed" in detail or "tool_use_failed" in detail):
                    try:
                        reason = json.loads(detail)["error"]["message"]
                    except (ValueError, KeyError, TypeError):
                        reason = "the tool call could not be parsed"
                    raise LLMGenerationError(reason) from exc
                raise LLMError(f"{self.name}: HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
                if attempt < self.max_retries:  # flaky network: connection reset, timeout
                    time.sleep(2.0 * 2**attempt)
                    continue
                reason = getattr(exc, "reason", exc)
                raise LLMError(f"{self.name}: cannot reach {self.url}: {reason}") from exc
        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{self.name}: unexpected response {str(payload)[:300]}") from exc
        return Completion(message=message, usage=payload.get("usage") or {})


def model_from_env(provider: str | None = None, model: str | None = None) -> OpenAICompatible:
    """Build the client from LINEGUARD_LLM_PROVIDER / LINEGUARD_LLM_MODEL / LINEGUARD_LLM_BASE_URL and a key."""
    load_dotenv()
    provider = provider or os.environ.get("LINEGUARD_LLM_PROVIDER", "ollama")
    base_url = os.environ.get("LINEGUARD_LLM_BASE_URL")
    if provider not in PROVIDERS and not base_url:
        raise LLMConfigError(
            f"unknown provider {provider!r}; use one of {sorted(PROVIDERS)} or set LINEGUARD_LLM_BASE_URL"
        )
    default_url, default_model, key_var = PROVIDERS.get(provider, (base_url, None, None))
    model = model or os.environ.get("LINEGUARD_LLM_MODEL") or default_model
    if not model:
        raise LLMConfigError("set LINEGUARD_LLM_MODEL")
    api_key = os.environ.get("LINEGUARD_LLM_API_KEY") or (os.environ.get(key_var) if key_var else None)
    if key_var and not api_key:
        raise LLMConfigError(f"provider {provider!r} needs an API key in {key_var} (or LINEGUARD_LLM_API_KEY)")
    return OpenAICompatible(base_url or default_url, model, api_key, provider)
