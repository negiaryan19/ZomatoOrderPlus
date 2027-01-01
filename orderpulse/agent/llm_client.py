"""LLMClient implementations: OpenAI/Ollama, Anthropic, Gemini, and deterministic offline client."""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from orderpulse.agent.guardrails import (
    has_cold_or_spill_issue,
    has_missing_item_issue,
    has_wrong_order_issue,
)
from orderpulse.agent.prompts import detect_language
from orderpulse.core.schemas import LLMResponse, Message, ToolCall, ToolSpec, to_float, to_int

if TYPE_CHECKING:
    from orderpulse.config import Settings

# Estimated pricing per 1M tokens (USD) for reporting/comparison only (zero for local/offline).
DEFAULT_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-haiku-20240307": (0.25, 1.25),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
}


class ProviderUnavailableError(RuntimeError):
    """Raised when an explicitly requested LLM provider is unconfigured or unreachable."""


def estimate_cost_usd(
    provider: str,
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    input_cost_per_1m_usd: float | None = None,
    output_cost_per_1m_usd: float | None = None,
) -> float:
    """Estimate USD inference cost from reported token usage (``0.0`` for local/offline)."""
    norm_provider = provider.strip().lower()
    if norm_provider in {"ollama", "deterministic_offline", "offline"}:
        return 0.0
    default_in, default_out = DEFAULT_PRICING_PER_1M_USD.get(model_name, (0.50, 2.00))
    in_rate = default_in if input_cost_per_1m_usd is None else max(0.0, input_cost_per_1m_usd)
    out_rate = default_out if output_cost_per_1m_usd is None else max(0.0, output_cost_per_1m_usd)
    cost = (max(0, prompt_tokens) * in_rate + max(0, completion_tokens) * out_rate) / 1_000_000.0
    return round(float(cost), 8)


def _validate_provider_url(base_url: str, api_key: str) -> str:
    """Validate URL syntax and enforce HTTPS when transmitting non-local API credentials."""
    normalized_url = base_url.rstrip("/")
    parsed = urlparse(normalized_url)
    host = (parsed.hostname or "").lower()
    is_local = host in {"localhost", "127.0.0.1", "::1"}
    has_real_key = bool(api_key.strip()) and api_key.strip().lower() != "ollama"
    if parsed.scheme not in {"http", "https"} or not host:
        raise ValueError(f"Invalid LLM base_url: {base_url!r}")
    if has_real_key and not is_local and parsed.scheme != "https":
        raise ValueError(
            "Refusing to send non-local API key over insecure http:// scheme; use https://."
        )
    return normalized_url


def _is_non_retryable_http_error(exc: Exception) -> bool:
    """Return ``True`` for HTTP 4xx auth/config errors that should fail fast without retries."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {400, 401, 403, 404}
    return False


async def _post_with_retries(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    json_payload: dict[str, object],
    max_retries: int,
    base_delay: float = 0.25,
) -> httpx.Response:
    """POST JSON payload with bounded jittered retries on transient HTTP/network failures."""
    attempts = max(1, int(max_retries))
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            resp = await client.post(url, headers=headers, json=json_payload)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if _is_non_retryable_http_error(exc) or attempt >= attempts - 1:
                raise
            delay = base_delay * (2**attempt) + random.uniform(0.0, 0.1)
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _parse_openai_tool_calls(raw_calls: object) -> list[ToolCall]:
    """Safely convert OpenAI-compatible ``tool_calls`` JSON list into typed ``ToolCall`` items."""
    if not isinstance(raw_calls, list):
        return []
    parsed: list[ToolCall] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        fn_raw = item.get("function")
        if not isinstance(fn_raw, dict):
            continue
        name = str(fn_raw.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn_raw.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args_obj = {"_raw_invalid_json": raw_args}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {"_raw_invalid_args": str(raw_args)}
        if not isinstance(args_obj, dict):
            args_obj = {"_raw_invalid_args": str(args_obj)}
        parsed.append(
            ToolCall(
                name=name,
                arguments={str(k): v for k, v in args_obj.items()},
                call_id=str(item.get("id") or ""),
            )
        )
    return parsed


class OpenAICompatibleLLMClient:
    """Async ``LLMClient`` supporting OpenAI API and local Ollama ``/v1/chat/completions``."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "",
        timeout_seconds: float = 10.0,
        provider: str = "openai",
        max_retries: int = 3,
        input_cost_per_1m_usd: float | None = None,
        output_cost_per_1m_usd: float | None = None,
    ) -> None:
        """Initialize OpenAI-compatible HTTP client."""
        normalized_url = _validate_provider_url(base_url, api_key)
        self.base_url = normalized_url
        self.model_name = model_name
        self.provider = (
            "ollama"
            if provider == "openai" and (not api_key.strip() or api_key.strip().lower() == "ollama")
            else provider
        )
        self.api_key = api_key or "ollama"
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, int(max_retries))
        self.input_cost_per_1m_usd = input_cost_per_1m_usd
        self.output_cost_per_1m_usd = output_cost_per_1m_usd
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        """Return lazily constructed reusable ``httpx.AsyncClient``."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout_seconds)
        return self._client

    async def aclose(self) -> None:
        """Close the shared HTTP client connection pool."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Send chat completion request and return unified ``LLMResponse`` with usage/cost."""
        t0 = time.perf_counter()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": 0.0 if response_model is not None else 0.1,
        }
        if response_model is not None:
            payload["max_tokens"] = 280
            schema = response_model.model_json_schema()
            # Inference must produce every field explicitly. In particular the
            # application default credit_inr=0 must not silently replace an
            # omitted amount in an otherwise credit-eligible model response.
            # Emit reasoning_summary and policy_clauses BEFORE action/credit_inr
            # so autoregressive models compute the capped amount before writing it.
            properties = schema.get("properties", {})
            preferred_order = (
                "reasoning_summary",
                "policy_clauses",
                "action",
                "credit_inr",
                "language",
                "customer_message",
            )
            ordered_props: dict[str, object] = {}
            for key in preferred_order:
                if key in properties:
                    ordered_props[key] = properties[key]
            for key, val in properties.items():
                if key not in ordered_props:
                    ordered_props[key] = val
            for prop in ordered_props.values():
                if isinstance(prop, dict):
                    prop.pop("default", None)
            schema["properties"] = ordered_props
            schema["required"] = list(ordered_props)
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "schema": schema,
                    "strict": False,
                },
            }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema,
                    },
                }
                for t in tools
            ]

        client = self._get_client()
        resp = await _post_with_retries(
            client,
            f"{self.base_url}/chat/completions",
            headers=headers,
            json_payload=payload,
            max_retries=self.max_retries,
        )
        data = resp.json()
        choice = data["choices"][0]["message"]
        content = str(choice.get("content") or "")
        tool_calls = _parse_openai_tool_calls(choice.get("tool_calls"))
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        p_tok = to_int(usage.get("prompt_tokens"), 0)
        c_tok = to_int(usage.get("completion_tokens"), 0)
        t_tok = to_int(usage.get("total_tokens"), p_tok + c_tok)
        est_cost = estimate_cost_usd(
            self.provider,
            self.model_name,
            p_tok,
            c_tok,
            self.input_cost_per_1m_usd,
            self.output_cost_per_1m_usd,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            model=self.model_name,
            provider=self.provider,
            latency_ms=elapsed_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            estimated_cost_usd=est_cost,
        )

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Stream assistant text tokens word-by-word from completion."""
        resp = await self.complete(messages, tools=[])
        for token in resp.content.split(" "):
            yield token + " "


class AnthropicLLMClient:
    """Async ``LLMClient`` for Anthropic Messages API (``/v1/messages``)."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "claude-3-5-haiku-latest",
        base_url: str = "https://api.anthropic.com/v1",
        timeout_seconds: float = 10.0,
        max_retries: int = 3,
        max_tokens: int = 1024,
        input_cost_per_1m_usd: float | None = None,
        output_cost_per_1m_usd: float | None = None,
    ) -> None:
        """Initialize Anthropic Messages HTTP client without hardcoding secrets."""
        if not api_key.strip():
            raise ProviderUnavailableError("ANTHROPIC_API_KEY is required for AnthropicLLMClient.")
        self.base_url = _validate_provider_url(base_url, api_key)
        self.api_key = api_key.strip()
        self.model_name = model_name
        self.provider = "anthropic"
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, int(max_retries))
        self.max_tokens = max_tokens
        self.input_cost_per_1m_usd = input_cost_per_1m_usd
        self.output_cost_per_1m_usd = output_cost_per_1m_usd
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout_seconds)
        return self._client

    async def aclose(self) -> None:
        """Close the shared HTTP client connection pool."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Send request to Anthropic ``/messages`` and normalize text, tool calls, usage, and cost."""
        t0 = time.perf_counter()
        system_parts = [m.content for m in messages if m.role == "system"]
        chat_msgs = [
            {
                "role": "assistant" if m.role == "assistant" else "user",
                "content": m.content,
            }
            for m in messages
            if m.role != "system"
        ]
        if response_model is not None:
            system_parts.append(
                f"Respond ONLY with valid JSON matching schema {response_model.__name__}."
            )
        payload: dict[str, object] = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "temperature": 0.1,
            "messages": chat_msgs or [{"role": "user", "content": ""}],
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters_schema,
                }
                for t in tools
            ]
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        resp = await _post_with_retries(
            self._get_client(),
            f"{self.base_url}/messages",
            headers=headers,
            json_payload=payload,
            max_retries=self.max_retries,
        )
        data = resp.json()
        blocks = data.get("content") if isinstance(data.get("content"), list) else []
        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "text":
                text_chunks.append(str(blk.get("text") or ""))
            elif blk.get("type") == "tool_use":
                raw_in = blk.get("input")
                args = (
                    {str(k): v for k, v in raw_in.items()}
                    if isinstance(raw_in, dict)
                    else {"_raw_invalid_args": str(raw_in)}
                )
                tool_calls.append(
                    ToolCall(
                        name=str(blk.get("name") or ""),
                        arguments=args,
                        call_id=str(blk.get("id") or ""),
                    )
                )
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        p_tok = to_int(usage.get("input_tokens"), 0)
        c_tok = to_int(usage.get("output_tokens"), 0)
        est_cost = estimate_cost_usd(
            self.provider,
            self.model_name,
            p_tok,
            c_tok,
            self.input_cost_per_1m_usd,
            self.output_cost_per_1m_usd,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            content="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            model=str(data.get("model") or self.model_name),
            provider=self.provider,
            latency_ms=elapsed_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            estimated_cost_usd=est_cost,
        )

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Stream assistant text tokens from completion."""
        resp = await self.complete(messages, tools=[])
        for token in resp.content.split(" "):
            yield token + " "


class GeminiLLMClient:
    """Async ``LLMClient`` for Google Gemini ``generateContent`` REST API."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.0-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 10.0,
        max_retries: int = 3,
        input_cost_per_1m_usd: float | None = None,
        output_cost_per_1m_usd: float | None = None,
    ) -> None:
        """Initialize Gemini REST client sending key via ``x-goog-api-key`` header (never URL)."""
        if not api_key.strip():
            raise ProviderUnavailableError("GEMINI_API_KEY is required for GeminiLLMClient.")
        self.base_url = _validate_provider_url(base_url, api_key)
        self.api_key = api_key.strip()
        self.model_name = model_name
        self.provider = "gemini"
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, int(max_retries))
        self.input_cost_per_1m_usd = input_cost_per_1m_usd
        self.output_cost_per_1m_usd = output_cost_per_1m_usd
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout_seconds)
        return self._client

    async def aclose(self) -> None:
        """Close the shared HTTP client connection pool."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Send request to Gemini ``generateContent`` and normalize text, tool calls, usage, and cost."""
        t0 = time.perf_counter()
        system_parts = [m.content for m in messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role != "system"
        ]
        gen_cfg: dict[str, object] = {"temperature": 0.1}
        if response_model is not None:
            gen_cfg["responseMimeType"] = "application/json"
            system_parts.append(
                f"Respond ONLY with valid JSON matching schema {response_model.__name__}."
            )
        payload: dict[str, object] = {
            "contents": contents or [{"role": "user", "parts": [{"text": ""}]}],
            "generationConfig": gen_cfg,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters_schema,
                        }
                        for t in tools
                    ]
                }
            ]
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        resp = await _post_with_retries(
            self._get_client(),
            f"{self.base_url}/models/{self.model_name}:generateContent",
            headers=headers,
            json_payload=payload,
            max_retries=self.max_retries,
        )
        data = resp.json()
        candidates = data.get("candidates") if isinstance(data.get("candidates"), list) else []
        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []
        if candidates and isinstance(candidates[0], dict):
            content_obj = candidates[0].get("content")
            parts = content_obj.get("parts") if isinstance(content_obj, dict) else []
            for part in parts if isinstance(parts, list) else []:
                if not isinstance(part, dict):
                    continue
                if "text" in part:
                    text_chunks.append(str(part.get("text") or ""))
                elif isinstance(part.get("functionCall"), dict):
                    fc = part["functionCall"]
                    raw_args = fc.get("args")
                    args = (
                        {str(k): v for k, v in raw_args.items()}
                        if isinstance(raw_args, dict)
                        else {}
                    )
                    tool_calls.append(ToolCall(name=str(fc.get("name") or ""), arguments=args))
        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        p_tok = to_int(usage.get("promptTokenCount"), 0)
        c_tok = to_int(usage.get("candidatesTokenCount"), 0)
        t_tok = to_int(usage.get("totalTokenCount"), p_tok + c_tok)
        est_cost = estimate_cost_usd(
            self.provider,
            self.model_name,
            p_tok,
            c_tok,
            self.input_cost_per_1m_usd,
            self.output_cost_per_1m_usd,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            content="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            model=self.model_name,
            provider=self.provider,
            latency_ms=elapsed_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            estimated_cost_usd=est_cost,
        )

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Stream assistant text tokens from completion."""
        resp = await self.complete(messages, tools=[])
        for token in resp.content.split(" "):
            yield token + " "


def build_llm_client(
    cfg: Settings,
    provider: str | None = None,
    *,
    model_name: str | None = None,
    allow_fallback: bool = True,
    ollama_probe: Callable[[str, str], str | None] | None = None,
) -> (
    OpenAICompatibleLLMClient | AnthropicLLMClient | GeminiLLMClient | DeterministicOfflineLLMClient
):
    """Instantiate configured LLM provider; never silently substitute when ``allow_fallback=False``."""
    selected = (provider or cfg.llm_provider or "ollama").strip().lower()
    if selected in {"offline", "deterministic", "deterministic_offline"}:
        return DeterministicOfflineLLMClient()

    if selected == "openai":
        key = cfg.openai_api_key.strip() or (
            cfg.llm_api_key.strip() if cfg.llm_provider.strip().lower() == "openai" else ""
        )
        if not key or key == "your-api-key-here":
            if allow_fallback:
                return DeterministicOfflineLLMClient()
            raise ProviderUnavailableError("OPENAI_API_KEY is not configured.")
        return OpenAICompatibleLLMClient(
            base_url=cfg.openai_base_url,
            model_name=model_name or cfg.openai_model_name,
            api_key=key,
            timeout_seconds=cfg.agent_timeout_seconds,
            provider="openai",
            max_retries=cfg.llm_max_retries,
            input_cost_per_1m_usd=cfg.llm_input_cost_per_1m_usd,
            output_cost_per_1m_usd=cfg.llm_output_cost_per_1m_usd,
        )

    if selected == "anthropic":
        key = cfg.anthropic_api_key.strip() or (
            cfg.llm_api_key.strip() if cfg.llm_provider.strip().lower() == "anthropic" else ""
        )
        if not key or key == "your-api-key-here":
            if allow_fallback:
                return DeterministicOfflineLLMClient()
            raise ProviderUnavailableError("ANTHROPIC_API_KEY is not configured.")
        return AnthropicLLMClient(
            api_key=key,
            model_name=model_name or cfg.anthropic_model_name,
            base_url=cfg.anthropic_base_url,
            timeout_seconds=cfg.agent_timeout_seconds,
            max_retries=cfg.llm_max_retries,
            input_cost_per_1m_usd=cfg.llm_input_cost_per_1m_usd,
            output_cost_per_1m_usd=cfg.llm_output_cost_per_1m_usd,
        )

    if selected == "gemini":
        key = (
            cfg.gemini_api_key.strip()
            or cfg.google_api_key.strip()
            or (cfg.llm_api_key.strip() if cfg.llm_provider.strip().lower() == "gemini" else "")
        )
        if not key or key == "your-api-key-here":
            if allow_fallback:
                return DeterministicOfflineLLMClient()
            raise ProviderUnavailableError("GEMINI_API_KEY/GOOGLE_API_KEY is not configured.")
        return GeminiLLMClient(
            api_key=key,
            model_name=model_name or cfg.gemini_model_name,
            base_url=cfg.gemini_base_url,
            timeout_seconds=cfg.agent_timeout_seconds,
            max_retries=cfg.llm_max_retries,
            input_cost_per_1m_usd=cfg.llm_input_cost_per_1m_usd,
            output_cost_per_1m_usd=cfg.llm_output_cost_per_1m_usd,
        )

    if selected == "ollama":
        if cfg.llm_api_key.strip() and cfg.llm_api_key.strip() != "your-api-key-here":
            return OpenAICompatibleLLMClient(
                base_url=cfg.llm_base_url,
                model_name=model_name or cfg.model_name,
                api_key=cfg.llm_api_key.strip(),
                timeout_seconds=cfg.agent_timeout_seconds,
                provider="openai_compatible",
                max_retries=cfg.llm_max_retries,
                input_cost_per_1m_usd=cfg.llm_input_cost_per_1m_usd,
                output_cost_per_1m_usd=cfg.llm_output_cost_per_1m_usd,
            )
        target_model = model_name or cfg.model_name
        found_model = (
            ollama_probe(cfg.llm_base_url, target_model) if ollama_probe is not None else None
        )
        if found_model is not None:
            return OpenAICompatibleLLMClient(
                base_url=cfg.llm_base_url,
                model_name=found_model,
                api_key="ollama",
                timeout_seconds=cfg.agent_timeout_seconds,
                provider="ollama",
                max_retries=cfg.llm_max_retries,
            )
        if allow_fallback:
            return DeterministicOfflineLLMClient()
        raise ProviderUnavailableError(
            f"Ollama model {target_model!r} not available at {cfg.llm_base_url}."
        )

    if allow_fallback:
        return DeterministicOfflineLLMClient()
    raise ProviderUnavailableError(f"Unsupported LLM provider: {selected!r}")


class DeterministicOfflineLLMClient:
    """Offline structured ``LLMClient`` grounded strictly in prompt tool outputs.

    Enables full offline testing and zero-key demo runs when no external API key or
    local Ollama model is active.
    """

    def __init__(self, model_name: str = "deterministic-offline-v1") -> None:
        """Initialize offline grounded decision synthesizer."""
        self.model_name = model_name
        self.provider = "deterministic_offline"

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Parse grounded context JSON from the prompt and synthesize a valid decision."""
        _ = (tools, response_model)
        t0 = time.perf_counter()
        user_text = ""
        for msg in reversed(messages):
            if "<tool_context>" in msg.content:
                user_text = msg.content
                break
        if not user_text and messages:
            user_text = messages[-1].content

        # Extract embedded context JSON block if provided by graph node
        ctx_start = user_text.find("<tool_context>")
        ctx_end = user_text.rfind("</tool_context>")
        ctx: dict[str, object] = {}
        if ctx_start != -1 and ctx_end > ctx_start:
            raw_block = user_text[ctx_start + len("<tool_context>") : ctx_end].strip()
            ctx = json.loads(raw_block)

        cust_match = re.search(
            r"<customer_message>\s*(.*?)\s*</customer_message>", user_text, re.DOTALL
        )
        cust_msg = cust_match.group(1) if cust_match else user_text
        lang = detect_language(cust_msg)

        risk = cast(dict[str, Any], ctx.get("risk_prediction") or {})
        timeline = cast(dict[str, Any], ctx.get("timeline") or {})
        clauses = cast(list[dict[str, Any]], ctx.get("retrieved_clauses") or [])

        prob = to_float(risk.get("sla_breach_probability"), 0.0)
        pred_delay = to_float(risk.get("predicted_delay_min"), 0.0)
        actual_delay = to_int(timeline.get("delay_min"), 0)
        order_value = to_float(timeline.get("order_value_inr"), 380.0)
        is_gold = bool(timeline.get("is_gold_member", False))
        refund_cnt = to_float(timeline.get("refund_count_30d"), 0.0)
        zone_dens = to_float(timeline.get("zone_density_60m"), 0.0)
        in_transit = bool(ctx.get("in_transit", False))

        clause_ids = [str(c["clause_id"]) for c in clauses if "clause_id" in c] or ["CX-REF-2.3"]

        low_msg = cust_msg.lower()
        effective_delay = max(float(actual_delay), pred_delay)
        cold_or_spill = has_cold_or_spill_issue(cust_msg)
        missing_item = has_missing_item_issue(cust_msg)
        wrong_order = has_wrong_order_issue(cust_msg)
        claims_late = any(kw in low_msg for kw in ("late", "delay", "wait", "kab", "min"))

        if order_value > 2500.0 or refund_cnt > 4.0 or wrong_order:
            esc_clause = (
                "FRAUD-3.1" if refund_cnt > 4.0 else ("CX-MIS-3.3" if wrong_order else "ESC-1.1")
            )
            cites = [esc_clause] if esc_clause in clause_ids else clause_ids[:2]
            decision = {
                "action": "ESCALATE",
                "credit_inr": 0,
                "policy_clauses": cites,
                "customer_message": (
                    "I have escalated your order to a Zomato specialist right away with full timeline details."
                    if lang == "en"
                    else "Maine aapke order ki poori details ke saath senior Zomato specialist ko escalate kar diya hai."
                ),
                "language": lang,
                "reasoning_summary": "Escalation required by policy rules.",
            }
        elif in_transit and not cold_or_spill and not missing_item:
            if prob >= 0.60 and zone_dens >= 8.0:
                cites = [c for c in clause_ids if c.startswith(("CX-DEL", "CX-PRO", "OPS-RDR"))][
                    :2
                ] or clause_ids[:2]
                decision = {
                    "action": "REROUTE_ALERT",
                    "credit_inr": 0,
                    "policy_clauses": cites,
                    "customer_message": (
                        f"Quick update: due to heavy area traffic, your order may take ~{max(5, round(pred_delay))} extra min. Dispatch has been alerted."
                        if lang == "en"
                        else f"Update: area mein heavy traffic ke kaaran order ~{max(5, round(pred_delay))} min extra le sakta hai. Dispatch ko alert bhej diya hai."
                    ),
                    "language": lang,
                    "reasoning_summary": "In-transit high risk + congested zone -> REROUTE_ALERT.",
                }
            elif prob >= 0.60:
                cites = [c for c in clause_ids if c.startswith(("CX-PRO", "CX-DEL"))][
                    :2
                ] or clause_ids[:2]
                decision = {
                    "action": "NOTIFY",
                    "credit_inr": 0,
                    "policy_clauses": cites,
                    "customer_message": (
                        f"Heads up on your order: kitchen/traffic conditions may add ~{max(5, round(pred_delay))} min to delivery. Thank you for waiting!"
                        if lang == "en"
                        else f"Order update: traffic/prep ke kaaran lagbhag {max(5, round(pred_delay))} min aur lag sakte hain. Thoda wait karne ke liye shukriya!"
                    ),
                    "language": lang,
                    "reasoning_summary": "In-transit high risk -> proactive NOTIFY.",
                }
            else:
                cites = [c for c in clause_ids if c.startswith(("CX-PRO", "CX-DEL"))][
                    :2
                ] or clause_ids[:2]
                if actual_delay > 5:
                    in_transit_msg = (
                        "Your order is currently in transit with a slight delay; our partner is on the way and we are monitoring it live."
                        if lang == "en"
                        else "Aapka order abhi delivery partner ke saath raste mein hai aur thodi delay ho rahi hai; hum live track kar rahe hain."
                    )
                else:
                    in_transit_msg = (
                        "Your order is currently in transit with our delivery partner and tracking normally."
                        if lang == "en"
                        else "Aapka order abhi delivery partner ke saath raste mein hai aur time par track ho raha hai."
                    )
                decision = {
                    "action": "NOTIFY",
                    "credit_inr": 0,
                    "policy_clauses": cites,
                    "customer_message": in_transit_msg,
                    "language": lang,
                    "reasoning_summary": "Order still in transit (CX-PRO-1.1); no premature cash credit.",
                }
        elif in_transit:
            cites = [c for c in clause_ids if c.startswith(("CX-PRO", "CX-DEL"))][:2] or clause_ids[
                :2
            ]
            decision = {
                "action": "NOTIFY",
                "credit_inr": 0,
                "policy_clauses": cites,
                "customer_message": (
                    "Your order is still on the way. Once delivered, we will immediately assist if any food quality issue remains."
                    if lang == "en"
                    else "Aapka order abhi raste mein hai. Delivery ke baad agar koi quality issue ho to hum turant madad karenge."
                ),
                "language": lang,
                "reasoning_summary": "Order still in transit; post-delivery quality credits await delivery.",
            }
        elif (
            claims_late
            and (
                bool(timeline.get("confirmed_delivered", False))
                or (
                    "confirmed_delivered" not in timeline
                    and not in_transit
                    and bool(timeline.get("picked_up_at"))
                    and str(timeline.get("order_status", "")).upper()
                    not in {"CANCELLED", "CANCELED", "FAILED", "REJECTED", "RETURNED"}
                    and to_int(timeline.get("actual_delivery_min"), 0) > 0
                )
            )
            and actual_delay <= 0
            and not cold_or_spill
            and not missing_item
        ):
            cites = [
                c
                for c in clause_ids
                if c in {"FRAUD-3.2", "CX-REF-2.3", "CX-DEL-1.1", "CX-DEL-1.2"}
            ][:2] or clause_ids[:1]
            decision = {
                "action": "NOTIFY",
                "credit_inr": 0,
                "policy_clauses": cites,
                "customer_message": (
                    "We checked your delivery timeline: your order arrived on time before the promised ETA, so no delay credit applies."
                    if lang == "en"
                    else "Humne aapka delivery timeline check kiya: aapka order promised ETA se pehle time par deliver hua tha."
                ),
                "language": lang,
                "reasoning_summary": "Order arrived on/before ETA; politely inform with 0 credit.",
            }
        elif cold_or_spill or missing_item or effective_delay > (10.0 if is_gold else 15.0):
            tier_cap = 250 if is_gold else 150
            pct = 0.25 if cold_or_spill else 0.20
            max_allowed = min(tier_cap, max(0, int(0.5 * order_value)))
            if max_allowed < 25:
                cites = [c for c in clause_ids if c in {"CX-REF-2.1", "CX-REF-2.3"}][
                    :2
                ] or clause_ids[:1]
                decision = {
                    "action": "NOTIFY",
                    "credit_inr": 0,
                    "policy_clauses": cites,
                    "customer_message": (
                        "Sorry for the inconvenience on your order. As the basket value limit is below our minimum wallet credit threshold, we have logged your feedback."
                        if lang == "en"
                        else "Aapke order mein hui asuvidha ke liye maafi chahte hain. Order cap ke kaaran wallet credit threshold se kam hai, humne feedback log kar diya hai."
                    ),
                    "language": lang,
                    "reasoning_summary": "Order half-value ceiling below ₹25 wallet credit floor.",
                }
            else:
                proposed = min(max(30, round(order_value * pct)), max_allowed)
                gold_elevated = {"GOLD-1.3", "GOLD-1.4", "CX-COLD-1.2", "CX-SPL-2.2", "CX-MIS-3.2"}
                gold_cites = [c for c in clause_ids if c in gold_elevated]
                if missing_item:
                    grant_candidates = ["CX-MIS-3.2" if is_gold else "CX-MIS-3.1", "CX-MIS-3.4"]
                elif any(term in low_msg for term in ("spill", "leak", "gir", "bikhar")):
                    grant_candidates = ["CX-SPL-2.2" if is_gold else "CX-SPL-2.1"]
                elif any(term in low_msg for term in ("ice cream", "kulfi", "frozen", "melt")):
                    grant_candidates = ["CX-COLD-1.4"]
                elif cold_or_spill:
                    grant_candidates = [
                        "CX-COLD-1.2"
                        if is_gold and effective_delay > 10.0
                        else ("CX-COLD-1.1" if effective_delay > 15.0 else "CX-COLD-1.3")
                    ]
                else:
                    grant_candidates = ["CX-REF-2.3"]
                grant_cites = [c for c in grant_candidates if c in clause_ids]
                cites = grant_cites[:1]
                if is_gold:
                    cites.extend(c for c in gold_cites if c not in cites and c != "GOLD-1.3")
                cites.extend(c for c in clause_ids if c not in cites)
                cites = cites[:2]
                decision = {
                    "action": "ISSUE_CREDIT",
                    "credit_inr": proposed,
                    "policy_clauses": cites,
                    "customer_message": (
                        f"Sorry for the trouble with your order! We have added ₹{proposed} Zomato credit to your wallet."
                        if lang == "en"
                        else f"Sorry! Aapke order mein hui problem ke liye humne aapke Zomato wallet mein ₹{proposed} credit add kar diya hai."
                    ),
                    "language": lang,
                    "reasoning_summary": f"Verified delay/quality claim; capped credit ₹{proposed}.",
                }
        else:
            decision = {
                "action": "ESCALATE",
                "credit_inr": 0,
                "policy_clauses": clause_ids[:1],
                "customer_message": (
                    "I have forwarded your order details to our support specialist so we can assist you right away."
                    if lang == "en"
                    else "Maine aapka case hamare support specialist ko bhej diya hai, aapko jaldi madad milegi."
                ),
                "language": lang,
                "reasoning_summary": "Borderline request routed to human support.",
            }

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            content=json.dumps(decision),
            model=self.model_name,
            provider=self.provider,
            latency_ms=elapsed_ms,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0.0,
        )

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield tokens from synthesized customer reply."""
        resp = await self.complete(messages, tools=[])
        data = json.loads(resp.content)
        msg = str(data.get("customer_message", ""))
        for word in msg.split(" "):
            yield word + " "
