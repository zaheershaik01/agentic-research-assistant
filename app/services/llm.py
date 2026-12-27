import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from app import settings
from app.prompts.qa import ASSISTANT_IDENTITY, DEFAULT_SYSTEM_PROMPT

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

logger = logging.getLogger(__name__)

KNOWN_PROVIDERS = {
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    "gemini": (
        "GEMINI_API_KEY",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-flash-lite-latest",
    ),
}
DEFAULT_ORDER = "groq,gemini"


class LLMConfigurationError(Exception):
    pass


class LLMError(Exception):
    pass


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key: str
    model: str


def _providers() -> list[Provider]:
    providers: list[Provider] = []
    for name in os.getenv("LLM_PROVIDERS", DEFAULT_ORDER).split(","):
        name = name.strip().lower()
        if name not in KNOWN_PROVIDERS:
            continue
        key_var, default_url, default_model = KNOWN_PROVIDERS[name]
        api_key = os.getenv(key_var, "").strip()
        base_url = os.getenv(f"{name.upper()}_BASE_URL", default_url).strip().rstrip("/")
        if api_key and base_url:
            model = os.getenv(f"{name.upper()}_MODEL", default_model).strip()
            providers.append(Provider(name, base_url, api_key, model))
    if not providers:
        logger.error("No language model is configured. Set GROQ_API_KEY and/or GEMINI_API_KEY.")
        raise LLMConfigurationError("The assistant isn't available right now. Please try again later.")
    return providers


def _model_label(model: str) -> str:
    return "research-assistant" if settings.PUBLIC_DEMO else model


def _timeout(timeout_seconds: float | None) -> float:
    return timeout_seconds or float(os.getenv("LLM_TIMEOUT_SECONDS", "90"))


def _with_identity(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if messages and messages[0].get("role") == "system":
        first = messages[0]
        return [{**first, "content": f"{ASSISTANT_IDENTITY}\n\n{first.get('content') or ''}"}, *messages[1:]]
    return [{"role": "system", "content": ASSISTANT_IDENTITY}, *messages]


GEMINI_PLACEHOLDER_SIGNATURE = {"google": {"thought_signature": "skip_thought_signature_validator"}}


def _for_provider(provider: Provider, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if provider.name != "gemini":
        return messages
    prepared = []
    for message in messages:
        tool_calls = message.get("tool_calls")
        if message.get("role") == "assistant" and tool_calls:
            message = {
                **message,
                "tool_calls": [
                    call if call.get("extra_content") else {**call, "extra_content": GEMINI_PLACEHOLDER_SIGNATURE}
                    for call in tool_calls
                ],
            }
        prepared.append(message)
    return prepared


async def _with_fallback(payload: dict[str, Any], timeout_seconds: float | None, tool_mode: bool = False):
    messages = _with_identity(payload["messages"])
    errors: list[str] = []
    for provider in _providers():
        try:
            data = await _request_chat_completion(
                provider=provider,
                payload={**payload, "messages": _for_provider(provider, messages), "model": provider.model},
                timeout_seconds=_timeout(timeout_seconds),
                tool_mode=tool_mode,
            )
            return data, provider
        except LLMError as exc:
            logger.warning("Model provider %s failed: %s", provider.name, exc)
            errors.append(f"{provider.name}: {exc}")
    logger.error("All model providers failed: %s", " | ".join(errors))
    raise LLMError("The assistant is busy right now. Please try again in a moment.")


async def complete_chat(
    messages: list[dict[str, Any]],
    timeout_seconds: float | None = None,
) -> tuple[str, str]:
    data, provider = await _with_fallback({"messages": messages}, timeout_seconds)
    try:
        answer = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("The model returned an unexpected response.") from exc
    if not isinstance(answer, str) or not answer.strip():
        raise LLMError("The model returned an empty answer.")
    return answer.strip(), _model_label(provider.model)


async def complete_chat_with_tools(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    timeout_seconds: float | None = None,
) -> tuple[dict[str, Any], str]:
    data, provider = await _with_fallback(
        {"messages": messages, "tools": tools, "tool_choice": "auto"},
        timeout_seconds,
        tool_mode=True,
    )

    try:
        provider_message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("The model returned an unexpected tool-calling response.") from exc

    assistant_message = {
        "role": "assistant",
        "content": provider_message.get("content"),
    }
    tool_calls = provider_message.get("tool_calls") or []
    if not isinstance(tool_calls, list):
        raise LLMError("The model returned malformed tool calls.")
    if tool_calls:
        assistant_message["tool_calls"] = tool_calls
        for call in tool_calls:
            if not isinstance(call, dict) or not call.get("id") or not isinstance(call.get("function"), dict):
                raise LLMError("The model returned a malformed function call.")
    elif not isinstance(assistant_message["content"], str) or not assistant_message["content"].strip():
        raise LLMError("The model returned neither an answer nor a tool call.")

    return assistant_message, _model_label(str(data.get("model") or provider.model))


async def _request_chat_completion(
    *,
    provider: Provider,
    payload: dict[str, Any],
    timeout_seconds: float,
    tool_mode: bool = False,
) -> dict[str, Any]:
    name = provider.name
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds, connect=10.0)) as client:
            response = await client.post(
                f"{provider.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {provider.api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
    except httpx.TimeoutException as exc:
        raise LLMError(f"{name} timed out after {timeout_seconds:g} seconds.") from exc
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status == 429:
            message = f"{name} rate-limited the request (HTTP 429)."
        elif status in (401, 403):
            message = f"{name} rejected the credentials (HTTP {status})."
        elif status >= 500:
            message = f"{name} returned a server error (HTTP {status})."
        elif tool_mode and status in (400, 404, 422):
            message = f"{name} rejected the tool-calling request (HTTP {status})."
        else:
            message = f"{name} rejected the request (HTTP {status})."
        raise LLMError(message) from exc
    except (httpx.RequestError, ValueError) as exc:
        raise LLMError(f"Could not reach {name} or parse its response.") from exc

    if not isinstance(data, dict):
        raise LLMError(f"{name} returned an unexpected response.")
    return data


async def answer_question(
    question: str,
    system_prompt: str | None = None,
    history: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    return await complete_chat(
        [
            {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
            *(history or []),
            {"role": "user", "content": question},
        ]
    )
