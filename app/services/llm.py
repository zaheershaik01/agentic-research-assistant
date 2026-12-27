"""Model adapter: provider configuration, automatic fallback, and response parsing.

Every provider speaks the OpenAI-compatible chat-completions API. Requests go to the
first configured provider in ``LLM_PROVIDERS`` order; if it times out, is rate-limited,
or fails, the same request is retried on the next one so a free-tier outage does not
take the app down.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from app.prompts.qa import DEFAULT_SYSTEM_PROMPT

# Load the project-root `.env` even when Uvicorn is started from another folder.
# Existing process environment variables keep precedence over values in the file.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

logger = logging.getLogger(__name__)

# name -> (API key variable, default base URL, default model). Base URL and model can be
# overridden with <NAME>_BASE_URL and <NAME>_MODEL.
KNOWN_PROVIDERS = {
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    "gemini": (
        "GEMINI_API_KEY",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-flash-lite-latest",
    ),
    "nauip": ("NAUIP_API_KEY", "", "ollama-glm-4.7-flash"),
}
DEFAULT_ORDER = "groq,gemini,nauip"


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
    """Return configured providers in priority order; providers without a key are skipped."""
    # Secrets are read only by the backend; they are never sent to the browser UI.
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
        raise LLMConfigurationError(
            "No language model is configured. Set GROQ_API_KEY and/or GEMINI_API_KEY in the environment."
        )
    return providers


def _timeout(timeout_seconds: float | None) -> float:
    return timeout_seconds or float(os.getenv("LLM_TIMEOUT_SECONDS", "90"))


async def _with_fallback(payload: dict[str, Any], timeout_seconds: float | None, tool_mode: bool = False):
    """Send one request down the provider chain and return (response JSON, provider)."""
    errors: list[str] = []
    for provider in _providers():
        try:
            data = await _request_chat_completion(
                provider=provider,
                payload={**payload, "model": provider.model},
                timeout_seconds=_timeout(timeout_seconds),
                tool_mode=tool_mode,
            )
            return data, provider
        except LLMError as exc:
            # Log the reason server-side and try the next provider.
            logger.warning("Model provider %s failed: %s", provider.name, exc)
            errors.append(f"{provider.name}: {exc}")
    raise LLMError("All configured model providers failed. " + " | ".join(errors))


async def complete_chat(
    messages: list[dict[str, Any]],
    timeout_seconds: float | None = None,
) -> tuple[str, str]:
    """Send role/content messages to the model and return its text and model name."""
    data, provider = await _with_fallback({"messages": messages}, timeout_seconds)
    try:
        # Normalize the provider response to the app's small response contract.
        answer = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("The model returned an unexpected response.") from exc
    if not isinstance(answer, str) or not answer.strip():
        raise LLMError("The model returned an empty answer.")
    return answer.strip(), provider.model


async def complete_chat_with_tools(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    timeout_seconds: float | None = None,
) -> tuple[dict[str, Any], str]:
    """Call the OpenAI-compatible tool-calling API and return the assistant message."""
    data, provider = await _with_fallback(
        {"messages": messages, "tools": tools, "tool_choice": "auto"},
        timeout_seconds,
        tool_mode=True,
    )

    try:
        provider_message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("The model returned an unexpected tool-calling response.") from exc

    # Keep only the standard fields needed to continue the chat-completions tool loop.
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

    return assistant_message, str(data.get("model") or provider.model)


async def _request_chat_completion(
    *,
    provider: Provider,
    payload: dict[str, Any],
    timeout_seconds: float,
    tool_mode: bool = False,
) -> dict[str, Any]:
    """Make one HTTP request and translate provider/network errors safely."""
    name = provider.name
    try:
        # Async HTTP keeps the API worker free while the model is generating.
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


async def answer_question(question: str, system_prompt: str | None = None) -> tuple[str, str]:
    # Q&A and summarization share one provider adapter and credential setup.
    return await complete_chat(
        [
            {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
    )
