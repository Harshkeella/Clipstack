"""
LLM provider abstraction.

One function — `complete()` — plus a JSON variant. Business logic never sees a
provider SDK, so switching providers is an .env edit.

Groq, OpenAI and Ollama are all OpenAI-wire-compatible, so they share a single
client and differ only by base_url and key. Anthropic gets its own branch
because its API shape genuinely differs. That is the whole abstraction: no
registry, no plugin loader, no base class with one implementation.
"""

from __future__ import annotations

import json
import logging
import re
import time
from functools import lru_cache
from typing import Any, Iterator

from ..config.settings import get_settings, tuned

log = logging.getLogger("siglum.llm")

BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": None,                       # SDK default
    "ollama": "{ollama_url}/v1",
}


class LLMError(RuntimeError):
    """Provider call failed. Callers decide whether that is fatal."""


def _resolve() -> tuple[str, str, str | None]:
    """(provider, api_key, base_url) from settings."""
    s = get_settings()
    provider = s.llm_provider.lower().strip()

    if provider == "groq":
        return provider, s.groq_api_key, BASE_URLS["groq"]
    if provider == "openai":
        return provider, s.openai_api_key, None
    if provider == "anthropic":
        return provider, s.anthropic_api_key, None
    if provider == "ollama":
        # Ollama ignores the key but the OpenAI SDK insists on a non-empty one.
        return provider, "ollama", BASE_URLS["ollama"].format(ollama_url=s.ollama_url)
    raise LLMError(f"unknown SIG_LLM_PROVIDER {provider!r}")


@lru_cache(maxsize=1)
def _client() -> tuple[str, Any]:
    provider, key, base_url = _resolve()

    if provider == "anthropic":
        from anthropic import Anthropic
        if not key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        return provider, Anthropic(api_key=key)

    from openai import OpenAI
    if not key:
        raise LLMError(f"{provider.upper()}_API_KEY is not set in .env")
    return provider, OpenAI(api_key=key, base_url=base_url, timeout=120.0, max_retries=3)


def available() -> bool:
    """Whether a call would even be attempted. Used by /api/health."""
    try:
        _resolve()
        provider, key, _ = _resolve()
        return bool(key)
    except LLMError:
        return False


# Reasoning models bill their thinking against max_tokens before emitting a
# single content token, so a budget sized for the answer alone comes back
# empty. These get a floor and, where the provider supports it, a low
# reasoning effort — structured extraction does not need deliberation.
REASONING_MODELS = ("gpt-oss", "o1", "o3", "qwen3", "deepseek-r1")
REASONING_HEADROOM = 2048


def _is_reasoning(model: str) -> bool:
    lowered = model.lower()
    return any(marker in lowered for marker in REASONING_MODELS)


# Free tiers meter tokens per minute, and a rejected call is a whole section of
# an article never read. The provider says how long to wait; honour it rather
# than dropping the window. Bounded, because a daily cap reports itself the
# same way and no amount of waiting clears that within a run.
RATE_LIMIT_ATTEMPTS = 3
MAX_BACKOFF_SECONDS = 75.0

_RETRY_AFTER = re.compile(r"try again in ([\d.]+)(?:m([\d.]+))?s", re.I)


def _rate_limited(message: str) -> bool:
    lowered = message.lower()
    return "rate_limit" in lowered or "429" in lowered or "rate limit" in lowered


def _retry_after(message: str) -> float | None:
    """Seconds the provider asked us to wait, if it named a figure.

    Groq writes both `13m27.4s` and plain `4.6s`; the first group is minutes
    only when a second group follows it.
    """
    match = _RETRY_AFTER.search(message)
    if not match:
        return None
    first, second = match.group(1), match.group(2)
    return float(first) * 60 + float(second) if second else float(first)


def complete(
    prompt: str,
    system: str = "",
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int = 4096,
    reasoning_floor: int = 4096,
    json_mode: bool = False,
    reasoning_effort: str | None = None,
) -> str:
    """One completion, returned as text."""
    provider, client = _client()
    model = model or get_settings().answer_model
    temperature = tuned("generation.temperature", 0.1) if temperature is None else temperature

    try:
        if provider == "anthropic":
            response = client.messages.create(
                model=model, max_tokens=max_tokens, temperature=temperature,
                system=system or "You are a precise research assistant.",
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in response.content if b.type == "text")

        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        # Providers bill the whole budget against the rate limit, not just the
        # tokens actually emitted, so an over-generous floor is what pushes a
        # small extraction call over a free tier's per-minute ceiling. Callers
        # that know their output is short pass a lower floor.
        budget = max(max_tokens + REASONING_HEADROOM, reasoning_floor) if _is_reasoning(model) else max_tokens

        kwargs: dict[str, Any] = {
            "model": model, "messages": messages,
            "temperature": temperature, "max_tokens": budget,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if reasoning_effort and _is_reasoning(model):
            kwargs["reasoning_effort"] = reasoning_effort

        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        text = choice.message.content or ""

        if not text and choice.finish_reason == "length":
            raise LLMError(
                f"{model} spent its entire {budget}-token budget on reasoning and "
                "returned no content; raise max_tokens or lower reasoning_effort"
            )
        return text

    except LLMError:
        raise
    except Exception as exc:
        raise LLMError(f"{provider}: {type(exc).__name__}: {exc}") from exc


def stream(prompt: str, system: str = "", model: str | None = None,
           max_tokens: int = 4096) -> Iterator[str]:
    """Token stream. Powers the streaming chat endpoint."""
    provider, client = _client()
    model = model or get_settings().answer_model
    temperature = tuned("generation.temperature", 0.1)

    try:
        if provider == "anthropic":
            with client.messages.stream(
                model=model, max_tokens=max_tokens, temperature=temperature,
                system=system or "You are a precise research assistant.",
                messages=[{"role": "user", "content": prompt}],
            ) as s:
                yield from s.text_stream
            return

        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        # Same reasoning-budget rule as `complete`: without the headroom a
        # reasoning model streams nothing but thinking and closes empty.
        budget = max(max_tokens + REASONING_HEADROOM, 4096) if _is_reasoning(model) else max_tokens

        for event in client.chat.completions.create(
            model=model, messages=messages, temperature=temperature,
            max_tokens=budget, stream=True,
        ):
            if not event.choices:
                continue
            piece = event.choices[0].delta.content
            if piece:
                yield piece

    except Exception as exc:
        raise LLMError(f"{provider}: {type(exc).__name__}: {exc}") from exc


FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def complete_json(prompt: str, system: str = "", model: str | None = None,
                  max_tokens: int = 4096, reasoning_floor: int = 4096) -> dict[str, Any]:
    """A completion parsed as a JSON object.

    Even in JSON mode models wrap output in prose or a fence often enough that
    salvaging is worth ten lines. A hard failure here is a caller's problem —
    the extractor drops the chunk rather than guessing.
    """
    raw = complete(prompt, system=system, model=model, max_tokens=max_tokens,
                   reasoning_floor=reasoning_floor,
                   temperature=0.0, json_mode=True, reasoning_effort="low")

    for candidate in _json_candidates(raw):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    raise LLMError(f"no JSON object in response: {raw[:300]!r}")


def _json_candidates(raw: str) -> Iterator[str]:
    text = raw.strip()
    yield text

    fenced = FENCE.search(text)
    if fenced:
        yield fenced.group(1).strip()

    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        yield text[start:end + 1]
