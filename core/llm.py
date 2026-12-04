"""LLM Provider Adapter with database-driven fallback chain (Section 7.1 & 7.2)."""

import os
from dataclasses import dataclass
from typing import Callable, Optional

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from core.models import LLMConfig


class AllProvidersFailedError(RuntimeError):
    """Raised when every enabled LLM provider in llm_config fails."""


@dataclass
class LLMResponse:
    provider: str
    model_name: str
    text: str


ProviderCaller = Callable[[str, str, float], str]


def _call_gemini(prompt: str, model_name: str, timeout: float) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    resp = httpx.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def _call_openai_compatible(base_url: str, api_key: str, prompt: str, model_name: str, timeout: float) -> str:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    resp = httpx.post(f"{base_url}/chat/completions", json=payload, headers=headers, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _call_groq(prompt: str, model_name: str, timeout: float) -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    return _call_openai_compatible("https://api.groq.com/openai/v1", api_key, prompt, model_name, timeout)


def _call_openrouter(prompt: str, model_name: str, timeout: float) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")
    return _call_openai_compatible("https://openrouter.ai/api/v1", api_key, prompt, model_name, timeout)


def _call_ollama(prompt: str, model_name: str, timeout: float) -> str:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    payload = {"model": model_name, "prompt": prompt, "stream": False}
    resp = httpx.post(f"{base_url}/api/generate", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["response"]


DEFAULT_CALLERS: dict[str, ProviderCaller] = {
    "gemini": _call_gemini,
    "groq": _call_groq,
    "openrouter": _call_openrouter,
    "ollama": _call_ollama,
}


def generate_with_fallback(
    session: Session,
    prompt: str,
    *,
    timeout: float = 30.0,
    callers: Optional[dict[str, ProviderCaller]] = None,
) -> LLMResponse:
    """Try enabled providers from llm_config in priority order until one succeeds."""
    active_callers = callers or DEFAULT_CALLERS
    configs = session.scalars(
        select(LLMConfig).where(LLMConfig.enabled.is_(True)).order_by(LLMConfig.priority.asc())
    ).all()

    errors: list[str] = []
    for cfg in configs:
        caller = active_callers.get(cfg.provider)
        if caller is None:
            errors.append(f"{cfg.provider}: no adapter registered")
            continue
        try:
            text = caller(prompt, cfg.model_name, timeout)
            if text and text.strip():
                return LLMResponse(provider=cfg.provider, model_name=cfg.model_name, text=text.strip())
            errors.append(f"{cfg.provider}: empty response")
        except Exception as exc:  # noqa: BLE001 - fallback to next provider on any failure
            errors.append(f"{cfg.provider} ({cfg.model_name}): {exc}")

    raise AllProvidersFailedError("All LLM providers failed: " + "; ".join(errors))
