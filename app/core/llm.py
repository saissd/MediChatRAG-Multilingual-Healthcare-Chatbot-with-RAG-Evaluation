"""LLM provider abstraction.

Three backends:
  - groq:   uses Groq Cloud's free tier (Llama 3.3 70B). Needs GROQ_API_KEY.
  - ollama: uses a local Ollama daemon. Fully offline / privacy-first.
  - echo:   no real LLM. Returns a deterministic stub built from the context.
            Useful for tests, CI, and demos without network access.

All backends present the same interface: `generate(system, user) -> str`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from app.core.config import settings


class LLMClient(ABC):
    @abstractmethod
    def generate(self, system: str, user: str) -> str:
        ...


class EchoClient(LLMClient):
    """Deterministic stub. Returns a templated answer constructed from the user prompt.

    We do this instead of returning the literal prompt so end-to-end pipeline
    code (grounding check, citation rendering) still works in test mode.
    """

    def generate(self, system: str, user: str) -> str:
        # Look for the CONTEXT block and lift the first 2 sentences from it
        # so grounding will pass and citations render.
        marker = "CONTEXT:"
        idx = user.find(marker)
        snippet = ""
        if idx != -1:
            tail = user[idx + len(marker):].strip()
            # take first ~280 chars as a fake summary
            snippet = tail[:280].replace("\n", " ")
        return (
            "Based on the retrieved sources, here is a summary [1]. "
            f"{snippet} [1]. "
            "This information is general and not a substitute for medical advice; "
            "consult a licensed clinician for personalized guidance."
        )


class GroqClient(LLMClient):
    def __init__(self) -> None:
        if not settings.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Either set it, or run with "
                "MEDGUIDE_LLM_PROVIDER=ollama or MEDGUIDE_LLM_PROVIDER=echo."
            )
        try:
            from groq import Groq
        except ImportError as e:
            raise RuntimeError("`pip install groq` to use the Groq backend.") from e
        self._client = Groq(api_key=settings.groq_api_key)

    def generate(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        return resp.choices[0].message.content or ""


class OllamaClient(LLMClient):
    def __init__(self) -> None:
        try:
            import requests  # noqa: F401
        except ImportError as e:
            raise RuntimeError("`pip install requests` to use Ollama backend.") from e

    def generate(self, system: str, user: str) -> str:
        import requests
        resp = requests.post(
            f"{settings.ollama_url}/api/chat",
            json={
                "model": settings.ollama_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "options": {
                    "temperature": settings.llm_temperature,
                    "num_predict": settings.llm_max_tokens,
                },
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "")


def get_llm() -> LLMClient:
    provider = settings.llm_provider.lower()
    if provider == "groq":
        return GroqClient()
    if provider == "ollama":
        return OllamaClient()
    if provider == "echo":
        return EchoClient()
    raise ValueError(f"Unknown LLM provider: {provider}")
