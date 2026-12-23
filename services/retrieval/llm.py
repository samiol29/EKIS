"""One Gemini client with a deadline, a disk cache and call counting. Used by HyDE and rewriting."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import Settings

logger = logging.getLogger(__name__)
_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ekis-llm")


class LLMError(RuntimeError):
    """The call failed, timed out or returned nothing. Callers fall back."""


def api_key() -> str | None:
    """GEMINI_API_KEY or GOOGLE_API_KEY, from the environment or else from .env. Never logged."""
    names = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    for name in names:
        if os.getenv(name):
            return os.getenv(name)
    env_file = os.getenv("EKIS_ENV_FILE", ".env")
    if env_file and Path(env_file).is_file():
        from dotenv import dotenv_values

        values = dotenv_values(env_file)  # read the key only; nothing else from the file is applied
        return next((values[n] for n in names if values.get(n)), None)
    return None


def new_client(settings: Settings):
    from google import genai
    from google.genai import types

    # vertexai=False: Vertex AI is billed. The SDK deadline only stops abandoned calls; ours is stricter.
    return genai.Client(
        api_key=api_key(),
        vertexai=False,
        http_options=types.HttpOptions(timeout=int(max(settings.llm_timeout, 10) * 1000),
                                       retry_options=types.HttpRetryOptions(attempts=1)),
    )


def thinking_config(model: str):
    """Keep Gemini 3 from spending the output budget on thinking."""
    from google.genai import types

    return types.ThinkingConfig(thinking_level="minimal") if model.startswith("gemini-3") else None


class LLM:
    def __init__(self, settings: Settings, client=None):
        self.settings = settings
        self._client = client
        self.calls = 0
        self.cache_hits = 0

    @property
    def available(self) -> bool:
        return self.settings.llm and (self._client is not None or api_key() is not None)

    @property
    def client(self):
        if self._client is None:
            self._client = new_client(self.settings)
        return self._client

    def _cache_path(self, *parts) -> Path | None:
        if not self.settings.llm_cache:
            return None
        key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
        return Path(self.settings.data_dir) / "llm_cache" / f"{key}.json"

    def generate(self, prompt: str, *, temperature: float = 0.0, max_output_tokens: int = 300, variant: int = 0) -> str:
        """`variant` separates the cache entries of repeated samples of one prompt."""
        if not self.available:
            raise LLMError("no API key is set, or EKIS_LLM is off")
        model = self.settings.llm_model
        cached = self._cache_path(model, prompt, temperature, max_output_tokens, variant)
        if cached and cached.exists():
            self.cache_hits += 1
            return json.loads(cached.read_text(encoding="utf-8"))["text"]

        def call():
            from google.genai import types

            return self.client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_output_tokens,
                                                   thinking_config=thinking_config(model)),
            ).text

        self.calls += 1
        try:
            self.client  # created here so that loading the SDK does not count against the deadline
            text = (_pool.submit(call).result(timeout=self.settings.llm_timeout) or "").strip()
        except TimeoutError:
            raise LLMError(f"no reply within {self.settings.llm_timeout}s") from None
        except Exception as error:
            raise LLMError(f"{type(error).__name__}: {str(error)[:200]}") from None
        if not text:
            raise LLMError("empty reply")
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps({"model": model, "text": text}), encoding="utf-8")
        return text
