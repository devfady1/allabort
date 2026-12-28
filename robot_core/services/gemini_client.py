import asyncio
from contextlib import asynccontextmanager
import logging
import time
from typing import Any, AsyncIterator
import weakref

import httpx
from django.conf import settings

logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
ROTATABLE_STATUS_CODES = frozenset({400, 403, 429})
_REAL_ASYNC_CLIENT_CLS = httpx.AsyncClient
_LOOP_CLIENTS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = (
    weakref.WeakKeyDictionary()
)
_MODEL_404_TTL_SECONDS = 600.0


class GeminiClientError(Exception):
    """Raised when the Gemini API call fails across available keys/models."""


class GeminiConfigurationError(GeminiClientError):
    """Raised when GEMINI_API_KEYS is missing or empty."""


def _mask_key(key: str) -> str:
    if len(key) <= 8:
        return "****"
    return f"{key[:4]}...{key[-4:]}"


@asynccontextmanager
async def _borrow_http_client(timeout: httpx.Timeout) -> AsyncIterator[httpx.AsyncClient]:
    """Reuse a keep-alive connection pool per event loop, or honor unittest mocks."""
    if httpx.AsyncClient is not _REAL_ASYNC_CLIENT_CLS:
        async with httpx.AsyncClient(timeout=timeout) as mocked_client:
            yield mocked_client
        return

    loop = asyncio.get_running_loop()
    shared = _LOOP_CLIENTS.get(loop)
    if shared is None or shared.is_closed:
        shared = _REAL_ASYNC_CLIENT_CLS(
            limits=httpx.Limits(
                max_keepalive_connections=12,
                max_connections=24,
                keepalive_expiry=90.0,
            ),
        )
        _LOOP_CLIENTS[loop] = shared
    yield shared


class GeminiClient:
    """Async REST client for Gemini v1beta with persistent pooling, key rotation & fallback."""

    def __init__(
        self,
        api_keys: list[str] | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        models: list[str] | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._explicit_keys = api_keys
        self._explicit_primary_model = primary_model
        self._explicit_fallback_model = fallback_model
        self._explicit_models = models
        self._explicit_timeout = timeout_seconds
        self._key_index = 0
        self._unavailable_models_until: dict[str, float] = {}

    def _get_keys(self) -> list[str]:
        if self._explicit_keys is not None:
            keys = [k.strip() for k in self._explicit_keys if k and k.strip()]
        else:
            raw = getattr(settings, "GEMINI_API_KEYS", "")
            keys = [k.strip() for k in raw.split(",") if k.strip()]
        if not keys:
            raise GeminiConfigurationError(
                "GEMINI_API_KEYS is not configured. Add comma-separated keys to .env."
            )
        return keys

    def _get_models(self) -> list[str]:
        if self._explicit_models:
            raw_models = [m.strip() for m in self._explicit_models if m and m.strip()]
        elif not self._explicit_primary_model and not self._explicit_fallback_model:
            configured = getattr(settings, "GEMINI_MODELS", None) or []
            if configured:
                raw_models = [m.strip() for m in configured if m and m.strip()]
            else:
                primary = getattr(settings, "GEMINI_PRIMARY_MODEL", "gemini-3.5-flash-lite")
                fallback = getattr(settings, "GEMINI_FALLBACK_MODEL", "gemini-2.5-flash")
                raw_models = [primary]
                if fallback and fallback not in raw_models:
                    raw_models.append(fallback)
        else:
            primary = self._explicit_primary_model or getattr(
                settings, "GEMINI_PRIMARY_MODEL", "gemini-3.5-flash-lite"
            )
            fallback = self._explicit_fallback_model or getattr(
                settings, "GEMINI_FALLBACK_MODEL", "gemini-2.5-flash"
            )
            raw_models = [primary]
            if fallback and fallback not in raw_models:
                raw_models.append(fallback)

        if len(raw_models) <= 1:
            return raw_models

        now = time.monotonic()
        active = [
            m
            for m in raw_models
            if self._unavailable_models_until.get(m, 0.0) <= now
        ]
        return active if active else raw_models

    @staticmethod
    def _payload_for_model(payload: dict[str, Any], model: str) -> dict[str, Any]:
        gen_cfg = payload.get("generationConfig")
        has_custom_thinking = isinstance(gen_cfg, dict) and "thinkingConfig" in gen_cfg
        lower_model = model.lower()
        if "tts" in lower_model:
            return payload

        thinking_cfg: dict[str, Any] | None = None
        if not has_custom_thinking:
            if "2.5" in lower_model:
                thinking_cfg = {"thinkingBudget": 0}
            elif "flash-lite" in lower_model:
                thinking_cfg = {"thinkingLevel": "MINIMAL"}
            elif lower_model.startswith("gemini-3") or lower_model.startswith("gemini-4"):
                thinking_cfg = {"thinkingLevel": "LOW"}

        if thinking_cfg is None:
            return payload

        cloned = dict(payload)
        new_cfg = dict(gen_cfg) if isinstance(gen_cfg, dict) else {}
        new_cfg["thinkingConfig"] = thinking_cfg
        cloned["generationConfig"] = new_cfg
        return cloned

    def _get_timeout(self) -> float:
        if self._explicit_timeout is not None:
            return self._explicit_timeout
        return float(getattr(settings, "GEMINI_TIMEOUT_SECONDS", 10.0))

    async def generate_content(self, payload: dict[str, Any]) -> dict[str, Any]:
        keys = self._get_keys()
        models = self._get_models()
        timeout = httpx.Timeout(self._get_timeout(), connect=4.0)
        last_error: str = "Unknown Gemini error"

        async with _borrow_http_client(timeout) as client:
            for model_idx, model in enumerate(models):
                has_fallback = model_idx < len(models) - 1
                url = f"{GEMINI_API_BASE}/{model}:generateContent"
                model_payload = self._payload_for_model(payload, model)
                should_fallback = False

                for _ in range(len(keys)):
                    key_pos = self._key_index % len(keys)
                    current_key = keys[key_pos]
                    headers = {
                        "X-goog-api-key": current_key,
                        "Content-Type": "application/json",
                    }

                    try:
                        response = await client.post(
                            url,
                            headers=headers,
                            json=model_payload,
                            timeout=timeout,
                        )
                    except httpx.TimeoutException as exc:
                        last_error = f"Model {model} timed out after {self._get_timeout()}s"
                        logger.warning(
                            "Gemini timeout on model=%s (%s): %s",
                            model,
                            _mask_key(current_key),
                            exc,
                        )
                        if has_fallback:
                            should_fallback = True
                            break
                        raise GeminiClientError(last_error) from exc
                    except httpx.HTTPError as exc:
                        last_error = f"HTTP transport error on model {model}: {exc}"
                        logger.warning("Gemini transport error on model=%s: %s", model, exc)
                        if has_fallback:
                            should_fallback = True
                            break
                        raise GeminiClientError(last_error) from exc

                    if response.status_code == 200:
                        self._key_index = key_pos
                        return response.json()

                    if response.status_code == 404:
                        # Cache 404 models so subsequent calls skip non-existent IDs in 0ms
                        if httpx.AsyncClient is _REAL_ASYNC_CLIENT_CLS and has_fallback:
                            self._unavailable_models_until[model] = (
                                time.monotonic() + _MODEL_404_TTL_SECONDS
                            )
                        last_error = f"Model {model} returned HTTP 404"
                        logger.warning(
                            "Gemini 404 on model=%s (%s); switching to next model if available.",
                            model,
                            _mask_key(current_key),
                        )
                        if has_fallback:
                            should_fallback = True
                            break
                        raise GeminiClientError(last_error)

                    if response.status_code == 503:
                        last_error = f"Model {model} returned HTTP 503"
                        logger.warning(
                            "Gemini 503 on model=%s (%s); switching to next model if available.",
                            model,
                            _mask_key(current_key),
                        )
                        if has_fallback:
                            should_fallback = True
                            break
                        raise GeminiClientError(last_error)

                    if response.status_code in ROTATABLE_STATUS_CODES:
                        last_error = (
                            f"Model {model} returned HTTP {response.status_code}: "
                            f"{response.text[:300]}"
                        )
                        logger.warning(
                            "Rotating Gemini key after HTTP %s on model=%s key=%s",
                            response.status_code,
                            model,
                            _mask_key(current_key),
                        )
                        self._key_index = (key_pos + 1) % len(keys)
                        should_fallback = True
                        continue

                    raise GeminiClientError(
                        f"Gemini API error HTTP {response.status_code} on {model}: "
                        f"{response.text[:400]}"
                    )

                if should_fallback and has_fallback:
                    logger.info("Switching from exhausted model=%s to next fallback model", model)
                    continue
                break

        raise GeminiClientError(last_error)

    @staticmethod
    def extract_text(response_data: dict[str, Any]) -> str:
        candidates = response_data.get("candidates") or []
        if not candidates:
            prompt_feedback = response_data.get("promptFeedback")
            raise GeminiClientError(
                f"Gemini returned no candidates (feedback={prompt_feedback})"
            )

        parts = (candidates[0].get("content") or {}).get("parts") or []
        texts = [part["text"] for part in parts if isinstance(part, dict) and "text" in part]
        combined = "".join(texts).strip()
        if not combined:
            raise GeminiClientError("Gemini candidate contained no text parts.")
        return combined


gemini_client = GeminiClient()
