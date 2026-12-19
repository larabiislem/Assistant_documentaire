from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, Iterator, List, Optional

import requests
from pydantic import BaseModel, Field

from src.config import get_settings, masked_api_key


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", flags=re.DOTALL | re.IGNORECASE)


class LLMResponse(BaseModel):
    """Normalized response returned by GemmaClient.chat()."""

    text: str = ""
    model: str = ""
    latency_ms: float = 0.0
    usage: Dict[str, int] = Field(default_factory=dict)
    error: Optional[str] = None


def strip_reasoning_and_fences(raw_text: str) -> str:
    """Clean Gemma reasoning blocks (<think>...</think>) and markdown fences."""
    if not raw_text:
        return ""
    cleaned = _THINK_TAG_RE.sub("", raw_text).strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Robustly extract a JSON dictionary from raw or markdown-fenced LLM output."""
    if not raw_text:
        return None
    candidates = [
        strip_reasoning_and_fences(raw_text),
        raw_text.strip(),
    ]
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    # Fallback: locate outermost balanced braces
    cleaned = _THINK_TAG_RE.sub("", raw_text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        snippet = cleaned[start : end + 1]
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


class GemmaClient:
    """OpenAI-compatible HTTP client for Gemma 4 31B via custom base_url."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.api_key: str = (api_key if api_key is not None else settings.llm_api_key).strip()
        raw_base = (base_url if base_url is not None else settings.llm_base_url).strip()
        self.base_url: str = raw_base.rstrip("/")
        self.model: str = (model if model is not None else settings.llm_model_name).strip()
        self.timeout: int = int(timeout if timeout is not None else settings.llm_timeout_seconds)

    def _sanitize_error(self, message: str) -> str:
        """Guarantee the API key is never leaked in logs or UI error messages."""
        safe = str(message)
        if self.api_key:
            safe = safe.replace(self.api_key, masked_api_key(self.api_key))
        return safe

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _endpoint(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def is_configured(self) -> bool:
        """Return True if an API key, base URL, and model name are configured."""
        return bool(self.api_key and self.base_url and self.model)

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Send a synchronous chat completion request to the Gemma endpoint."""
        if not self.is_configured():
            return LLMResponse(
                text="",
                model=self.model,
                latency_ms=0.0,
                error="Client LLM non configuré (clé API ou URL manquante).",
            )

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        try:
            resp = requests.post(
                self._endpoint("/chat/completions"),
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
            )
            # Some gateways reject response_format=json_object; retry gracefully once
            if resp.status_code == 400 and json_mode:
                payload.pop("response_format", None)
                resp = requests.post(
                    self._endpoint("/chat/completions"),
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout,
                )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code >= 400:
                detail = self._sanitize_error(resp.text[:300])
                return LLMResponse(
                    text="",
                    model=self.model,
                    latency_ms=round(latency_ms, 1),
                    error=f"Erreur API HTTP {resp.status_code}: {detail}",
                )

            data = resp.json()
            choices = data.get("choices") or []
            content = ""
            if choices:
                msg = choices[0].get("message") or {}
                raw_content = msg.get("content", "")
                if isinstance(raw_content, list):
                    # Handle multimodal-style content blocks if returned by gateway
                    parts = [
                        part.get("text", "")
                        for part in raw_content
                        if isinstance(part, dict) and part.get("type") == "text"
                    ]
                    content = "".join(parts)
                else:
                    content = str(raw_content or "")

            usage_raw = data.get("usage") or {}
            usage: Dict[str, int] = {}
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if key in usage_raw and usage_raw[key] is not None:
                    try:
                        usage[key] = int(usage_raw[key])
                    except (TypeError, ValueError):
                        pass

            return LLMResponse(
                text=content,
                model=str(data.get("model") or self.model),
                latency_ms=round(latency_ms, 1),
                usage=usage,
                error=None,
            )
        except requests.Timeout:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return LLMResponse(
                text="",
                model=self.model,
                latency_ms=round(latency_ms, 1),
                error=f"Délai d'attente dépassé ({self.timeout}s).",
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return LLMResponse(
                text="",
                model=self.model,
                latency_ms=round(latency_ms, 1),
                error=self._sanitize_error(f"Erreur réseau/API: {type(exc).__name__}: {exc}"),
            )

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        """Yield streamed token chunks via SSE for responsive Streamlit UI."""
        if not self.is_configured():
            yield ""
            return

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": True,
        }
        headers = self._headers()
        headers["Accept"] = "text/event-stream"

        try:
            with requests.post(
                self._endpoint("/chat/completions"),
                headers=headers,
                json=payload,
                timeout=self.timeout,
                stream=True,
            ) as resp:
                if resp.status_code >= 400:
                    return
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        evt = json.loads(data_str)
                        choices = evt.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            chunk = delta.get("content")
                            if chunk:
                                yield str(chunk)
                    except json.JSONDecodeError:
                        continue
        except Exception:
            return

    def health_check(self) -> Dict[str, Any]:
        """Verify live API connectivity without exposing secrets."""
        info: Dict[str, Any] = {
            "configured": self.is_configured(),
            "online": False,
            "model": self.model,
            "base_url": self.base_url,
            "api_key_masked": masked_api_key(self.api_key),
            "latency_ms": 0.0,
            "status": "offline",
            "error": None,
        }
        if not self.is_configured():
            info["status"] = "unconfigured"
            info["error"] = "Clé API ou URL non configurée dans .env."
            return info

        t0 = time.perf_counter()
        # Try a lightweight chat ping (works reliably across all OpenAI-compatible gateways)
        ping = self.chat(
            messages=[{"role": "user", "content": "Réponds uniquement par: OK"}],
            temperature=0.0,
            max_tokens=16,
            json_mode=False,
        )
        info["latency_ms"] = ping.latency_ms or round((time.perf_counter() - t0) * 1000.0, 1)
        if ping.error:
            info["status"] = "error"
            info["error"] = self._sanitize_error(ping.error)
            return info

        info["online"] = True
        info["status"] = "online"
        info["model"] = ping.model or self.model
        info["reply_preview"] = ping.text.strip()[:40]
        return info
