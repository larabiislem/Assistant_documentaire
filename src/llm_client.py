from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, Iterator, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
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
    """LangChain ChatOpenAI client for Gemma 4 31B via OpenAI-compatible base_url."""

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

    def _to_lc_messages(self, messages: List[Dict[str, str]]) -> List[BaseMessage]:
        converted: List[BaseMessage] = []
        for msg in messages:
            role = (msg.get("role") or "user").lower().strip()
            content = str(msg.get("content") or "")
            if role == "system":
                converted.append(SystemMessage(content=content))
            elif role == "assistant":
                converted.append(AIMessage(content=content))
            else:
                converted.append(HumanMessage(content=content))
        return converted

    def as_langchain_llm(
        self,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
        streaming: bool = False,
    ) -> ChatOpenAI:
        """Instantiate a configured LangChain ChatOpenAI model pointing at Gemma 4 31B."""
        model_kwargs: Dict[str, Any] = {}
        if json_mode:
            model_kwargs["response_format"] = {"type": "json_object"}
        return ChatOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            model=self.model,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            timeout=self.timeout,
            max_retries=1,
            streaming=streaming,
            model_kwargs=model_kwargs,
        )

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

    @staticmethod
    def _extract_content(raw_content: Any) -> str:
        if isinstance(raw_content, list):
            parts = [
                part.get("text", "")
                for part in raw_content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            return "".join(parts)
        return str(raw_content or "")

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Send a synchronous chat completion request via LangChain ChatOpenAI."""
        if not self.is_configured():
            return LLMResponse(
                text="",
                model=self.model,
                latency_ms=0.0,
                error="Client LLM non configuré (clé API ou URL manquante).",
            )

        lc_messages = self._to_lc_messages(messages)
        t0 = time.perf_counter()
        try:
            llm = self.as_langchain_llm(
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                streaming=False,
            )
            try:
                ai_msg = llm.invoke(lc_messages)
            except Exception as first_exc:
                # Some gateways reject response_format=json_object; retry gracefully once
                if json_mode and "400" in str(first_exc):
                    llm_plain = self.as_langchain_llm(
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=False,
                        streaming=False,
                    )
                    ai_msg = llm_plain.invoke(lc_messages)
                else:
                    raise

            latency_ms = (time.perf_counter() - t0) * 1000.0
            content = self._extract_content(ai_msg.content)
            meta = getattr(ai_msg, "response_metadata", {}) or {}
            token_usage = meta.get("token_usage") or getattr(ai_msg, "usage_metadata", {}) or {}
            usage: Dict[str, int] = {}
            for src_key, dst_key in (
                ("prompt_tokens", "prompt_tokens"),
                ("completion_tokens", "completion_tokens"),
                ("total_tokens", "total_tokens"),
                ("input_tokens", "prompt_tokens"),
                ("output_tokens", "completion_tokens"),
            ):
                if src_key in token_usage and token_usage[src_key] is not None and dst_key not in usage:
                    try:
                        usage[dst_key] = int(token_usage[src_key])
                    except (TypeError, ValueError):
                        pass

            model_name = str(meta.get("model_name") or meta.get("model") or self.model)
            return LLMResponse(
                text=content,
                model=model_name,
                latency_ms=round(latency_ms, 1),
                usage=usage,
                error=None,
            )
        except TimeoutError:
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
        """Yield streamed token chunks via LangChain ChatOpenAI.stream()."""
        if not self.is_configured():
            yield ""
            return
        lc_messages = self._to_lc_messages(messages)
        try:
            llm = self.as_langchain_llm(
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=False,
                streaming=True,
            )
            for chunk in llm.stream(lc_messages):
                text = self._extract_content(chunk.content)
                if text:
                    yield text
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
