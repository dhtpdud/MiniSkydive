"""Provider presets, model listing, and the connection test behind the API settings form."""
from __future__ import annotations

import base64
import io
import time
from dataclasses import replace
from typing import Any, NamedTuple
from urllib.parse import quote_plus, urlsplit

from PIL import Image

from ..config import LLMConfig, sanitize_api_token
from .client import UnifiedDualModeLLM
from .realtime_bridge import probe_realtime, resolve_realtime_provider

EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")


class Preset(NamedTuple):
    label: str
    dialect: str
    url: str
    model: str = ""  # blank = the user picks from the server's own list; image input is required
    key_url: str = ""


_GEMINI_HTTP = "https://generativelanguage.googleapis.com/v1beta/openai"

PRESETS = (
    Preset("OpenAI", "openai", "https://api.openai.com/v1", "gpt-6-luna", "https://platform.openai.com/api-keys"),
    Preset("Google Gemini", "openai", _GEMINI_HTTP, "gemini-3.8-flash", "https://aistudio.google.com/apikey"),
    Preset("Anthropic Claude", "openai", "https://api.anthropic.com/v1", "claude-opus-5-6", "https://platform.claude.com/settings/keys"),
    Preset("Claude Code (this PC)", "openai", "claude-code://local", "sonnet"),  # signed in by itself, so no key
    Preset("OpenRouter", "openai", "https://openrouter.ai/api/v1", "", "https://openrouter.ai/keys"),
    Preset("Groq", "openai", "https://api.groq.com/openai/v1", "", "https://console.groq.com/keys"),
    Preset("DeepSeek", "openai", "https://api.deepseek.com/v1", "", "https://platform.deepseek.com/api_keys"),
    Preset("Mistral AI", "openai", "https://api.mistral.ai/v1", "mistral-small-latest", "https://console.mistral.ai/api-keys"),
    Preset("xAI Grok", "openai", "https://api.x.ai/v1", "", "https://console.x.ai"),
    Preset("Ollama (local)", "openai", "http://127.0.0.1:11434/v1"),
    Preset("LM Studio (local)", "openai", "http://127.0.0.1:1234/v1"),
    Preset("vLLM / SGLang (local)", "deepseek", "http://127.0.0.1:8000/v1"),
    Preset("OpenAI Realtime", "openai_realtime", "wss://api.openai.com/v1/realtime", "gpt-4o-realtime-preview",
           "https://platform.openai.com/api-keys"),
    Preset("Gemini Live", "gemini_live",
           "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
           "gemini-2.0-flash-live-001", "https://aistudio.google.com/apikey"),
)


def url_origin(url: str) -> str:
    """The server a saved API key belongs to. `wss://host` and `https://host` are the same server."""
    try:
        parts = urlsplit((url or "").strip().lower())
        port = parts.port
    except ValueError:
        return ""
    secure = parts.scheme in ("https", "wss")
    return f"{'https' if secure else 'http'}://{parts.hostname or ''}:{port or (443 if secure else 80)}"


def _describe(exc: Exception, cfg: LLMConfig) -> str:
    text = str(exc) or type(exc).__name__
    key = sanitize_api_token(cfg.api_key())
    for secret in {key, quote_plus(key)} - {""}:
        text = text.replace(secret, "***")
    return text[:400]


async def list_models(cfg: LLMConfig) -> dict[str, Any]:
    provider = resolve_realtime_provider(cfg)
    if provider == "gemini_live":
        cfg = replace(cfg, base_url=_GEMINI_HTTP)
    elif provider == "openai_realtime":
        base = "http" + cfg.base_url[2:] if cfg.base_url.startswith("ws") else cfg.base_url
        cfg = replace(cfg, base_url=base.removesuffix("/realtime"))
    llm = UnifiedDualModeLLM(cfg)
    try:
        ids = await llm.list_models()
        if provider:
            ids = [i for i in ids if "live" in i or "realtime" in i]
        return {"ok": True, "models": ids}
    except Exception as exc:
        return {"ok": False, "error": _describe(exc, cfg)}
    finally:
        await llm.aclose()


async def _ask(llm: UnifiedDualModeLLM, content: Any) -> str:
    """Use both request shapes the agent depends on, at the chosen effort: the action stream and the JSON reflection."""
    messages = [{"role": "user", "content": content}]
    action = "".join([part async for part in llm.stream_deep_action(messages)])
    slow = (await llm.reflect_low_thinking(messages)).content
    if not action.strip() or not slow.strip():
        raise RuntimeError("The model returned an empty reply")
    return action


async def check_connection(cfg: LLMConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    vision: bool | None = None  # None = not checked (realtime sockets)
    llm = UnifiedDualModeLLM(cfg)
    try:
        if provider := resolve_realtime_provider(cfg):
            await probe_realtime(cfg, provider)
        else:
            question = 'What is the main color of the image? Reply with JSON only: {"color": "<one English word>"}'
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (255, 0, 0)).save(buf, "PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            try:
                reply = await _ask(llm, [{"type": "text", "text": question},
                                         {"type": "image_url", "image_url": {"url": url}}])
                vision = "red" in reply.lower()
            except RuntimeError as image_error:
                try:
                    await _ask(llm, question)
                except Exception:
                    raise image_error from None
                vision = False
        return {"ok": True, "vision": vision, "ms": round((time.perf_counter() - t0) * 1000)}
    except Exception as exc:
        return {"ok": False, "error": _describe(exc, cfg)}
    finally:
        await llm.aclose()
