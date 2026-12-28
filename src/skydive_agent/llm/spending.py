"""What the AI has cost today, on the whole computer, and the limit on it (`daily_limit_usd`).

Every request goes through a `Bill`: it asks the user once today's limit is reached, and then counts what the answer says it
has cost, or its tokens at list price. A small file beside the saved notes has the sum of each day. Several threads and
programs may add to it at the same moment, so it is a database. Trouble with it never stops a task: the sum is then only
kept as long as the program runs.
"""
from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import math
import os
import re
import sys
import threading
import time
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator
from urllib.parse import urlsplit

import httpx

from ..config import LLMConfig, _default_user_data_dir
from .claude_code import is_claude_code

if TYPE_CHECKING:
    from ..agent.runtime import SkyDiveRuntime

# List prices in USD per million tokens, read on 2026-12-29 from the pages named here: input, cached input, output, and what
# they are multiplied with in a request of more than so many tokens: (tokens, input, output). A model whose price could not be
# confirmed is left out. Taxes, discounts, free tiers and speech recognition are not in here.
_OPENAI_LONG = (272_000, 2, 1.5)
_REALTIME = {"text": (4, 0.4, 24), "audio": (32, 0.4, 64), "image": (5, 0.5, 0)}
_REALTIME_OLDER = {**_REALTIME, "text": (4, 0.4, 16)}
_REALTIME_MINI = {"text": (0.6, 0.06, 2.4), "audio": (10, 0.3, 20), "image": (0.8, 0.08, 0)}
_PRICES: dict[str, dict[str, Any]] = {
    "api.anthropic.com": {  # https://platform.claude.com/docs/en/about-claude/pricing
        "claude-fable-5-2": (8, 0.2, 40),
        "claude-fable-5-1": (10, 0.25, 50),
        "claude-fable-5": (10, 1, 50),
        "claude-opus-5-6": (4, 0.2, 20),
        "claude-opus-5-5": (4, 0.2, 20),
        "claude-opus-5": (5, 0.5, 25),
        "claude-opus-4-8": (5, 0.5, 25),
        "claude-opus-4-7": (5, 0.5, 25),
        "claude-opus-4-6": (5, 0.5, 25),
        "claude-opus-4-5": (5, 0.5, 25),
        "claude-sonnet-5-6": (2, 0.1, 10),
        "claude-sonnet-5-5": (2, 0.1, 10),
        "claude-sonnet-5": (2, 0.2, 10),
        "claude-sonnet-4-6": (3, 0.3, 15),
        "claude-haiku-5-5": (0.1, 0.01, 0.5, (100_000, 5, 5)),
        "claude-haiku-4-5": (1, 0.1, 5),
    },
    "api.openai.com": {  # https://developers.openai.com/api/docs/pricing
        "gpt-6.3-astra": (8, 0.4, 40, _OPENAI_LONG),
        "gpt-6.2-astra": (8, 0.4, 40, _OPENAI_LONG),
        "gpt-6-astra": (10, 1, 50, _OPENAI_LONG),
        "gpt-6.2-sol": (2, 0.1, 10, _OPENAI_LONG),
        "gpt-6.1-sol": (2, 0.1, 10, _OPENAI_LONG),
        "gpt-6-sol": (2, 0.2, 10, _OPENAI_LONG),
        "gpt-6.1-terra": (1, 0.05, 5, _OPENAI_LONG),
        "gpt-6-luna": (0.1, 0.01, 0.5, _OPENAI_LONG),
        "gpt-5.6-sol": (5, 0.5, 30, _OPENAI_LONG),
        "gpt-5.6-terra": (2, 0.2, 12, _OPENAI_LONG),
        "gpt-5.6-luna": (0.2, 0.02, 1.2, _OPENAI_LONG),
        "gpt-5.5-pro": (30, 30, 180, _OPENAI_LONG),
        "gpt-5.5": (5, 0.5, 30, _OPENAI_LONG),
        "gpt-5.4-pro": (30, 30, 180, _OPENAI_LONG),
        "gpt-5.4": (2.5, 0.25, 15, _OPENAI_LONG),
        "gpt-5.4-mini": (0.75, 0.075, 4.5),
        "gpt-5.4-nano": (0.2, 0.02, 1.25),
        "gpt-5.2-pro": (21, 21, 168),
        "gpt-5.2": (1.75, 0.175, 14),
        "gpt-5.1": (1.25, 0.125, 10),
        "gpt-4.1": (2, 0.5, 8),
        "gpt-4.1-mini": (0.4, 0.1, 1.6),
        "gpt-4o": (2.5, 1.25, 10),
        "gpt-4o-mini": (0.15, 0.075, 0.6),
        "gpt-realtime-2.1": _REALTIME,
        "gpt-realtime-2": _REALTIME,
        "gpt-realtime-1.5": _REALTIME_OLDER,
        "gpt-realtime": _REALTIME_OLDER,
        "gpt-realtime-2.1-mini": _REALTIME_MINI,
        "gpt-realtime-mini": _REALTIME_MINI,
    },
    "generativelanguage.googleapis.com": {  # https://aistudio.google.com/docs/pricing
        "gemini-4-carbon": (4, 0.2, 20),
        "gemini-4-neon": (3, 0.15, 15),
        "gemini-helium": (1.5, 0.075, 7.5),
        "gemini-4-hydrogen": (1.5, 0.075, 7.5),
        "gemini-3.8-flash": (1.5, 0.15, 7.5),  # this one and the next cost half of it until the end of 2026
        "gemini-3.6-flash": (1.5, 0.15, 7.5),
        "gemini-3.5-flash-lite": (0.3, 0.03, 2.5),
        "gemini-3.1-pro-preview": (2, 0.2, 12, (200_000, 2, 1.5)),
        "gemini-3.1-flash-lite": (0.25, 0.025, 1.5),
        "gemini-3-flash-preview": (0.5, 0.05, 3),
        "gemini-2.5-flash-lite": (0.1, 0.01, 0.4),
    },
    "api.deepseek.com": {  # https://api-docs.deepseek.com/quick_start/pricing, at its peak hours: half of it otherwise
        "deepseek-flash": (0.3, 0.006, 1.2),
        "deepseek-v4-flash": (0.3, 0.006, 1.2),
        "deepseek-v4-flash-vision-exp": (0.3, 0.006, 1.2),
        "deepseek-v4-pro": (1.32, 0.044, 3.96),
    },
    "api.mistral.ai": {  # https://docs.mistral.ai/models/mistral-small-4-0-26-03
        "mistral-small-latest": (0.15, 0.15, 0.6),
        "mistral-small-2603": (0.15, 0.15, 0.6),
    },
    "api.groq.com": {  # https://console.groq.com/docs/models
        "openai/gpt-oss-120b": (0.33, 0.33, 0.71),
        "openai/gpt-oss-20b": (0.17, 0.17, 0.36),
        "qwen/qwen3.8-27b": (0.8, 0.8, 4),
    },
}
# These say in each answer what it has cost: https://openrouter.ai/docs/use-cases/usage-accounting (in credits, which are USD)
# and https://docs.x.ai/developers/cost-tracking (10^10 ticks are one USD).
_TELLS_COST = ("openrouter.ai", "api.x.ai")
_CACHE_WRITE = 1.25  # x input. Both that charge for it, Claude and OpenAI since GPT-5.6, take the same
_WEB_SEARCH_USD = 0.01  # Claude's, for each

# What the user is asked and told. The brain knows no language, so the Windows app sends these in the user's own.
texts = {
    "question": "The AI has cost about {spent} today. Allow {limit} more?",
    "detail": "Your daily limit is {limit}. You can change it in the settings.",
    "stopped": "I have stopped: the AI has cost about {spent} today, and the daily limit is {limit}. You can change it in the settings.",
}

# Only the Windows app has the setting and can ask. Elsewhere nobody could get past the limit before midnight
_LIMITED = sys.platform == "win32"
_lock = threading.Lock()
_today: dict[str, Any] = {"day": ""}  # what this program knows of today's sum
_held: dict[object, float] = {}  # what the requests under way will probably cost
_last_cost: dict[tuple[str, str], float] = {}  # of a finished request to this model, as a guess for the next ones
_may_ask: ContextVar[bool] = ContextVar("may_ask", default=True)


class LimitReached(RuntimeError):
    """No more requests today. `asked`: the user has just been asked, or could not be. False: they need not hear it again."""

    def __init__(self, message: str, *, asked: bool) -> None:
        super().__init__(message)
        self.asked = asked


@contextlib.contextmanager
def without_asking() -> Iterator[None]:
    """For what the user is not waiting for: over the limit it is just left out."""
    token = _may_ask.set(False)
    try:
        yield
    finally:
        _may_ask.reset(token)


def _host(url: str) -> str:
    try:
        return urlsplit(url if "://" in url else f"//{url}").hostname or ""
    except ValueError:
        return ""


def _is_free(cfg: LLMConfig) -> bool:
    """Claude Code runs on the user's plan, and a server in their own network costs nothing for each request."""
    if is_claude_code(cfg.base_url):
        return True
    host = _host(cfg.base_url or "")
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        return "." not in host or host.endswith((".local", ".localhost", ".lan", ".internal"))


def _model(name: str) -> str:
    return re.sub(r"-\d{4}-?\d\d-?\d\d$", "", name.strip().lower().removeprefix("models/"))


def _price(cfg: LLMConfig) -> Any:
    return _PRICES.get(_host(cfg.base_url or ""), {}).get(_model(cfg.model or ""))


def knows_price(cfg: LLMConfig) -> bool:
    """Whether `daily_limit_usd` can hold for this AI, and for the one that acts for it."""
    known = _is_free(cfg) or _host(cfg.base_url or "") in _TELLS_COST or _price(cfg) is not None
    return known and (cfg.fast is None or knows_price(cfg.fast))


def _number(of: Any, *path: str) -> float:
    """What a server has written there, or 0 if that is no sensible number."""
    for key in path:
        of = of.get(key) if isinstance(of, dict) else None
    good = isinstance(of, (int, float)) and not isinstance(of, bool) and math.isfinite(of) and of > 0
    return float(of) if good else 0.0


def cost(cfg: LLMConfig, usage: dict[str, Any]) -> float:
    """What an answer with this `usage`, just as the server wrote it, has cost in USD. 0 if the price is not known."""
    host, price = _host(cfg.base_url or ""), _price(cfg)
    if host == "openrouter.ai":
        own_key = _number(usage, "cost_details", "upstream_inference_cost") if usage.get("is_byok") is True else 0.0
        return _number(usage, "cost") + own_key
    if host == "api.x.ai":
        return _number(usage, "cost_in_usd_ticks") / 1e10
    if price is None:
        return 0.0
    if isinstance(price, dict):  # OpenAI Realtime
        usd = 0.0
        for kind, (fresh, cached, output) in price.items():
            given, kept = _number(usage, "input_token_details", f"{kind}_tokens"), _number(usage, "input_token_details", "cached_tokens_details", f"{kind}_tokens")
            usd += max(0.0, given - kept) * fresh + kept * cached + _number(usage, "output_token_details", f"{kind}_tokens") * output
        return usd / 1e6
    if host == "api.anthropic.com":  # it counts the three kinds of input apart
        kept, written = _number(usage, "cache_read_input_tokens"), _number(usage, "cache_creation_input_tokens")
        given, made = _number(usage, "input_tokens") + kept + written, _number(usage, "output_tokens")
    else:
        given = _number(usage, "prompt_tokens")
        kept = _number(usage, "prompt_tokens_details", "cached_tokens") or _number(usage, "prompt_cache_hit_tokens")
        written = _number(usage, "prompt_tokens_details", "cache_write_tokens")
        made = max(_number(usage, "completion_tokens"), _number(usage, "total_tokens") - given)  # some leave the thinking out of the first
    fresh, cached, output, (long, more_input, more_output) = *price[:3], price[3] if len(price) > 3 else (math.inf, 1, 1)
    if given <= long:
        more_input = more_output = 1
    usd = (max(0.0, given - kept - written) + written * _CACHE_WRITE) * fresh * more_input + kept * cached * more_input + made * output * more_output
    return usd / 1e6 + _number(usage, "server_tool_use", "web_search_requests") * _WEB_SEARCH_USD


def _file() -> Path:
    return Path(os.environ.get("SKYDIVE_NOTES_DIR") or _default_user_data_dir()) / "spending.db"


def _store(day: str, usd: float, allowed: float) -> tuple[float, float]:
    import sqlite3  # here, so that a Python without it can still do everything else

    path = _file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Short, as everything waits meanwhile
        with contextlib.closing(sqlite3.connect(path, timeout=0.2, isolation_level=None)) as db:
            db.execute("PRAGMA synchronous=OFF")  # a power cut may cost the last sums, a slow disk must not cost time
            db.execute("CREATE TABLE IF NOT EXISTS days (day TEXT PRIMARY KEY, usd REAL NOT NULL, allowed REAL NOT NULL)")
            if usd or allowed:
                db.execute("BEGIN IMMEDIATE")  # all or nothing, or a try that fails halfway would count twice
                db.execute(
                    "INSERT INTO days VALUES (?, ?, ?) ON CONFLICT (day) DO UPDATE SET "
                    "usd = usd + excluded.usd, allowed = max(allowed, excluded.allowed)", (day, usd, allowed))
            sums = db.execute("SELECT usd, allowed FROM days WHERE day = ?", (day,)).fetchone() or (0.0, 0.0)
            db.commit()
            return sums
    except sqlite3.DatabaseError as exc:
        if type(exc) is sqlite3.DatabaseError:  # damaged. Its kinds are a locked file, a full disk and the like
            path.unlink(missing_ok=True)
        raise


def _book(usd: float = 0.0, *, allowed: float = 0.0) -> tuple[float, float]:
    """Add to today's sum, and return it with what the user has allowed for today. What cannot be written is kept for the next time."""
    day = time.strftime("%Y-%m-%d")
    with _lock:
        if _today["day"] != day:
            _today.update(day=day, usd=0.0, allowed=0.0, unsaved=0.0, unsaved_allowed=0.0, failed=False, at=-math.inf)
        now = _today
        if not usd and not allowed and time.monotonic() - now["at"] < 1:  # other programs are not worth a look before every request
            return now["usd"] + now["unsaved"], max(now["allowed"], now["unsaved_allowed"])
        now["at"] = time.monotonic()
        now["unsaved"] += usd
        now["unsaved_allowed"] = max(now["unsaved_allowed"], allowed)
        try:
            stored, more = _store(day, now["unsaved"], now["unsaved_allowed"])
        except Exception as exc:
            if not now["failed"]:
                print(f"[SPENDING] Not saved: {type(exc).__name__}", flush=True)
            now["failed"] = True
            return now["usd"] + now["unsaved"], max(now["allowed"], now["unsaved_allowed"])
        # The file has less if it was damaged or deleted meanwhile
        now.update(usd=max(stored, now["usd"] + now["unsaved"]), allowed=max(more, now["allowed"]), unsaved=0.0, unsaved_allowed=0.0, failed=False)
        return now["usd"], now["allowed"]


class Bill:
    """One request to an AI. Entering it waits for the user's yes if today's limit is reached; leaving it counts the cost."""

    def __init__(self, cfg: LLMConfig, budget: Budget | None = None) -> None:
        self._cfg, self._budget = LLMConfig(base_url=cfg.base_url, model=cfg.model), budget  # `cfg` changes when it falls back to another server
        self._model = (_host(cfg.base_url or ""), _model(cfg.model or ""))
        self.answered = False  # so it costs something, also if the end never comes
        self.usage: dict[str, Any] = {}  # as the server wrote it

    async def __aenter__(self) -> Bill:
        if self._budget is not None:
            await self._budget.check(self._cfg)
        _held[self] = _last_cost.get(self._model, 0.0)
        return self

    def answer(self, resp: httpx.Response) -> None:
        """An answer that came as a whole."""
        self.answered = resp.status_code < 400
        if self.answered:
            with contextlib.suppress(ValueError):
                data = resp.json()
                usage = data.get("usage") if isinstance(data, dict) else None
                self.usage = usage if isinstance(usage, dict) else {}

    async def __aexit__(self, _kind: Any, exc: BaseException | None, _tb: Any) -> None:
        guess = _held.pop(self, 0.0)
        if self.usage:
            usd = cost(self._cfg, self.usage)
            if exc is None and usd:
                _last_cost[self._model] = usd
        else:
            # Stopped midway: the server has read the request all the same
            usd = guess if self.answered or isinstance(exc, (asyncio.CancelledError, GeneratorExit, httpx.ReadTimeout)) else 0.0
        if usd:
            _book(usd)


def count(cfg: LLMConfig, usage: Any) -> None:
    """For an answer that came through no `Bill`."""
    if isinstance(usage, dict) and (usd := cost(cfg, usage)):
        _book(usd)


class Budget:
    """Today's limit for one session: its tasks, their helpers and what runs in the background share it, so only one asks."""

    def __init__(self, runtime: SkyDiveRuntime) -> None:
        self._runtime = runtime
        self._asking = asyncio.Lock()
        self._request, self._declined = 0, -1  # the user's latest one, and the one for which they have allowed no more

    def new_request(self) -> None:
        """The user wants something else, so they may be asked again. Not a flag: what they say can be the no to an open question as well."""
        self._request += 1

    def _spent(self, cfg: LLMConfig) -> tuple[float, bool]:
        """Today's sum, and whether that is too much for one more request to this AI."""
        limit = self._runtime.cfg.agent.daily_limit_usd if _LIMITED else 0.0
        if limit <= 0 or _is_free(cfg):
            return 0.0, False
        spent, allowed = _book()
        # Those under way count as well, or all the helpers together could go far over it
        return spent, spent + sum(list(_held.values())) >= max(limit, allowed)

    def over(self, cfg: LLMConfig) -> bool:
        return self._spent(cfg)[1]

    async def check(self, cfg: LLMConfig) -> bool:
        """Ask for more if today's limit is reached. Raises `LimitReached` without a yes. True = the user was asked, so time has passed."""
        if not self.over(cfg):
            return False
        asked = False
        if _may_ask.get() and self._declined != self._request:
            async with self._asking:
                spent, over = self._spent(cfg)
                if not over:  # they have just said yes to another one
                    return True
                if self._declined != (request := self._request):
                    asked = True
                    ask, limit = self._runtime.ask_user, self._runtime.cfg.agent.daily_limit_usd
                    if ask is not None and await ask(_say("question", spent, limit), _say("detail", spent, limit)):
                        _book(allowed=_book()[0] + sum(list(_held.values())) + limit)
                        return True
                    if not self.over(cfg):  # they have raised the limit instead
                        return True
                    self._declined = request
        raise LimitReached(_say("stopped", self._spent(cfg)[0], self._runtime.cfg.agent.daily_limit_usd), asked=asked)


def _say(key: str, spent: float, limit: float) -> str:
    return texts[key].replace("{spent}", f"${spent:.2f}").replace("{limit}", f"${limit:.2f}")
