"""Claude through the Claude Code that is installed and signed in on this PC, behind the address `claude-code://local`.

`claude -p` prints the same stream events as Anthropic's Messages API, so this answers the API client's requests with them.
Each request gets a process of its own, because the app sends its whole history every time and also rewrites it. A process
takes over a second to start, so a spare one waits for the next request. A POST to /ready, with the same body as a request,
has one start before there is anything to ask.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, AsyncIterator, Coroutine

import httpx

from ..context.saved_notes import HEADER

SCHEME = "claude-code://"
_FLAGS = (
    "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
    "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config",
    "--tools", "", "--setting-sources", "",  # only the app acts on this PC, and the user's hooks and CLAUDE.md stay out
)
_KEPT_ENV = {"CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_GIT_BASH_PATH"}
_LINE_LIMIT = 2**26  # one printed line can hold a whole reply
_SPARES = 2  # acting and planning may use another model or effort
_SPARE_S = 600.0  # a spare holds about 200 MB
# It prints something within 2 s, and then every second or so, also while the model thinks. After so long without a line the
# request is stuck: on 2027-01-01, 99 % of 641 began to answer within 9 s, one took 47 s, one 196 s, and one said nothing in 60 s.
# shortcut: a version that prints nothing while the model thinks is asked twice at high effort; the second time it may take as long as it needs
_STUCK_S = 20.0
# The first event of the reply itself. On 2027-01-02, 99.5 % of 2,887 requests had it within 3.3 s, the slowest within 7 s, and 2 never
_BEGINS_S = 8.0

# It is used to having tools, and `_pack` shows it the replies of both modes, the planner's JSON and the command lines
_NO_TOOLS = (
    "\n\nThe app reads your reply and carries it out itself. You have no tools here and need none, so never say that you cannot act: "
    "write the reply. <your_earlier_reply> holds what you have answered so far, sometimes as the planner and sometimes as the one who acts. "
    "Do not go by the format of those: only the [MODE: ...] of the last message says which format is wanted now."
)

Key = tuple[str, str, str]  # model, effort, system prompt: fixed when a process starts


def is_claude_code(url: str | None) -> bool:
    return (url or "").strip().lower().startswith(SCHEME)


def _child_env() -> dict[str, str]:
    """Without API keys and addresses, which Claude Code would use, and bill, instead of the user's sign-in."""
    env = {k: v for k, v in os.environ.items() if k.upper() in _KEPT_ENV or not k.upper().startswith(("ANTHROPIC", "CLAUDE"))}
    return {**env, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}


def _pack(messages: list[dict[str, Any]]) -> bytes:
    """The history as one user message, as the CLI takes no earlier replies. A turn never packs differently later: that would lose the cache."""
    blocks: list[dict[str, Any]] = []
    for msg in messages:
        if msg["role"] == "assistant":
            text = "\n".join(b["text"] for b in msg["content"])
            blocks.append({"type": "text", "text": f"<your_earlier_reply>\n{text}\n</your_earlier_reply>"})
        else:
            blocks += msg["content"]
    return json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}).encode() + b"\n"


async def _events(
    proc: asyncio.subprocess.Process, read_s: float | None, streaming: bool, patience: float | None = None, begins_s: float | None = None
) -> AsyncIterator[dict[str, Any]]:
    """The API's stream events, and last the CLI's own `result` or `control_response`.

    `patience`: instead of `read_s` for as long as nothing of the reply can have been used, so that it can be asked for again.
    `begins_s`: the same until it begins.
    """
    patience = patience or read_s
    assert proc.stdout
    spoke = begun = False
    while True:
        try:
            line = await asyncio.wait_for(proc.stdout.readline(), patience if begun else begins_s or patience)
        except TimeoutError:
            raise httpx.ReadTimeout("Claude Code did not answer in time") from None
        if not line:
            raise httpx.RemoteProtocolError("Claude Code stopped before it finished its reply")
        item = json.loads(line)
        event = item.get("event") or {}
        if item.get("subtype") == "api_retry":
            print(f"[CLAUDE CODE] It tries again by itself: {item.get('error_status')} {item.get('error')}", flush=True)
        # After a dropped connection the CLI writes the reply again from the start, and its actions would run twice.
        if streaming and spoke and (item.get("subtype") == "api_retry" or event.get("type") == "message_start"):
            raise httpx.RemoteProtocolError("Claude Code lost the connection in the middle of a reply")
        spoke = spoke or bool((event.get("delta") or {}).get("text"))
        if event:
            begun = True
            if streaming and spoke:
                patience = read_s
            yield event
            if not streaming and spoke and (event.get("delta") or {}).get("stop_reason") == "max_tokens":
                # The CLI now has the model go on from there, and its own `result` would hold only what comes after the cut
                yield {"type": "result", "stop_reason": "max_tokens", "usage": event.get("usage")}
                return
        elif item.get("type") in ("result", "control_response"):
            yield item
            return


class _Reply(httpx.AsyncByteStream):
    def __init__(self, transport: ClaudeCodeTransport, proc: asyncio.subprocess.Process,
                 head: list[dict[str, Any]], rest: AsyncIterator[dict[str, Any]]):
        self._transport, self._proc, self._head, self._rest = transport, proc, head, rest
        self._done = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        event = self._head.pop(0)
        while event["type"] != "result":
            yield b"data: " + json.dumps(event).encode() + b"\n\n"
            event = self._head.pop(0) if self._head else await anext(self._rest)
        self._done = True
        if event.get("is_error"):  # ending normally would run an action that was cut short
            raise httpx.RemoteProtocolError(_error_text(event))

    async def aclose(self) -> None:
        self._transport.finish(self._proc, kill=not self._done)


def _error_text(result: dict[str, Any]) -> str:
    text = str(result.get("result") or result.get("subtype"))
    return text.replace("Please run /login", "run `claude auth login` in a terminal")


class ClaudeCodeTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self._spares: dict[Key, list[asyncio.subprocess.Process]] = {}
        self._wanted: dict[Key, int] = {}  # so many spares, if not one; none once nobody will ask that any more
        self._starting: set[Key] = set()
        self._tasks: set[asyncio.Task[None]] = set()
        self._dir: tempfile.TemporaryDirectory[str] | None = None
        self._begins_s = _BEGINS_S

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/models":
            names = await self._model_names(request.extensions.get("timeout", {}).get("read"))
            return httpx.Response(200, json={"data": [{"id": name} for name in names]})
        if request.url.path not in ("/messages", "/ready"):
            return httpx.Response(404)
        body = json.loads(await request.aread())
        if not re.fullmatch(r"\w[\w.:/@\[\]-]*", body["model"]):  # goes on a command line
            return httpx.Response(404, text=f"Not a model name: {body['model']}")
        system, _, notes = "\n\n".join(block["text"] for block in body.get("system", ())).partition(HEADER)
        if notes:  # they are encrypted on the disk and may hold passwords, and `system` is written to a file
            text = f"<rest_of_your_system_prompt>{HEADER}{notes}\n</rest_of_your_system_prompt>\n"  # else the next text sticks to the last note
            body["messages"].insert(0, {"role": "user", "content": [{"type": "text", "text": text}]})
        if "[MODE: " in system:
            system += _NO_TOOLS
        key = (body["model"], (body.get("output_config") or {}).get("effort", ""), system)
        if request.url.path == "/ready":
            self._wanted[key] = body.get("spares", 1)
            self._background(self._keep_spare(key))
            return httpx.Response(200)
        read_s = request.extensions.get("timeout", {}).get("read")
        tries = [read_s] if read_s is not None and read_s <= _STUCK_S else [_STUCK_S, read_s]
        while True:
            patience = tries.pop(0)
            proc = await self._take(key)
            events = _events(proc, read_s, body["stream"], patience, min(self._begins_s, patience) if tries and patience else None)
            try:
                assert proc.stdin
                with suppress(ConnectionError):  # it already gave up; what it printed says why
                    proc.stdin.write(_pack(body["messages"]))
                    await proc.stdin.drain()
                sent = time.monotonic()
                head = [await anext(events)]
                if time.monotonic() - sent > _BEGINS_S:  # so this line is that slow, and the next one would only be sent twice as well
                    self._begins_s = _STUCK_S
                # Nothing can be carried out before its first words, so until then it may be asked again
                while head[-1]["type"] != "result" and not (body["stream"] and (head[-1].get("delta") or {}).get("text")):
                    head.append(await anext(events))
                break
            except BaseException as exc:
                self.finish(proc, kill=True)
                if not tries or not isinstance(exc, httpx.ReadTimeout):
                    raise
                print("[CLAUDE CODE] Nothing more has come, so it is asked again", flush=True)
        event = head[-1]
        if body["stream"] and len(head) > 1:
            return httpx.Response(200, stream=_Reply(self, proc, head, events))
        self.finish(proc, kill=event.get("stop_reason") == "max_tokens")
        if event.get("is_error"):
            return httpx.Response(500, text=_error_text(event))  # not 400, which is read as a refused field
        return httpx.Response(200, json={"type": "message", "content": [{"type": "text", "text": event.get("result") or ""}],
                                         "stop_reason": event.get("stop_reason"), "usage": event.get("usage") or {}})

    async def _model_names(self, read_s: float | None) -> list[str]:
        """The exact versions that this Claude Code offers; it says so without asking a model."""
        # It leaves out the older versions when it may only do what is essential. A list must not make it update itself, though.
        proc = await self._start(("default", "", ""), CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="", DISABLE_AUTOUPDATER="1")
        try:
            assert proc.stdin
            proc.stdin.write(b'{"type": "control_request", "request_id": "models", "request": {"subtype": "initialize"}}\n')
            answer = await anext(_events(proc, read_s, False))
        except BaseException:
            self.finish(proc, kill=True)
            raise
        self.finish(proc)
        return [m.get("resolvedModel") or m["value"] for m in answer["response"]["response"]["models"]]

    async def _start(self, key: Key, **env: str) -> asyncio.subprocess.Process:
        program = shutil.which("claude") or shutil.which("claude", path=str(Path.home() / ".local" / "bin"))
        if not program:
            raise httpx.ConnectError("Claude Code is not installed on this PC. Get it from https://claude.com/claude-code")
        if self._dir is None:
            self._dir = tempfile.TemporaryDirectory(prefix="miniskydive-claude-", ignore_cleanup_errors=True)
        model, effort, system = key
        prompt = Path(self._dir.name, f"{hash(system):x}.txt")  # too long for a Windows command line
        if not prompt.exists():  # another process may be reading it right now
            prompt.write_text(system, encoding="utf-8")
        return await asyncio.create_subprocess_exec(
            program, *_FLAGS, "--model", model, *(("--effort", effort) if effort else ()), "--system-prompt-file", str(prompt),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            cwd=self._dir.name, env=_child_env() | env, limit=_LINE_LIMIT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    async def _take(self, key: Key) -> asyncio.subprocess.Process:
        spares = self._alive(key)
        proc = spares.pop(0) if spares else await self._start(key)
        self._background(self._keep_spare(key))
        return proc

    def _alive(self, key: Key) -> list[asyncio.subprocess.Process]:
        self._spares[key] = spares = [proc for proc in self._spares.pop(key, []) if proc.returncode is None]
        return spares

    async def _keep_spare(self, key: Key) -> None:
        if key in self._starting:
            return
        self._starting.add(key)
        try:
            # Counted once: others may take their place meanwhile, and would be replaced for ever
            for _ in range(self._wanted.get(key, 1) - len(self._alive(key))):
                proc = await self._start(key)
                self._spares.setdefault(key, []).append(proc)
                asyncio.get_running_loop().call_later(_SPARE_S, self._expire, key, proc)
                while len(self._spares) > _SPARES:  # kinds of them
                    for proc in self._spares.pop(next(iter(self._spares))):
                        self.finish(proc)
            for proc in self._alive(key)[self._wanted.get(key, 1):]:
                self._expire(key, proc)
        except (OSError, httpx.ConnectError):
            pass  # the next request will say what is wrong
        finally:
            self._starting.discard(key)

    def _expire(self, key: Key, proc: asyncio.subprocess.Process) -> None:
        if proc in (spares := self._spares.get(key, [])):
            spares.remove(proc)
            self.finish(proc)

    def finish(self, proc: asyncio.subprocess.Process, *, kill: bool = False) -> None:
        """A process ends by itself once its input closes; only a reply that nobody wants any more is cut off."""
        if proc.returncode is not None:
            return
        if kill:
            # shortcut: behind npm's `claude.cmd` this ends only the shim, and Claude Code finishes that one reply unheard;
            # end the whole process tree if that ever uses up too much of the plan.
            with suppress(ProcessLookupError):
                proc.kill()
        else:
            assert proc.stdin
            proc.stdin.close()
        self._background(self._reap(proc))

    async def _reap(self, proc: asyncio.subprocess.Process) -> None:
        try:
            await asyncio.wait_for(proc.wait(), 5.0)
        except TimeoutError:
            self.finish(proc, kill=True)

    def _background(self, work: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def aclose(self) -> None:
        while self._spares or self._tasks:  # a spare may still be starting
            for key in list(self._spares):
                for proc in self._spares.pop(key):
                    self.finish(proc)
            await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._dir is not None:
            self._dir.cleanup()
            self._dir = None
