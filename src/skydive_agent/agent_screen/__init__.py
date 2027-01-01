"""The helper agents' own screen: a second Windows session of the same user, shown in a window (a "child session").

`screen.ps1` turns it on and shows it, `worker.py` runs inside it and carries out what the helpers do. This is the
brain's end: it opens the screen when an agent needs it and talks to the worker. The user closes it, with its window.
"""
from __future__ import annotations

import asyncio
import base64
import itertools
import json
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from starlette.websockets import WebSocket, WebSocketDisconnect

from ..types import ScreenFrame

_ANSWER_S = 120.0  # Waiting for the mouse included
_OPEN_S = 600.0  # For the user to approve it and enter the password, and for Windows to sign in


class ScreenGone(RuntimeError):
    """The agents' screen was turned off, or what runs inside it has stopped answering."""


class AgentScreen:
    def __init__(self, port: int, on_change: Callable[[], None]) -> None:
        self._port = port
        self._on_change = on_change
        self._viewer: subprocess.Popen[bytes] | None = None
        self._folder: Path | None = None
        self._token = ""
        self._worker: WebSocket | None = None
        self._sending = asyncio.Lock()
        self._ids = itertools.count(1)
        self._taken_s = 0.0  # how long what is being done there may take by itself. The others wait for it
        self._answers: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._ears: dict[str, asyncio.Queue[tuple[str, float, bytes]]] = {}  # the agents that listen to what plays there
        self.texts: dict[str, str] = {}  # the window's words in the user's language, English without them
        self._stopping = False  # told to go away, which takes the window a moment
        self._lost = False  # the worker has gone and does not come back, even if the window is still there
        self._lines: list[str] = []
        self.closed = False  # the user closed it or did not want it, so it does not open by itself until this is reset

    @property
    def ready(self) -> bool:
        return self._worker is not None and not self._stopping

    @property
    def viewer(self) -> int:
        """The process whose window shows it, 0 = none."""
        return self._viewer.pid if self._viewer is not None and self.ready else 0

    @property
    def state(self) -> str:
        if sys.platform != "win32":
            return "unsupported"
        if self.ready:
            return "on"
        return "starting" if self._viewer is not None and self._viewer.poll() is None else "off"

    @property
    def error(self) -> str:
        """Why it went off by itself, in the user's language."""
        if self.state != "off" or self._folder is None:
            return ""
        try:
            return (self._folder / "error.txt").read_text(encoding="utf-8-sig").strip()
        except OSError:
            return ""

    def start(self) -> None:
        """Show the window that asks for approval and the Windows password."""
        if self.state != "off":
            return
        self.closed = self._stopping = self._lost = False
        self._token = secrets.token_urlsafe(24)
        self._folder = Path(tempfile.mkdtemp(prefix="miniskydive-screen-"))
        (self._folder / "texts.json").write_text(json.dumps(self.texts, ensure_ascii=False), encoding="utf-8")
        python = Path(sys.executable).with_name("pythonw.exe")
        self._viewer = subprocess.Popen(
            [
                "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-STA",
                "-File", str(Path(__file__).with_name("screen.ps1")),
                "-Dir", str(self._folder),
                "-BrainPid", str(os.getpid()),
                "-Python", str(python if python.is_file() else sys.executable),
                "-Url", f"ws://127.0.0.1:{self._port}/v1/agent-screen/worker?token={self._token}",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        print(f"[AGENT SCREEN] Starting, logs in {self._folder}", flush=True)

    async def open(self) -> None:
        """Turn it on for work that needs it, which asks the user, and wait until it can be used."""
        if self._lost and self.state != "off":
            raise ScreenGone("the AI's own screen has stopped working, and the user has to close its window before a new one can open")
        asked = waited = False
        end = asyncio.get_running_loop().time() + _OPEN_S
        try:
            while not self.ready and not self.closed and asyncio.get_running_loop().time() < end:
                if self.state == "off":
                    if waited:
                        break  # the user said no
                    self.start()
                    self.show(self._lines)  # what it is for
                    asked = True
                waited = not self._stopping
                await asyncio.sleep(0.25)
        except asyncio.CancelledError:
            if asked and not self.ready:
                self.stop()  # the work it was for was stopped, so the question goes too
            raise
        if not self.ready:
            self.closed = True
            raise ScreenGone("the AI's own screen was not opened, or was closed by the user" + (f" ({self.error})" if self.error else ""))

    def stop(self) -> None:
        """Ask the window to close; that signs the agents' session out and undoes what turning it on changed."""
        if self._folder is not None and self.state != "off":
            self.closed = self._stopping = True
            (self._folder / "stop.flag").touch()

    def show(self, lines: list[str]) -> None:
        """What the helpers are doing, for the bar above their screen."""
        self._lines = lines
        if self._folder is None:
            return
        try:
            draft = self._folder / "status.tmp"
            draft.write_text("\n".join(lines), encoding="utf-8")
            draft.replace(self._folder / "status.txt")
        except OSError:  # Being read just now; the next change brings it up to date
            pass

    async def serve(self, ws: WebSocket) -> None:
        """Talk to the worker until it goes away."""
        token = ws.query_params.get("token", "")
        if not self._token or not secrets.compare_digest(token, self._token) or self._worker is not None:
            await ws.close(code=4403)
            return
        await ws.accept()
        self._worker = ws
        print("[AGENT SCREEN] Ready", flush=True)
        self._on_change()
        try:
            while True:
                answer = await ws.receive_json()
                if "played" in answer:
                    if (ears := self._ears.get(answer["agent"])) is not None:
                        ears.put_nowait((answer["played"], answer["at"], base64.b64decode(answer["data"])))
                    continue
                waiting = self._answers.get(answer.get("id"))
                if waiting is not None and not waiting.done():
                    waiting.set_result(answer)
        except (WebSocketDisconnect, RuntimeError, ValueError):
            pass
        finally:
            self._worker = None
            if not self._stopping:  # else something newer may be waiting to open it again
                self.closed = self._lost = True
            for waiting in self._answers.values():
                if not waiting.done():
                    waiting.set_exception(ScreenGone("the agents' screen was turned off"))
            print("[AGENT SCREEN] Gone", flush=True)
            self._on_change()

    async def call(self, op: str, *, takes_s: float = 0.0, **data: Any) -> dict[str, Any]:
        """Have the worker do `op`, which may take `takes_s` by itself. Its failures come back as `{"ok": False, "error": ...}`."""
        ws = self._worker
        if ws is None:
            raise ScreenGone("the agents' screen is off")
        call_id, wait_s = next(self._ids), _ANSWER_S + takes_s + self._taken_s
        self._taken_s += takes_s
        waiting = self._answers[call_id] = asyncio.get_running_loop().create_future()
        try:
            async with self._sending:
                await ws.send_json({"id": call_id, "op": op, **data})
            return await asyncio.wait_for(waiting, wait_s)
        except TimeoutError:
            raise ScreenGone("the agents' screen has stopped answering") from None
        finally:
            self._taken_s -= takes_s
            self._answers.pop(call_id, None)

    async def listen(self, agent: str, *, hide_secrets: bool) -> AsyncIterator[tuple[str, float, bytes]]:
        """What plays there from now on, until `agent` leaves: ("sound", when, PCM16) and, whenever it changes, ("picture", when, JPEG)."""
        pieces = self._ears[agent] = asyncio.Queue()
        try:
            got = await self.call("listen", agent=agent, hide_secrets=hide_secrets)
            if not got.get("ok"):
                raise RuntimeError(got.get("error") or "nothing can be heard")
            while True:
                yield await pieces.get()
        finally:
            self._ears.pop(agent, None)

    async def look(self, agent: str, *, max_edge: int, jpeg_quality: int, hide_secrets: bool = True) -> ScreenFrame:
        """What `agent` sees: its own windows, with those of the others greyed out."""
        got = await self.call("look", agent=agent, max_edge=max_edge, jpeg_quality=jpeg_quality, hide_secrets=hide_secrets)
        if not got.get("ok"):
            raise RuntimeError(got.get("error") or "no picture")
        return ScreenFrame(jpeg_bytes=base64.b64decode(got["jpeg"]), width=int(got["width"]), height=int(got["height"]))
