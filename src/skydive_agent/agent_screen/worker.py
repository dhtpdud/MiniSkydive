"""Runs inside the helper agents' own Windows session and does what they ask, one turn at a time.

The session has one mouse and one keyboard for all of them. So an agent's every action and every look is a turn of a few
hundredths of a second: bring its window to the front, do it, step back. The seconds they spend thinking overlap.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import ctypes
import functools
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable
from ctypes import wintypes as w
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

if __name__ == "__main__":  # Started by its path and without a console, in a session that knows nothing of the brain's settings
    sys.stdout = sys.stderr = open(sys.argv.pop(), "a", encoding="utf-8", buffering=1)
    sys.path[0] = str(Path(__file__).resolve().parents[2])
    sys.path.append(str(Path(__file__).resolve().parents[3]))  # for `windows/played_sound.py`
    os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"

from PIL import Image, ImageDraw

from skydive_agent.actions import risky
from skydive_agent.actions import windows_executor as win
from skydive_agent.actions.bash_tool import run_safe_bash
from skydive_agent.config import _default_user_data_dir
from skydive_agent.types import ActionCommand, ScreenFrame

_KEEP_S = 6.0  # An open menu closes when another window comes to the front, so its agent has this long to go on
_KEEP_MAX_S = 30.0  # ... and this long in all
_OPEN_S = 10.0  # Until the window of a program or page is there
_GREY = (72, 72, 76)
_BROWSERS = {
    "chrome", "google chrome", "edge", "microsoft edge", "msedge", "firefox", "mozilla firefox", "whale", "naver whale",
    "brave", "opera", "vivaldi", "비발디", "browser", "web browser", "크롬", "구글 크롬", "엣지", "마이크로소프트 엣지", "파이어폭스", "웨일",
    "네이버 웨일", "브라우저", "웹 브라우저", "인터넷", "浏览器", "谷歌浏览器",
}
_NOT_YOURS = "that window belongs to another agent; open one of your own with open_url or open_app"


@dataclass(frozen=True)
class Window:
    handle: int
    pid: int
    parent: int  # the window that owns this one, 0 = none
    rect: tuple[int, int, int, int]
    popup: bool = False  # a menu, tooltip or input indicator rather than a window to work in
    menu: bool = False  # one that closes when another window comes to the front
    minimized: bool = False


class Desk:
    """The windows, mouse and clipboard of the session this runs in."""

    _SHELL = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}

    def __init__(self) -> None:
        self._u = u = ctypes.WinDLL("user32", use_last_error=True)
        self._k = k = ctypes.WinDLL("kernel32", use_last_error=True)
        self._dwm = ctypes.WinDLL("dwmapi")
        self._visit_type = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        for lib, name, result, *args in (
            (u, "EnumWindows", w.BOOL, self._visit_type, w.LPARAM),
            (u, "GetForegroundWindow", w.HWND),
            (u, "SetForegroundWindow", w.BOOL, w.HWND),
            (u, "GetWindow", w.HWND, w.HWND, w.UINT),
            (u, "GetAncestor", w.HWND, w.HWND, w.UINT),
            (u, "WindowFromPoint", w.HWND, w.POINT),
            (u, "GetWindowRect", w.BOOL, w.HWND, ctypes.POINTER(w.RECT)),
            (u, "GetWindowThreadProcessId", w.DWORD, w.HWND, ctypes.POINTER(w.DWORD)),
            (u, "GetWindowLongW", w.LONG, w.HWND, ctypes.c_int),
            (u, "GetClassNameW", ctypes.c_int, w.HWND, w.LPWSTR, ctypes.c_int),
            (u, "ShowWindow", w.BOOL, w.HWND, ctypes.c_int),
            (u, "IsWindowVisible", w.BOOL, w.HWND),
            (u, "IsIconic", w.BOOL, w.HWND),
            (u, "GetAsyncKeyState", ctypes.c_short, ctypes.c_int),
            (u, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, *[ctypes.c_int] * 4,
             w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID),
            (u, "DestroyWindow", w.BOOL, w.HWND),
            (u, "OpenClipboard", w.BOOL, w.HWND),
            (u, "GetClipboardData", w.HANDLE, w.UINT),
            (u, "SetClipboardData", w.HANDLE, w.UINT, w.HANDLE),
            (k, "GlobalAlloc", w.HGLOBAL, w.UINT, ctypes.c_size_t),
            (k, "GlobalLock", w.LPVOID, w.HGLOBAL),
            (k, "GlobalUnlock", w.BOOL, w.HGLOBAL),
        ):
            getattr(lib, name).restype, getattr(lib, name).argtypes = result, args
        self.hands = win.WindowsExecutor()

    def windows(self) -> list[Window]:
        """What is open, front to back, without the desktop and the taskbar."""
        found: list[Window] = []

        def visit(handle: int, _: int) -> bool:
            if not self._u.IsWindowVisible(handle):
                return True
            hidden, r = w.DWORD(), w.RECT()
            self._dwm.DwmGetWindowAttribute(w.HWND(handle), 14, ctypes.byref(hidden), 4)  # DWMWA_CLOAKED
            name = ctypes.create_unicode_buffer(64)
            self._u.GetClassNameW(handle, name, 64)
            if hidden.value or name.value in self._SHELL:
                return True
            if self._dwm.DwmGetWindowAttribute(w.HWND(handle), 9, ctypes.byref(r), 16):  # without its invisible border
                self._u.GetWindowRect(handle, ctypes.byref(r))
            if r.right <= r.left or r.bottom <= r.top:
                return True
            pid = w.DWORD()
            self._u.GetWindowThreadProcessId(handle, ctypes.byref(pid))
            style, extra = self._u.GetWindowLongW(handle, -16), self._u.GetWindowLongW(handle, -20)
            parent = self._u.GetWindow(handle, 4) or 0
            bare = style & 0x80000000 and style & 0x00C00000 != 0x00C00000  # WS_POPUP without WS_CAPTION
            popup = name.value == "#32768" or bool(extra & 0x08000080) or bool(bare and parent)
            tip = extra & 0x20 or name.value.startswith("tooltips")  # clicks go through it
            menu = name.value == "#32768" or bool(popup and parent and not tip)
            found.append(Window(handle, pid.value, parent, (r.left, r.top, r.right, r.bottom), popup, menu,
                                bool(self._u.IsIconic(handle))))
            return True

        self._u.EnumWindows(self._visit_type(visit), 0)
        return found

    def everything(self) -> set[int]:
        """Also what `windows` leaves out: a program in the notification area hides its window, and it is not new once that shows."""
        found: set[int] = set()
        self._u.EnumWindows(self._visit_type(lambda handle, _: found.add(handle) or True), 0)
        return found

    def foreground(self) -> int:
        return self._u.GetForegroundWindow() or 0

    def panel(self) -> bool:
        """Whether the Start menu, the search or the like is in front: Windows lists none of them, and lets no window before them."""
        return self.foreground() not in self.everything() | {0}

    def close_panel(self) -> None:
        for _ in range(3):  # in the search, the first Esc only clears the text
            if not self.panel():
                return
            self.hands._send_inputs([self.hands._vk_input(0x1B), self.hands._vk_input(0x1B, up=True)])
            time.sleep(0.3)

    def at(self, x: int, y: int) -> int:
        return self._u.GetAncestor(self._u.WindowFromPoint(w.POINT(x, y)), 2) or 0  # GA_ROOT

    def front(self, handle: int) -> None:
        if self._u.IsIconic(handle):
            self._u.ShowWindow(handle, 9)  # SW_RESTORE
        until = time.monotonic() + 2.0
        while self.foreground() != handle:
            # Windows refuses this from a background program unless it has just made some input: an empty mouse move
            self.hands._send_inputs([self.hands._mouse_input(win.MOUSEEVENTF_MOVE)])
            self._u.SetForegroundWindow(handle)
            time.sleep(0.005)
            if time.monotonic() > until:
                name, pid = ctypes.create_unicode_buffer(64), w.DWORD()
                self._u.GetClassNameW(self.foreground(), name, 64)
                self._u.GetWindowThreadProcessId(self.foreground(), ctypes.byref(pid))
                raise RuntimeError(f"your window could not be brought to the front, where {name.value!r} of process {pid.value} is")

    def maximize(self, handle: int) -> None:
        if self._u.GetWindowLongW(handle, -16) & 0x00010000:  # WS_MAXIMIZEBOX
            self._u.ShowWindow(handle, 3)

    def release_input(self, *, mouse: bool) -> None:
        """Let go of what is still held down, by an agent or by the user leaving the window that shows this session."""
        stuck = [vk for vk in (0x10, 0x11, 0x12, 0x5B, 0x5C) if self._u.GetAsyncKeyState(vk) & 0x8000]
        self.hands._send_inputs([self.hands._vk_input(vk, up=True) for vk in stuck])
        if mouse:
            self.hands._send_inputs([self.hands._mouse_input(win.MOUSEEVENTF_LEFTUP)])

    def copies(self) -> int:
        """Changes with every copy."""
        return self._u.GetClipboardSequenceNumber()

    @contextlib.contextmanager
    def _clipboard(self) -> Any:
        owner = self._u.CreateWindowExW(0, "STATIC", None, 0, 0, 0, 0, 0, w.HWND(-3), None, None, None)  # HWND_MESSAGE
        try:
            for _ in range(20):
                if self._u.OpenClipboard(owner):
                    break
                time.sleep(0.01)
            else:
                raise OSError("the clipboard is in use")
            try:
                yield
            finally:
                self._u.CloseClipboard()
        finally:
            self._u.DestroyWindow(owner)

    def copied(self) -> str | None:
        with self._clipboard():
            data = self._u.GetClipboardData(13)  # CF_UNICODETEXT
            if not data:
                return None
            try:
                return ctypes.wstring_at(self._k.GlobalLock(data))
            finally:
                self._k.GlobalUnlock(data)

    def copy(self, text: str | None) -> None:
        with self._clipboard():
            self._u.EmptyClipboard()
            if text is not None:
                raw = text.encode("utf-16-le") + b"\0\0"
                data = self._k.GlobalAlloc(2, len(raw))  # GMEM_MOVEABLE
                ctypes.memmove(self._k.GlobalLock(data), raw, len(raw))
                self._k.GlobalUnlock(data)
                self._u.SetClipboardData(13, data)

    def picture(self, *, max_edge: int, jpeg_quality: int, edit: Any, hide_secrets: bool) -> ScreenFrame:
        return win.capture_windows_screen(max_edge=max_edge, jpeg_quality=jpeg_quality, edit=edit, hide_secrets=hide_secrets)

    def bounds(self) -> tuple[int, int, int, int]:
        return win.get_windows_primary_bounds()


class Hands(win.WindowsExecutor):
    """Opens web pages in a browser of the agents' own: the user's is open in their session, and a profile serves only one."""

    async def _open_url(self, raw_url: str) -> None:
        url = raw_url.strip()
        if url and "://" not in url and not url.startswith("about:"):
            url = "https://" + url
        if not url.lower().startswith(("http://", "https://", "file://", "about:")):
            return await super()._open_url(raw_url)
        subprocess.Popen([
            _browser(), f"--user-data-dir={_default_user_data_dir() / 'agent-browser'}", "--no-first-run",
            "--no-default-browser-check", "--hide-crash-restore-bubble",
            # A page keeps loading while the others' windows cover it
            "--disable-features=CalculateNativeWinOcclusion", "--new-window", url,
        ])

    async def _open_app(self, raw_name: str) -> None:
        if raw_name.strip().strip("\"'").lower() in _BROWSERS:
            return await self._open_url("about:blank")
        await super()._open_app(raw_name)


def _browser() -> str:
    import winreg

    for exe in ("chrome.exe", "msedge.exe"):
        for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            with contextlib.suppress(OSError):
                path = winreg.QueryValue(root, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}")
                if os.path.isfile(path):
                    return path
    raise RuntimeError("neither Chrome nor Edge is installed")


class Room:
    """Whose turn it is, and whose window is whose."""

    def __init__(self, desk: Any, hands: Any) -> None:
        self.desk, self.hands = desk, hands
        self._owner: dict[int, str | None] = {x.handle: None for x in desk.windows()}  # None = nobody's
        self._pid: dict[int, int] = {}
        self._gone: set[str] = set()
        self._last: str | None = None  # whose turn it was
        self._free = asyncio.Condition()
        self._busy = False
        self._whose: str | None = None  # turn it is, while `_busy`
        # The agent that left a menu open or a button held down goes first until then
        self._keeper: str | None = None
        self._keep_until = self._keep_end = 0.0
        self._holds_button = False
        self._menus_before: set[int] = set()
        self._copied: dict[str | None, str | None] = {}
        self._copies = desk.copies()
        self._typed: dict[int, str] = {}  # window -> what was typed there and not sent yet
        self._ears: dict[str, Any] = {}
        self.tell: Callable[[dict[str, Any]], None] = lambda _piece: None  # gives the brain what was heard, from any thread

    @contextlib.asynccontextmanager
    async def turn(self, agent: str | None) -> AsyncIterator[None]:
        async with self._free:
            while self._busy or self._kept_from(agent):
                wait_s = None if self._busy else self._keep_until - time.monotonic()
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(wait_s):
                        await self._free.wait()
            self._busy, self._whose = True, agent
        try:
            if agent in self._gone:
                raise RuntimeError("this agent has been stopped")
            await asyncio.to_thread(self._step_up, agent)
            yield
        finally:
            async with self._free:
                self._busy = False
                self._free.notify_all()

    def _kept_from(self, agent: str | None) -> bool:
        return self._keeper not in (None, agent) and time.monotonic() < self._keep_until

    def _step_up(self, agent: str | None) -> None:
        self._claim(self._last)  # what has come up since the last turn
        if self._keeper != agent:
            self.hands.stop_following()
            self.desk.release_input(mouse=self._holds_button)
            self._holds_button, self._keeper = False, None
            self._menus_before = self._menus(agent)
        copies = self.desk.copies()
        if copies != self._copies:
            # shortcut: text only, a copied picture or file is lost once another agent has a turn. Keep all formats if it matters
            self._copied[self._last] = self.desk.copied()
        if self._copied.get(agent) != self._copied.get(self._last):
            self.desk.copy(self._copied.get(agent))
        self._copies = self.desk.copies()
        before, self._last = self._last, agent
        if agent is not None and self.desk.panel():
            if before == agent:
                return  # it has opened this itself, and goes on in it
            self.desk.close_panel()
        if agent is not None and self._owner.get(self.desk.foreground()) != agent:
            mine = next((x for x in self.desk.windows() if self._owner.get(x.handle) == agent and not x.popup), None)
            if mine is not None:
                self.desk.front(mine.handle)
                time.sleep(0.1)  # until it is drawn

    def _step_back(self, agent: str, verb: str) -> None:
        """At the end of a turn: take note of new windows, and keep the turn while a menu or a button waits for more."""
        self._claim(agent, opening=verb in ("open_app", "open_url"))
        front = self.desk.foreground()
        if verb != "look" and self._free_window(front):
            self._owner[front] = agent
            self._pid.update((x.handle, x.pid) for x in self.desk.windows() if x.handle == front)
        self._holds_button = verb == "mouse_down" or self.hands.follows or (self._holds_button and verb not in ("mouse_up", "follow"))
        now = time.monotonic()
        if not (self._holds_button or self._menus(agent) - self._menus_before or self.desk.panel()):
            self._keeper = None
            return
        if self._keeper != agent:
            self._keeper, self._keep_end = agent, now + _KEEP_MAX_S
        self._keep_until = min(now + _KEEP_S, self._keep_end)

    def _free_window(self, handle: int) -> bool:
        """Whether it is nobody's until now, so that whoever uses it has it."""
        return handle in self._owner and self._owner[handle] is None

    def _foreign(self, agent: str, handle: int) -> bool:
        return self._owner.get(handle) not in (None, agent)

    def _menus(self, agent: str | None) -> set[int]:
        return {x.handle for x in self.desk.windows() if x.menu and self._owner.get(x.handle) == agent}

    def _claim(self, agent: str | None, *, opening: bool = False) -> None:
        """Give every new window to the agent it comes from."""
        there = self.desk.windows()
        handles = {x.handle for x in there}
        self._owner = {h: a for h, a in self._owner.items() if h in handles}
        self._pid = {h: p for h, p in self._pid.items() if h in handles}
        for x in there:
            if x.handle in self._owner:
                continue
            users = {self._owner[h] for h, pid in self._pid.items() if pid == x.pid} - {None}
            if x.parent in self._owner:
                who = self._owner[x.parent]
            elif opening or agent in users or len(users) != 1:
                who = agent
            else:
                who = users.pop()
            self._owner[x.handle] = who
            self._pid[x.handle] = x.pid
            if who is not None and not x.popup and not x.parent:
                self.desk.maximize(x.handle)

    def _hit(self, cmd: ActionCommand, frame: ScreenFrame | None) -> set[int]:
        """The windows that `cmd` is for."""
        spots = [(cmd.args[x], cmd.args[y]) for x, y in (("x", "y"), ("x1", "y1"), ("x2", "y2"), ("cx", "cy")) if x in cmd.args]
        spots += [p[:2] for p in cmd.args.get("points", [])]
        if spots:
            bounds, space = self.desk.bounds(), self.hands.coord_space
            return {self.desk.at(*win.map_windows_coords(x, y, frame=frame, primary_bounds=bounds, coord_space=space))
                    for x, y in spots}
        return {self.desk.foreground()} if cmd.verb in ("type", "press", "hotkey", "rhythm") else set()

    def _refusal(self, agent: str, cmd: ActionCommand, frame: ScreenFrame | None) -> str | None:
        """Why `cmd` would hit somebody else's window. None = it would not."""
        return _NOT_YOURS if any(self._foreign(agent, h) for h in self._hit(cmd, frame)) else None

    def _risk(self, cmd: ActionCommand, frame: ScreenFrame | None, job: str) -> risky.Risk | None:
        if not risky.matters(cmd):
            return None
        points = [win.map_windows_coords(x, y, frame=frame, primary_bounds=self.desk.bounds(), coord_space=self.hands.coord_space)
                  for x, y in risky.spots(cmd)]
        return risky.look(cmd, points, self._typed, goal=job)

    async def act(self, agent: str, cmd: ActionCommand, frame: ScreenFrame | None, job: str | None = None) -> str | None:
        """Do it. Returns what went wrong, None = nothing. `job`: given if nothing may be sent, paid or deleted without the user's yes."""
        if cmd.verb == "follow" and not cmd.args:  # the button must come up at once. It is not this agent's if somebody else has the screen
            if self._keeper not in (None, agent) or self._busy and self._whose != agent:
                return None
            await asyncio.to_thread(self.hands.stop_following)
        async with self.turn(agent):
            if refusal := await asyncio.to_thread(self._refusal, agent, cmd, frame):
                return refusal
            if cmd.verb == "follow":  # what it has found may have moved since
                self.hands.may_press = lambda at: _NOT_YOURS if self._foreign(agent, self.desk.at(*at)) else (
                    risky.NEEDS_YES if job is not None and risky.look(cmd, [at], self._typed, goal=job) else None)
            if job is not None and await asyncio.to_thread(self._risk, cmd, frame, job):
                return risky.NEEDS_YES
            known, front = {x.handle for x in self.desk.windows()}, self.desk.foreground()
            done = await self.hands.execute(cmd, frame)
            error = done.error if not done.ok else None
            if job is not None and done.ok:
                await asyncio.to_thread(risky.note, cmd, None, self._typed)
            if cmd.verb in ("open_app", "open_url") and error is None:
                error = await self._wait_for_window(agent, known, front)
            else:
                await asyncio.sleep(0.06)  # for a menu to open
            await asyncio.to_thread(self._step_back, agent, cmd.verb)
            return error

    async def _wait_for_window(self, agent: str, known: set[int], front: int) -> str | None:
        began = time.monotonic()
        while time.monotonic() - began < _OPEN_S:
            await asyncio.sleep(0.1)
            if any(not x.popup and x.handle not in known for x in self.desk.windows()):
                await asyncio.sleep(0.4)
                return None
            now = self.desk.foreground()
            if now != front and time.monotonic() - began > 1.5:  # it was open already and has come to the front
                if self._owner.get(now) in (None, agent):
                    return None
                return "it opens only once and another agent is using it; do it with something else, or report that it is taken"
        return None

    async def look(self, agent: str, max_edge: int, jpeg_quality: int, hide_secrets: bool = True) -> ScreenFrame:
        async with self.turn(agent):
            frame = await asyncio.to_thread(
                self.desk.picture, max_edge=max_edge, jpeg_quality=jpeg_quality, edit=functools.partial(self._cover, agent),
                hide_secrets=hide_secrets)
            await asyncio.to_thread(self._step_back, agent, "look")
            return frame

    def _cover(self, agent: str, screen: Image.Image, bounds: tuple[int, int, int, int] | None = None) -> Image.Image:
        """Grey out what belongs to the other agents, in a picture of any size of the display with these bounds."""
        theirs = Image.new("L", screen.size, 0)
        draw = ImageDraw.Draw(theirs)
        x0, y0, width, height = bounds or self.desk.bounds()
        kx, ky = screen.width / width, screen.height / height
        for x in reversed(self.desk.windows()):  # from the back, so that what lies in front counts
            if not x.minimized:
                left, top, right, bottom = x.rect[0] - x0, x.rect[1] - y0, x.rect[2] - x0, x.rect[3] - y0
                draw.rectangle((round(left * kx), round(top * ky), round(right * kx) - 1, round(bottom * ky) - 1),
                               fill=255 if self._foreign(agent, x.handle) else 0)
        screen.paste(_GREY, (0, 0), theirs)
        return screen

    def listen(self, agent: str, hide_secrets: bool) -> None:
        """From now on `tell` what this session plays, and how the screen looks to `agent` meanwhile. That takes no turn."""
        # shortcut: an agent also hears the programs of the others. Listen to single processes if several ever need their sound at once
        if agent in self._gone or agent in self._ears:
            return
        from windows.played_sound import PlayedSound

        def tell(kind: str, at: float, data: bytes) -> None:
            self.tell({"played": kind, "agent": agent, "at": at, "data": base64.b64encode(data).decode("ascii")})

        self._ears[agent] = PlayedSound(
            functools.partial(tell, "sound"), lambda at, shot: tell("picture", at, shot.jpeg_bytes),
            lambda: self.desk.picture(max_edge=960, jpeg_quality=70, edit=functools.partial(self._cover, agent), hide_secrets=hide_secrets),
            closely=True)  # also in silence: a click or a `wait` is over early there because what comes up later is seen at once

    async def leave(self, agent: str) -> None:
        """The agent is done or stopped. Its windows stay open for the user and may be used by others."""
        self._gone.add(agent)
        if (ears := self._ears.pop(agent, None)) is not None:
            ears.close()
        if self._keeper == agent:
            self._keep_until = 0.0
        if self._busy and self._whose == agent:
            self.hands.let_go()  # of a game that it still plays
        async with self.turn(None):
            self._owner = {h: None if a == agent else a for h, a in self._owner.items()}
            self._copied.pop(agent, None)


async def answer(room: Room, msg: dict[str, Any]) -> dict[str, Any]:
    """One request of the brain's `AgentScreen.call`."""
    try:
        if msg["op"] == "act":
            frame = ScreenFrame(base64.b64decode(msg.get("seen", "")), msg["width"], msg["height"]) if msg["width"] else None
            room.hands.coord_space = msg["coord_space"]
            error = await room.act(msg["agent"], ActionCommand(msg["verb"], msg["args"], msg["raw"]), frame, msg.get("job"))
            return {"id": msg["id"], "ok": error is None, "error": error}
        if msg["op"] == "look":
            shot = await room.look(msg["agent"], msg["max_edge"], msg["jpeg_quality"], msg["hide_secrets"])
            return {"id": msg["id"], "ok": True, "jpeg": base64.b64encode(shot.jpeg_bytes).decode("ascii"),
                    "width": shot.width, "height": shot.height}
        if msg["op"] == "bash":
            done = await run_safe_bash(msg["command"], cwd=msg["cwd"], timeout_s=msg["timeout_s"])
            return {"id": msg["id"], "ok": True, "result": asdict(done)}
        if msg["op"] == "listen":
            room.listen(msg["agent"], msg["hide_secrets"])
            return {"id": msg["id"], "ok": True}
        if msg["op"] == "leave":
            await room.leave(msg["agent"])
            return {"id": msg["id"], "ok": True}
        raise ValueError(f"unknown request {msg['op']!r}")
    except Exception as exc:
        print(f"{msg.get('op')} failed: {exc!r}", flush=True)
        return {"id": msg.get("id"), "ok": False, "error": str(exc) or type(exc).__name__}


async def serve(url: str, room: Room) -> None:
    import websockets

    async with websockets.connect(url, max_size=None) as ws:
        print("connected", flush=True)
        loop, heard = asyncio.get_running_loop(), asyncio.Queue()
        room.tell = lambda piece: loop.call_soon_threadsafe(heard.put_nowait, piece)

        async def pass_on() -> None:
            while True:
                await ws.send(json.dumps(await heard.get()))

        tasks: set[asyncio.Task[None]] = {asyncio.create_task(pass_on())}

        async def handle(raw: str | bytes) -> None:
            await ws.send(json.dumps(await answer(room, json.loads(raw)), ensure_ascii=False))

        async for raw in ws:
            task = asyncio.create_task(handle(raw))
            tasks.add(task)
            task.add_done_callback(tasks.discard)


def _in_session(expected: int) -> bool:
    """Whether this really is the agents' session. Anywhere else it would take the user's mouse."""
    kernel32, mine = ctypes.windll.kernel32, w.DWORD()  # type: ignore[attr-defined]
    kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(mine))
    remote = ctypes.windll.user32.GetSystemMetrics(0x1000)  # type: ignore[attr-defined]  # SM_REMOTESESSION
    return bool(remote) and mine.value == expected != kernel32.WTSGetActiveConsoleSessionId()


def main(url: str, session: str) -> int:
    if not _in_session(int(session)):
        print(f"refused: this is not the agents' session {session}")
        return 3
    win.enable_windows_dpi_awareness()
    with contextlib.suppress(ImportError):  # installed without the app, whose folder that is: then it hears nothing
        from windows.played_sound import silence

        threading.Thread(target=silence, daemon=True).start()
    desk = Desk()
    desk.hands = Hands()
    asyncio.run(serve(url, Room(desk, desk.hands)))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
