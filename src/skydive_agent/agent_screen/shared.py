"""The user's own screen while several tasks run on it at once: whose turn it is at the mouse, and whose window is whose.

As on the helpers' screen (`worker.py`), the lead of each task acts for a few hundredths of a second in its own window, and
the seconds they all spend thinking overlap. But this screen is the user's: windows stay as large as they are, those the
user opens belong to nobody, and nobody takes the keyboard while the user is typing to MiniSkydive.
"""
from __future__ import annotations

import asyncio
import contextlib
import ctypes
import io
import math
import threading
import time
from ctypes import wintypes as w
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Awaitable, Callable

from PIL import Image

from ..actions import windows_executor as win
from ..types import ActionCommand, ActionResult, ScreenFrame
from .worker import _BROWSERS, _OPEN_S, Desk, Room

_TYPING_S = 3.0  # This long after the last key in MiniSkydive's own windows, the user is still typing there
_LOADING_S = 30.0  # Until a program has replaced its splash screen
_REDRAW_S = 0.3  # Until a moved window is where it belongs in the screenshots
_TAKEN = "that window belongs to another task that runs at the same time; work in your own, or open one with open_url or open_app"
_USERS = "that window is the user's and was open before your task; if your task needs it, bring it to the front with open_app"
_MOVED = "your window was moved or resized after this screenshot, so nothing was done; look at the new one and do it there"

_MANAGER = "manager"  # has the windows it has opened, until it gives them to a lead: no lead takes one for its own

Rect = tuple[int, int, int, int]
Do = Callable[[ActionCommand, ScreenFrame | None], Awaitable[ActionResult]]


class UsersDesk(Desk):
    def __init__(self) -> None:
        win.enable_windows_dpi_awareness()
        super().__init__()
        self._own: set[int] = set()  # the processes that show MiniSkydive's own windows
        for name, result, *args in (
            ("GetPropW", w.HANDLE, w.HWND, w.LPCWSTR),
            ("GetWindowTextW", ctypes.c_int, w.HWND, w.LPWSTR, ctypes.c_int),
            ("SetWindowPos", w.BOOL, w.HWND, w.HWND, *[ctypes.c_int] * 4, w.UINT),
            ("IsZoomed", w.BOOL, w.HWND),
            ("PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM),
            ("GetLastInputInfo", w.BOOL, ctypes.POINTER(w.DWORD * 2)),
        ):
            getattr(self._u, name).restype, getattr(self._u, name).argtypes = result, args

    def windows(self) -> list[Any]:
        there = super().windows()
        own = {x.handle for x in there if self._u.GetPropW(x.handle, win._OVERLAY_PROP)}
        self._own |= {x.pid for x in there if x.handle in own}
        return [x for x in there if x.handle not in own]

    def title(self, handle: int) -> str:
        text = ctypes.create_unicode_buffer(200)
        self._u.GetWindowTextW(handle, text, 200)
        return text.value

    def user_is_typing(self) -> bool:
        """Whether the user is writing to MiniSkydive right now. The AI types nothing meanwhile, so the last input is theirs."""
        pid = w.DWORD()
        self._u.GetWindowThreadProcessId(self.foreground(), ctypes.byref(pid))
        last = (w.DWORD * 2)(8, 0)
        if pid.value not in self._own or not self._u.GetLastInputInfo(ctypes.byref(last)):
            return False
        return (self._k.GetTickCount() - last[1]) % 2**32 < _TYPING_S * 1000

    def areas(self) -> list[Rect]:
        """The displays without their taskbars, the primary one first."""
        return [monitor.work for monitor in win.get_windows_monitors()]

    def _rects(self, handle: int) -> tuple[Rect, Rect]:
        """As Windows moves it, and as it is seen: without its invisible border."""
        whole, seen = w.RECT(), w.RECT()
        self._u.GetWindowRect(handle, ctypes.byref(whole))
        if self._dwm.DwmGetWindowAttribute(w.HWND(handle), 9, ctypes.byref(seen), 16):
            seen = whole
        return tuple((r.left, r.top, r.right, r.bottom) for r in (whole, seen))  # type: ignore[return-value]

    def place(self, handle: int, rect: Rect) -> Rect:
        """Returns where it has gone: a window may refuse to become that small."""
        self.front(handle)
        if self._u.IsZoomed(handle):
            self._u.ShowWindow(handle, 9)  # SW_RESTORE
        whole, seen = self._rects(handle)
        left, top, right, bottom = (at + a - b for at, a, b in zip(rect, whole, seen))
        if not self._u.SetWindowPos(handle, None, left, top, right - left, bottom - top, 0x0044):  # SWP_NOZORDER | SWP_SHOWWINDOW
            raise RuntimeError("Windows does not let this window be moved")
        return self._rects(handle)[1]

    def close(self, handle: int) -> None:
        self._u.PostMessageW(handle, 0x0010, 0, 0)  # WM_CLOSE, so that an app can still ask about unsaved work


class UsersRoom(Room):
    """With one task on it, the screen is used as if this were not here."""

    def __init__(self, desk: Any, coord_space: str) -> None:
        super().__init__(desk, SimpleNamespace(coord_space=coord_space))
        self.leads: set[str] = set()
        self.arranging = False  # the task manager opens and moves windows
        self._awaited = False  # a window it has opened is about to come up
        self._lock = threading.Lock()  # around `_owner`, for a lead that works without taking turns
        self._ids: dict[int, str] = {}  # what the task manager calls the windows
        self._count = 0
        self._slots: dict[int, Rect] = {}
        self._opened: dict[int, tuple[int, float]] = {}  # window -> its process, and when it was opened by the AI
        self._moved: dict[str, float] = {}  # when the window of a lead was last moved or given to it
        self._users = set(self._owner)  # the user's own, as long as no lead has them
        self._settled: set[str] = set()  # the leads that have had a window: they take none of the user's by a mere click
        self._was_shared = False

    @property
    def shared(self) -> bool:
        return len(self.leads) + self.arranging > 1

    def _claim(self, agent: str | None, *, opening: bool = False) -> None:
        with self._lock:
            replaced = self._sort_windows(agent, opening)
        for handle in replaced:
            with contextlib.suppress(RuntimeError):  # it stays where it opened
                self.desk.place(handle, self._slots[handle])

    def _leave(self, gone: Callable[[str], bool]) -> None:
        """What these had is the user's now."""
        left = {h for h, a in self._owner.items() if a is not None and gone(a)}
        self._users |= left
        self._owner = {h: None if h in left else a for h, a in self._owner.items()}

    def _free_window(self, handle: int) -> bool:
        return super()._free_window(handle) and handle not in self._users

    def _foreign(self, agent: str, handle: int) -> bool:
        owner = self._owner.get(handle)
        return owner != agent and (owner is not None or handle in self._users and agent in self._settled)

    def _use(self, agent: str) -> None:
        """This lead works alone. Should another task come, it is known where."""
        self._claim(agent)
        with self._lock:
            if self._owner.get(front := self.desk.foreground(), agent) is None:
                self._owner[front] = agent

    def _sort_windows(self, agent: str | None, opening: bool) -> list[int]:
        """Returns the new ones that have a place to go to."""
        self._leave(lambda a: a not in self.leads and not (a == _MANAGER and self.arranging))
        # Once several tasks run, what comes up may be a late result of what one of them has done, so it is free for them
        calm, self._was_shared = not (self.shared and self._was_shared), self.shared
        replaced = []
        there = self.desk.windows()
        handles = {x.handle for x in there}
        front = self.desk.foreground()
        for x in there:
            if x.handle in self._owner:
                continue
            real = not x.popup and not x.parent
            splash = next((h for h, (pid, at) in self._opened.items()
                           if real and h not in handles and pid == x.pid and time.monotonic() - at < _LOADING_S), None)
            if splash is not None:  # the window it was opened for has come up at last
                self._owner[x.handle] = self._owner.get(splash)
                for known in (self._ids, self._slots, self._opened):
                    if splash in known:
                        known[x.handle] = known.pop(splash)  # type: ignore[index]
            elif x.parent:
                self._owner[x.handle] = self._owner.get(x.parent)
            elif self._awaited and real and not opening:
                self._owner[x.handle] = _MANAGER
            else:
                self._owner[x.handle] = agent if opening or x.handle == front else None
                if real and opening:
                    self._opened[x.handle] = (x.pid, time.monotonic())
                    mine = next((s for h, s in self._slots.items() if agent and self._owner.get(h) == agent), None)
                    if mine is not None:
                        self._slots[x.handle] = mine
            if real and x.handle in self._slots:
                replaced.append(x.handle)
        now = time.monotonic()
        self._opened = {h: v for h, v in self._opened.items() if h in handles or now - v[1] < _LOADING_S}
        keep = handles | self._opened.keys()
        self._owner = {h: a for h, a in self._owner.items() if h in keep}
        self._ids = {h: i for h, i in self._ids.items() if h in keep}
        self._slots = {h: s for h, s in self._slots.items() if h in keep}
        if calm:
            self._users |= {h for h, a in self._owner.items() if a is None}
        self._users &= keep
        self._settled |= {a for a in self._owner.values() if a in self.leads}
        return replaced

    def _step_up(self, agent: str | None) -> None:
        if agent is not None and not self.shared and self._keeper in (None, agent):
            return
        self._claim(None)  # what has come up since the last turn
        if self._keeper != agent:
            if self._holds_button:
                self.desk.release_input(mouse=True)
            self._holds_button, self._keeper = False, None
            self._menus_before = self._menus(agent)
        if agent is not None and self._owner.get(self.desk.foreground()) != agent:
            mine = next((x for x in self.desk.windows() if self._owner.get(x.handle) == agent and not x.popup), None)
            if mine is not None:
                self.desk.front(mine.handle)
                time.sleep(0.1)  # until it is drawn

    def _refusal(self, agent: str, cmd: ActionCommand, frame: ScreenFrame | None) -> str | None:
        hit = self._hit(cmd, frame)
        if theirs := [h for h in hit if self._foreign(agent, h)]:
            return _TAKEN if any(self._owner.get(h) for h in theirs) else _USERS
        self._users -= hit  # it has no window yet, so this is the one its task is about
        stale = frame is not None and frame.ts <= self._moved.get(agent, -math.inf) + _REDRAW_S
        return _MOVED if stale and cmd.verb not in ("type", "press", "hotkey", "open_app", "open_url") else None

    async def _wait_for_window(self, agent: str | None, known: set[int], front: int) -> str | None:
        """Also until it has a title and stays: programs like Word show a picture first."""
        began, since, last = time.monotonic(), 0.0, set()
        while time.monotonic() - began < _OPEN_S:
            await asyncio.sleep(0.1)
            there = await asyncio.to_thread(self.desk.windows)
            new = {x.handle for x in there if not x.popup and not x.parent and x.handle not in known and self.desk.title(x.handle)}
            if new != last:
                last, since = new, time.monotonic()
            if new and time.monotonic() - since > 0.6:
                return None
            now = self.desk.foreground()
            if not new and now != front and now in known and time.monotonic() - began > 1.5:  # it was open already
                if self._owner.get(now) in (None, agent):
                    return None
                if agent is not None:  # the task manager waits without a turn, so this may be a lead at work in its own window
                    return "it opens only once, and another task is using it"
        return None

    async def use(self, agent: str, cmd: ActionCommand, frame: ScreenFrame | None, do: Do) -> ActionResult:
        """Have `do` carry out `cmd`, when it is this lead's turn."""
        while self.shared and self.desk.user_is_typing():
            await asyncio.sleep(0.3)
        try:
            async with self.turn(agent):
                if not self.shared:
                    done = await do(cmd, frame)
                    await asyncio.to_thread(self._use, agent)
                    return done
                if refusal := await asyncio.to_thread(self._refusal, agent, cmd, frame):
                    return ActionResult(command=cmd, ok=False, error=refusal)
                return await self._open_or_do(agent, cmd, frame, do)
        except RuntimeError as exc:  # its window does not come to the front
            return ActionResult(command=cmd, ok=False, error=str(exc))

    async def _open_or_do(self, agent: str | None, cmd: ActionCommand, frame: ScreenFrame | None, do: Do) -> ActionResult:
        known, front = {x.handle for x in await asyncio.to_thread(self.desk.windows)}, self.desk.foreground()
        done = await do(cmd, frame)
        if done.ok and cmd.verb in ("open_app", "open_url"):
            if error := await self._wait_for_window(agent, known, front):
                done = ActionResult(command=cmd, ok=False, error=error)
            elif (now := self.desk.foreground()) in known:
                self._users.discard(now)  # it was open already, and the task needs it
        else:
            await asyncio.sleep(0.06)  # for a menu to open
        await asyncio.to_thread(self._step_back, agent, cmd.verb)
        return done

    def view(self, agent: str, frame: ScreenFrame) -> ScreenFrame:
        """The screen as this lead sees it: what belongs to the other tasks is grey."""
        if not self.shared or not any(self._foreign(agent, x.handle) for x in self.desk.windows()):
            return frame
        with Image.open(io.BytesIO(frame.jpeg_bytes)) as picture:
            covered = self._cover(agent, picture.convert("RGB"), frame.bounds)
        out = io.BytesIO()
        covered.save(out, "JPEG", quality=65)
        return replace(frame, jpeg_bytes=out.getvalue())

    def front(self, agent: str) -> tuple[int, int, int, int] | None:
        """The monitor with the window that this lead has in front."""
        rect = next((x.rect for x in self.desk.windows()
                     if self._owner.get(x.handle) == agent and not (x.minimized or x.popup or x.parent)), None)
        return rect and win.windows_monitor_at((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2).bounds

    # What the task manager does with the windows

    def _name(self, handle: int) -> str:
        if handle not in self._ids:
            self._count += 1
            self._ids[handle] = f"w{self._count}"
        return self._ids[handle]

    def _find(self, name: str) -> int:
        for handle, known in self._ids.items():
            if known == name:
                return handle
        raise ValueError(f"there is no window {name}")

    @staticmethod
    def _percent(rect: Rect, area: Rect) -> list[int]:
        left, top, right, bottom = area
        wide, high = right - left, bottom - top
        return [round(100 * v) for v in (
            (rect[0] - left) / wide, (rect[1] - top) / high, (rect[2] - rect[0]) / wide, (rect[3] - rect[1]) / high)]

    def _where(self, rect: Rect) -> dict[str, Any]:
        """The place of a window on the display that shows most of it."""
        areas = self.desk.areas()

        def shown(area: Rect) -> int:
            wide, high = (min(rect[i + 2], area[i + 2]) - max(rect[i], area[i]) for i in (0, 1))
            return max(0, wide) * max(0, high)

        n = max(range(len(areas)), key=lambda i: shown(areas[i]))
        return {"place": self._percent(rect, areas[n]), **({"monitor": n + 1} if len(areas) > 1 else {})}

    async def windows(self) -> list[dict[str, Any]]:
        """Front to back, as the task manager is told of them."""
        async with self.turn(None):
            shown = []
            for x in await asyncio.to_thread(self.desk.windows):
                title = self.desk.title(x.handle)
                if x.popup or x.parent or not title:
                    continue
                shown.append({"window": self._name(x.handle), "title": title[:80], "lead": self._owner.get(x.handle),
                              **({"place": "minimized"} if x.minimized else self._where(x.rect))})
            return shown

    async def open(self, what: str, do: Do) -> str:
        """A web address or an app. Returns the name of its window."""
        verb = "open_url" if "://" in what else "open_app"
        async with self.turn(None):
            known, front = {x.handle for x in self.desk.windows()}, self.desk.foreground()
            self._awaited = True
            try:
                done = await do(ActionCommand(verb, {"text": what}, verb), None)
            except BaseException:
                self._awaited = False
                raise
        try:
            if not done.ok:
                raise ValueError(done.error or "it could not be opened")
            await self._wait_for_window(None, known, front)  # a program may take seconds, and the others go on meanwhile
        finally:
            self._awaited = False
        async with self.turn(None):
            new = next((x for x in self.desk.windows() if x.handle not in known and not x.popup and not x.parent), None)
            handle = new.handle if new is not None else self.desk.foreground()
            if new is not None:
                self._opened[handle] = (new.pid, time.monotonic())
            elif handle in (0, front) or self._owner.get(handle) is not None:
                raise ValueError("no new window has come up. If it was open already, use the window that is in the list")
            with self._lock:
                self._owner[handle] = _MANAGER
            return self._name(handle)

    async def place(self, name: str, percent: list[float], monitor: int = 1) -> list[int]:
        """`percent`: left, top, width and height, of the display without the taskbar. Returns what it has become."""
        x, y, wide, high = (min(100.0, max(0.0, float(v))) for v in percent)
        if wide < 5 or high < 5:
            raise ValueError("that is too small")
        areas = self.desk.areas()
        if not 1 <= monitor <= len(areas):
            raise ValueError(f"there is no monitor {monitor}, only {len(areas)}")
        left, top, right, bottom = areas[monitor - 1]
        kx, ky = (right - left) / 100, (bottom - top) / 100
        rect = (round(left + x * kx), round(top + y * ky), round(left + min(100, x + wide) * kx), round(top + min(100, y + high) * ky))
        async with self.turn(None):
            handle = self._find(name)
            now = await asyncio.to_thread(self.desk.place, handle, rect)
            self._slots[handle] = rect
            if (owner := self._owner.get(handle)) is not None:
                self._moved[owner] = time.time()
            await asyncio.sleep(_REDRAW_S)
            return self._percent(now, areas[monitor - 1])

    async def close(self, name: str) -> None:
        async with self.turn(None):
            handle = self._find(name)
            if handle not in self._opened:
                raise ValueError("it was not opened for a task, so only the user closes it")
            self.desk.close(handle)
            self._opened.pop(handle)  # or the next window of the same browser would pass for what this one has become

    async def give(self, name: str, agent: str) -> None:
        self.leads.add(agent)
        async with self.turn(None):
            with self._lock:
                self._owner[self._find(name)] = agent
                self._settled.add(agent)
            self._moved[agent] = time.time()  # it has not seen it as its own yet

    def release(self, agent: str) -> None:
        """Its task is over. The windows stay as they are."""
        self.leads.discard(agent)
        self._moved.pop(agent, None)
        self._settled.discard(agent)
        if self._keeper == agent:
            self._keep_until = 0.0
        with self._lock:
            self._leave(lambda a: a == agent)


async def open_page(cmd: ActionCommand, otherwise: Do) -> ActionResult:
    """Open a web page or a browser in a window of its own: a new tab would cover what another task does in that browser."""
    text = str(cmd.args.get("text", "")).strip()
    if cmd.verb == "open_app":
        url = "about:blank" if text.strip("\"'").lower() in _BROWSERS else ""
    else:
        url = text if "://" in text else "https://" + text
    if (url.startswith(("http://", "https://")) or url == "about:blank") and await asyncio.to_thread(win.open_in_new_window, url):
        return ActionResult(command=cmd)
    return await otherwise(cmd, None)
