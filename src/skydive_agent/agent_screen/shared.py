"""The user's own screen while several tasks run on it at once: whose turn it is at the mouse, and whose window is whose.

As on the helpers' screen (`worker.py`), the lead of each task acts for a few hundredths of a second in its own window, and
the seconds they all spend thinking overlap. But this screen is the user's: windows stay as large as they are, those the
user opens belong to nobody, and nobody takes the keyboard while the user is typing to MiniSkydive.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
import ctypes
import io
import math
import os
import threading
import time
from ctypes import wintypes as w
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Awaitable, Callable

from PIL import Image

from ..actions import windows_executor as win
from ..actions.parser import known_app
from ..types import ActionCommand, ActionResult, ScreenFrame
from .worker import _BROWSERS, _OPEN_S, Desk, Room

_TYPING_S = 3.0  # This long after the last key in MiniSkydive's own windows, the user is still typing there
_LOADING_S = 30.0  # Until a program has replaced its splash screen
_REDRAW_S = 0.3  # Until a moved window is where it belongs in the screenshots
_HELD_S = 2.0  # So long everybody waits for a window that is about to come up. Then the others go on
_DOUBT_S = 4.0  # So long a window that may be the user's own waits for one that is surely what was opened
_AGAIN_S = 1.5  # So long an app that is open already may take to show another window, before the one it has is brought up
_NEW_S = 1.5  # Until `Ctrl+N` has brought up a new document. The others wait, or it would be nobody's
_CLOSING_S = 2.0  # Until a window that closes without a question is gone
_WORK = 40  # So many characters typed into a browser are work that must not be lost, and not just a search. In any other app all are
_TAKEN = "that window belongs to another task that runs at the same time; work in your own, or open one with open_url or open_app"
_USERS = "that window is the user's and was open before your task; if your task needs it, bring it to the front with open_app"
_MOVED = "your window was moved or resized after this screenshot, so nothing was done; look at the new one and do it there"

_LEAVES = "this shortcut would leave your window, and other tasks share the screen; go on in your own, open_url and open_app bring you what you need"

_GONE = ("your window is not there any more, so nothing was done; look at the new screenshot, and go on in the window that has "
         "taken its place, or open what you need with open_url or open_app")

_MANAGER = "manager"  # has the windows it has opened, until it gives them to a lead: no lead takes one for its own

Rect = tuple[int, int, int, int]
Do = Callable[[ActionCommand, ScreenFrame | None], Awaitable[ActionResult]]
Came = Callable[[ActionCommand, int, bool, Any], None]  # a command has brought up this window, it was not there before, and the desk


@dataclass
class _Past:
    """What a window has been used for, which neither its title nor its owner tells once the task is over."""

    agent: str = ""
    pages: list[str] = field(default_factory=list)
    typed: int = 0


class UsersDesk(Desk):
    def __init__(self) -> None:
        win.enable_windows_dpi_awareness()
        super().__init__()
        self._programs: dict[int, str] = {}
        self._own: set[int] = set()  # the processes that show MiniSkydive's own windows
        for name, result, *args in (
            ("GetPropW", w.HANDLE, w.HWND, w.LPCWSTR),
            ("GetWindowTextW", ctypes.c_int, w.HWND, w.LPWSTR, ctypes.c_int),
            ("SetWindowPos", w.BOOL, w.HWND, w.HWND, *[ctypes.c_int] * 4, w.UINT),
            ("IsZoomed", w.BOOL, w.HWND),
            ("ShowWindowAsync", w.BOOL, w.HWND, ctypes.c_int),
            ("GetCursorPos", w.BOOL, ctypes.POINTER(w.POINT)),
            ("PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM),
            ("GetLastInputInfo", w.BOOL, ctypes.POINTER(w.DWORD * 2)),
        ):
            getattr(self._u, name).restype, getattr(self._u, name).argtypes = result, args
        for name, result, *args in (
            ("OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD),
            ("QueryFullProcessImageNameW", w.BOOL, w.HANDLE, w.DWORD, w.LPWSTR, ctypes.POINTER(w.DWORD)),
            ("CloseHandle", w.BOOL, w.HANDLE),
        ):
            getattr(self._k, name).restype, getattr(self._k, name).argtypes = result, args

    def program(self, pid: int) -> str:
        """Its file name in small letters, "" = Windows does not say."""
        name = self._programs.get(pid)
        if name is None:
            path, size = ctypes.create_unicode_buffer(1024), w.DWORD(1024)
            process = self._k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if process:
                self._k.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(size))
                self._k.CloseHandle(process)
            name = self._programs[pid] = os.path.basename(path.value).lower()
        return name

    def windows(self) -> list[Any]:
        there, known = super().windows(), self._programs
        self._programs = {x.pid: known[x.pid] for x in there if x.pid in known}  # Windows uses the numbers again
        own = {x.handle for x in there if self._u.GetPropW(x.handle, win._OVERLAY_PROP)}
        self._own |= {x.pid for x in there if x.handle in own}
        return [x for x in there if x.handle not in own]

    def everything(self) -> set[int]:
        """Also what `windows` leaves out: a program in the notification area hides its window, and it is not new once that shows."""
        found: set[int] = set()
        self._u.EnumWindows(self._visit_type(lambda handle, _: found.add(handle) or True), 0)
        return found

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

    def user_clicks(self) -> bool:
        """Whether a mouse button, Alt or the Windows key is down, or has been since the last call: they may go to another window."""
        return any([self._u.GetAsyncKeyState(key) & 0x8001 for key in (0x01, 0x02, 0x12, 0x5B, 0x5C)])

    def pointer(self) -> tuple[int, int]:
        at = w.POINT()
        self._u.GetCursorPos(ctypes.byref(at))
        return at.x, at.y

    def show(self, handle: int, how: str) -> bool:
        """"minimize" or "maximize" it. False = it does not, because it cannot or runs as administrator."""
        if how == "maximize" and not self._u.GetWindowLongW(handle, -16) & 0x00010000:  # WS_MAXIMIZEBOX
            return False
        command, is_so = (6, self._u.IsIconic) if how == "minimize" else (3, self._u.IsZoomed)
        self._u.ShowWindowAsync(handle, command)  # an app that hangs must not hold up MiniSkydive
        until = time.monotonic() + 1.0
        while not is_so(handle):
            if time.monotonic() > until:
                return False
            time.sleep(0.01)
        return True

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

    def put_back(self, handle: int, rect: Rect, maximized: bool) -> None:
        # shortcut: a maximized window forgets the size it had before that. Keep that too if anyone misses it
        self.place(handle, rect)
        if maximized:
            self.show(handle, "maximize")

    def maximized(self, handle: int) -> bool:
        return bool(self._u.IsZoomed(handle))

    def resizes(self, handle: int) -> bool:
        """Whether `place` can give it another size. Moving the window of an app that hangs would wait for it."""
        return bool(self._u.GetWindowLongW(handle, -16) & 0x00040000) and not self._u.IsHungAppWindow(w.HWND(handle))  # WS_THICKFRAME

    def close(self, handle: int) -> None:
        self._u.PostMessageW(handle, 0x0010, 0, 0)  # WM_CLOSE, so that an app can still ask about unsaved work


class Alone:
    """What a task that has the screen to itself has opened last, kept in front of the other windows.

    Windows leaves it behind the window the user is in, since MiniSkydive opens it from the background, and that window
    would get the keys. `UsersRoom` sees to it once several tasks run."""

    def __init__(self, desk: Any) -> None:
        self.desk = desk
        self._coming: asyncio.Future[ActionResult] | None = None
        self._window = 0  # 0 = the task has gone elsewhere since, or it is not known
        self._before: set[int] = set()  # the windows that were there already
        self._at = 0.0
        self.came: Came = lambda *_: None

    async def open(self, cmd: ActionCommand, do: Do) -> ActionResult:
        await self._arrived()  # or that would pass for what is opened now
        self._at = time.monotonic()
        self._coming = asyncio.ensure_future(self._open(cmd, do))
        # It goes on after that, and also if this step is stopped midway: it has been opened all the same
        done, _ = await asyncio.wait([self._coming], timeout=_HELD_S)
        return self._coming.result() if done else ActionResult(command=cmd)

    def leave(self) -> None:
        self._window = 0

    def give_up(self) -> None:
        """The user has stopped the task, so nothing of it may come up any more."""
        self.leave()
        if self._coming is not None:
            self._coming.cancel()

    async def before_typing(self, since: float) -> None:
        """Have the keys go to it, and to nothing that was there before it. RuntimeError: they would not.
        `since`: when the user began to ask. What was opened before was for something else, and this may be about the window they are in."""
        if self._at < since:
            return
        await self._arrived()
        if not self._window:
            return
        there = {x.handle for x in await asyncio.to_thread(self.desk.windows)}
        if self._window in there and self.desk.foreground() not in there - self._before:  # a dialog of its own may be in front
            await asyncio.to_thread(self.desk.front, self._window)

    async def _arrived(self) -> None:
        if self._coming is not None:
            await asyncio.wait([self._coming])

    async def _open(self, cmd: ActionCommand, do: Do) -> ActionResult:
        self.leave()
        self._before, front = {x.handle for x in await asyncio.to_thread(self.desk.windows)}, self.desk.foreground()
        known = await asyncio.to_thread(self.desk.everything)
        self.desk.user_clicks()  # those before this do not count
        done = await do(cmd, None)
        if done.ok and (window := await self._arrival(cmd, front)):
            self._window = window
            self.came(cmd, window, window not in known, self.desk)
            try:
                await asyncio.to_thread(self.desk.front, window)
            except RuntimeError as exc:
                return ActionResult(command=cmd, ok=False, error=f"it is open, but {exc}: click its button in the taskbar")
        return done

    async def _arrival(self, cmd: ActionCommand, front: int) -> int:
        """The window that `cmd` has opened or gone to, 0 = none that is known. `front`: what was in front."""
        began, page = time.monotonic(), cmd.verb == "open_url" and bool(_page(cmd))
        clicked = False
        while (waited := time.monotonic() - began) < _OPEN_S:
            there = [x for x in await asyncio.to_thread(self.desk.windows) if not x.popup and not x.parent and self.desk.title(x.handle)]
            new = [x.handle for x in there if x.handle not in self._before]
            named = [x.handle for x in there if (_is_browser(self.desk, x) if page else _is_named(self.desk, x.handle, x.pid, cmd))]
            now = self.desk.foreground()
            clicked |= self.desk.user_clicks()
            if window := next((h for h in named if h in new), now if now in new else 0):
                return window
            if named and (page or waited > _AGAIN_S):  # a page mostly comes as another tab
                return named[0]
            if waited > _AGAIN_S and (new or now != front and not clicked):  # else the user has gone there
                return new[0] if new else now
            await asyncio.sleep(0.05)
        return 0


class UsersRoom(Room):
    """With one task on it, the screen is used as if this were not here."""

    def __init__(self, desk: Any, coord_space: str) -> None:
        super().__init__(desk, SimpleNamespace(coord_space=coord_space))
        self.leads: set[str] = set()
        self.arranging = False  # the task manager opens and moves windows
        self._opens = asyncio.Lock()
        self._awaited: str | None = None  # who has opened something that is about to come up
        self._awaited_by = ActionCommand("noop", {}, "")  # ... and how
        self._launched: tuple[str, float, ActionCommand] = "", -math.inf, ActionCommand("noop", {}, "")  # ... and who did so without waiting for it
        self._clicked = False  # by the user, since something was opened
        self._unplaced: list[int] = []  # new windows that have a place to go to
        self._lock = threading.Lock()  # around `_owner`, for a lead that works without taking turns
        self._ids: dict[int, str] = {}  # what the task manager calls the windows
        self._count = 0
        self._slots: dict[int, Rect] = {}
        self._also: dict[str, int] = {}  # a second name of a window
        self._seen = dict.fromkeys(self._owner, -math.inf)  # since when they are there
        self._opened: dict[int, tuple[str | int, float]] = {}  # window -> its program, and when it was opened by the AI
        self._moved: dict[str, float] = {}  # when the window of a lead was last moved or given to it
        self._users = set(self._owner)  # the user's own, as long as no lead has them
        self._settled: set[str] = set()  # the leads that have had a window: they take none of the user's by a mere click
        self._lost: dict[str, float] = {}  # ... and have none any more, since when
        self._told: set[str] = set()  # ... and know it
        self._past: dict[int, _Past] = {}
        self._closing: set[int] = set()
        self.in_own_browser = False  # what is opened right now goes into the window that its lead has in front
        self.came: Came = lambda *_: None
        self._was_shared = False

    @property
    def shared(self) -> bool:
        return len(self.leads) + self.arranging > 1

    def _claim(self, agent: str | None, *, opening: bool = False) -> None:
        with self._lock:
            self._sort_windows(agent)
            unplaced, self._unplaced = [(h, self._slots[h]) for h in self._unplaced if h in self._slots], []
        for handle, slot in unplaced:
            with contextlib.suppress(RuntimeError):  # it stays where it opened
                self.desk.place(handle, slot)
                self._moved[self._owner.get(handle) or ""] = time.time()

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

    def _launch(self, agent: str, cmd: ActionCommand) -> None:
        self._launched = agent, time.monotonic(), cmd

    def _use(self, agent: str, cmd: ActionCommand) -> None:
        """This lead works alone. Should another task come, it is known where."""
        if cmd.verb in ("open_app", "open_url"):
            self._launch(agent, cmd)
        self._claim(agent)
        with self._lock:
            if self._owner.get(front := self.desk.foreground(), agent) is None:
                self._owner[front] = agent

    def _remember(self, agent: str, cmd: ActionCommand) -> None:
        """`cmd` has just been done in the window in front."""
        if self._owner.get(front := self.desk.foreground()) != agent:
            return
        self._lost.pop(agent, None)
        self._told.discard(agent)
        past = self._past.setdefault(front, _Past())
        past.agent = agent
        if cmd.verb == "open_url":
            past.pages = [*past.pages, str(cmd.args.get("text", ""))[:100]][-4:]
        elif cmd.verb == "type":
            past.typed += len(str(cmd.args.get("text", "")))

    def _sort_windows(self, agent: str | None) -> None:
        """Whose the new windows are. `agent`: who has just done something."""
        self._leave(lambda a: a not in self.leads and a != self._awaited and not (a == _MANAGER and self.arranging))
        # Once several tasks run, what comes up may be a late result of what one of them has done, so it is free for them
        calm, self._was_shared = not (self.shared and self._was_shared), self.shared
        starter, at, cmd = self._launched
        now = time.monotonic()
        late = starter in self.leads and now - at < _OPEN_S
        there = self.desk.windows()
        handles = {x.handle for x in there}
        front = self.desk.foreground()
        young = [h for h, (_, at) in self._opened.items() if h not in self._closing and now - at < _LOADING_S]
        for x in there:
            new = x.handle not in self._owner
            self._seen.setdefault(x.handle, now)
            real = not x.popup and not x.parent
            if not real or not (new or self._owner[x.handle] in (None, self._awaited)):
                alike = []
            else:  # programs like Word show a picture first, and it may still be there when their window comes up
                alike = [h for h in young if h != x.handle and self._seen[h] <= self._seen[x.handle] and self._opened[h][0] == self._program(x)]
            # A browser shows none: one of its windows was closed, and this one is new
            if alike and self._is_browser(x) and (not new or any(y.pid == x.pid and y.handle in self._owner and not y.popup and not y.parent for y in there)):
                alike = []
            if splash := next((h for h in alike if h not in handles), None):  # what it was opened for has come up at last
                self._owner[x.handle] = self._owner.get(splash)
                self._users.discard(x.handle)
                if x.handle in self._ids:
                    self._also[self._ids[x.handle]] = x.handle
                for known in (self._ids, self._slots, self._opened, self._past):
                    if splash in known:
                        known[x.handle] = known.pop(splash)  # type: ignore[index]
                young.remove(splash)
                if x.handle in self._slots:
                    self._unplaced.append(x.handle)
            elif not new:
                continue
            elif x.parent:
                self._owner[x.handle] = self._owner.get(x.parent)
            elif self._awaited and real:
                # Unless somebody else has just opened it from a window of theirs
                theirs = x.handle == front and agent in self._others(x) and not self._likely(x, self._awaited_by)
                self._owner[x.handle] = agent if theirs else self._awaited
            elif any(self._owner.get(h) not in (None, agent) for h in alike):  # nobody takes it until it is clear whose it is
                self._owner[x.handle] = None
                self._users.add(x.handle)
            else:
                likely = late and real and self._likely(x, cmd)
                self._owner[x.handle] = who = (agent or (starter if likely else None)) if x.handle == front else None
                if likely and who == starter:
                    self._opened[x.handle] = self._program(x), now
                    late, self._launched = False, ("", -math.inf, cmd)
        self._opened = {h: v for h, v in self._opened.items() if h in handles or now - v[1] < _LOADING_S}
        keep = handles | self._opened.keys()
        self._owner = {h: a for h, a in self._owner.items() if h in keep}
        self._ids = {h: i for h, i in self._ids.items() if h in keep}
        self._slots = {h: s for h, s in self._slots.items() if h in keep}
        self._past = {h: p for h, p in self._past.items() if h in keep}
        self._seen = {h: s for h, s in self._seen.items() if h in keep}
        if calm:
            self._users |= {h for h, a in self._owner.items() if a is None}
        self._users &= keep
        self._closing &= keep
        self._settled |= {a for a in self._owner.values() if a in self.leads}
        self._lost = {a: self._lost.get(a, now) for a in self._settled - {a for h, a in self._owner.items() if h in handles}}
        self._told &= self._lost.keys()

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
        # First of all, or a click where its own window was a moment ago is told that the window there is somebody else's
        if frame is not None and frame.ts <= self.seen_from(agent) and cmd.verb not in ("type", "press", "hotkey", "open_app", "open_url"):
            return _MOVED
        hit = self._hit(cmd, frame)
        if theirs := [h for h in hit if self._foreign(agent, h)]:
            return _TAKEN if any(self._owner.get(h) for h in theirs) else _USERS
        if agent in self._lost:  # or it would go on in whatever is in front now
            if agent not in self._told:
                self._told.add(agent)
                return _GONE
            if any(h in self._owner and abs(self._seen.get(h, 0) - self._lost[agent]) > _OPEN_S for h in hit):
                return _USERS  # and not what has taken the place of its own
        if cmd.verb in ("press", "hotkey") and self._leaves(cmd):
            return _LEAVES
        self._users -= hit  # it has no window yet, so this is the one its task is about
        return None

    def _leaves(self, cmd: ActionCommand) -> bool:
        """Whether these keys open or bring up another window than the one in front."""
        keys = _keys(cmd)
        if keys & {0x5B, 0x5C} or 0x12 in keys and keys & {0x09, 0x1B} or {0x11, 0x1B} <= keys:  # Windows, Alt+Tab, Alt+Esc, Ctrl+Esc
            return True
        front = self.desk.foreground()
        return {0x11, 0x4E} <= keys and any(x.handle == front and self._is_browser(x) for x in self.desk.windows())  # Ctrl+N

    def owner(self, handle: int) -> str | None:
        """Who has this window, None = nobody."""
        return self._owner.get(handle)

    def seen_from(self, agent: str) -> float:
        """Only screenshots after this time show its window where it is now."""
        return self._moved.get(agent, -math.inf) + _REDRAW_S

    def _is_browser(self, x: Any) -> bool:
        return _is_browser(self.desk, x)

    def _program(self, x: Any) -> str | int:
        return self.desk.program(x.pid) or x.pid

    def _others(self, x: Any) -> set[str]:
        """Who else is at work in the program that this new window belongs to."""
        return {a for y in self.desk.windows() if y.pid == x.pid and (a := self._owner.get(y.handle)) not in (None, self._awaited)}  # type: ignore[misc]

    def _likely(self, x: Any, cmd: ActionCommand) -> bool:
        """Whether this new window is what `cmd` has opened, and not what the user, another lead or a messenger shows meanwhile."""
        return self._is_browser(x) if _page(cmd) else self._is_named(x.handle, x.pid, cmd)

    def _is_named(self, handle: int, pid: int, cmd: ActionCommand) -> bool:
        return _is_named(self.desk, handle, pid, cmd)

    def _browser_of(self, agent: str | None, cmd: ActionCommand) -> int | None:
        """The window this lead has already for the page or the browser that it wants to open."""
        if agent is None or not _page(cmd):
            return None
        return next((x.handle for x in self.desk.windows() if self._owner.get(x.handle) == agent and self._is_browser(x)), None)

    def _covered(self, there: list[Any]) -> dict[int, int]:
        """The windows of which less than half can be seen, each with the one that covers most of it."""
        covered = {}
        shown = [x for x in there if not x.minimized and not x.popup]
        for n, x in enumerate(shown):
            left, top, right, bottom = x.rect
            over: list[int] = []
            for i in range(96):  # 12 by 8 points of it
                at_x, at_y = left + (right - left) * (i % 12 + 0.5) / 12, top + (bottom - top) * (i // 12 + 0.5) / 8
                over += [next((y.handle for y in shown[:n] if y.rect[0] <= at_x < y.rect[2] and y.rect[1] <= at_y < y.rect[3]), 0)]
            if over.count(0) < 48:
                covered[x.handle] = max({h for h in over if h}, key=over.count)
        return covered

    async def uncover(self, agent: str) -> None:
        """Before this lead looks: have its window come out from under that of another task, or it sees nothing but grey.
        What the user has put over it stays there."""
        def hidden() -> bool:
            there = self.desk.windows()
            mine = next((x.handle for x in there if self._owner.get(x.handle) == agent and not x.popup and not x.minimized), 0)
            over = self._covered(there).get(mine, 0)
            return self._owner.get(over) != agent and (self._owner.get(over) is not None or over in self._opened)

        if self.shared and not self.desk.user_is_typing() and await asyncio.to_thread(hidden):
            with contextlib.suppress(RuntimeError):  # it does not come to the front
                async with self.turn(agent):
                    await asyncio.sleep(_REDRAW_S)

    def covered_leads(self, agents: set[str]) -> list[tuple[str, str]]:
        """The windows of these that cannot be seen, each with the one in front of it, by their names. What the user has put there may stay."""
        there = self.desk.windows()
        return [(self._name(h), self._name(over)) for h, over in self._covered(there).items() if self._owner.get(h) in agents
                and (self._owner.get(over) is not None or over in self._opened or over in self._slots)]

    async def use(self, agent: str, cmd: ActionCommand, frame: ScreenFrame | None, do: Do) -> ActionResult:
        """Have `do` carry out `cmd`, when it is this lead's turn."""
        await self._user_has_typed()
        try:
            if self.shared and cmd.verb in ("open_app", "open_url"):
                done, _ = await self._open(agent, cmd, frame, do)
                return done
            async with self.turn(agent):
                if not self.shared:
                    done = await do(cmd, frame)
                    await asyncio.to_thread(self._use, agent, cmd)
                elif refusal := await asyncio.to_thread(self._refusal, agent, cmd, frame):
                    return ActionResult(command=cmd, ok=False, error=refusal)
                else:
                    known, until = {x.handle for x in self.desk.windows()}, time.monotonic() + _NEW_S
                    done = await do(cmd, frame)
                    await asyncio.sleep(0.06)  # for a menu to open
                    # shortcut: a window that a click brings up later than that is nobody's until its lead uses it
                    while {0x11, 0x4E} <= _keys(cmd) and self.desk.foreground() in known and time.monotonic() < until:
                        await asyncio.sleep(0.05)
                    await asyncio.to_thread(self._step_back, agent, cmd.verb)
                if done.ok:
                    await asyncio.to_thread(self._remember, agent, cmd)
                return done
        except RuntimeError as exc:  # its window does not come to the front
            return ActionResult(command=cmd, ok=False, error=str(exc))

    async def _user_has_typed(self) -> None:
        while self.shared and self.desk.user_is_typing():
            await asyncio.sleep(0.3)

    async def _open(self, agent: str, cmd: ActionCommand, frame: ScreenFrame | None, do: Do) -> tuple[ActionResult, int]:
        """Returns the window as well that has come up for `agent`, 0 = none has."""
        turn = functools.partial(self.turn, None if agent == _MANAGER else agent)
        async with self._opens:  # one after another, or it is not known what has come up for whom
            known: dict[int, int] | None = None
            came: list[int] = []
            handle = 0
            try:
                async with turn():
                    if agent != _MANAGER and (own := await asyncio.to_thread(self._browser_of, agent, cmd)):
                        self.came(cmd, own, False, self.desk)
                        return await self._open_in_own(own, agent, cmd, frame, do), own
                    known, front = {x.handle: x.pid for x in await asyncio.to_thread(self.desk.windows)}, self.desk.foreground()
                    everything = await asyncio.to_thread(self.desk.everything)
                    self._awaited, self._awaited_by = agent, cmd
                    self.desk.user_clicks()  # those before this do not count
                    self._clicked = False
                    done = await do(cmd, frame)
                    if not done.ok:
                        return done, 0
                    if agent != _MANAGER:
                        handle, error = await self._arrival(agent, cmd, known, came, front, held=True)
                        if error:
                            return ActionResult(command=cmd, ok=False, error=error), 0
                if not handle:  # a program may take seconds, and the others go on meanwhile
                    handle, _ = await self._arrival(agent, cmd, known, came, front, held=False)
            finally:  # also if it is stopped: what has come up by then is the task's, and may be closed
                if known is not None:
                    self._take(agent, known, handle or next(iter(came), 0))
            if handle:
                self.came(cmd, handle, handle not in everything, self.desk)
            else:
                self._launch(agent, cmd)  # perhaps it is only late
            await self._user_has_typed()  # they may have begun while it came up
            async with turn():
                if agent != _MANAGER:
                    if handle:  # another window of its own may be in front
                        await asyncio.to_thread(self.desk.front, handle)
                    await asyncio.to_thread(self._step_back, agent, "look")
                    await asyncio.to_thread(self._remember, agent, cmd)
            return done, handle

    async def _open_in_own(self, browser: int, agent: str, cmd: ActionCommand, frame: ScreenFrame | None, do: Do) -> ActionResult:
        """Nothing new comes up, only another page in the window that this lead has."""
        await asyncio.to_thread(self.desk.front, browser)
        title = self.desk.title(browser)
        self.in_own_browser = True
        try:
            done = await do(cmd, frame)
        finally:
            self.in_own_browser = False
        for _ in range(30 if done.ok and cmd.verb == "open_url" else 0):  # or it would land in the window of the next one
            await asyncio.sleep(0.1)
            if self.desk.title(browser) != title:
                break
        await asyncio.to_thread(self._step_back, agent, "look")
        if done.ok:
            await asyncio.to_thread(self._remember, agent, cmd)
        return done

    async def _arrival(
        self, agent: str, cmd: ActionCommand, known: dict[int, int], came: list[int], front: int, *, held: bool,
    ) -> tuple[int, str | None]:
        """The first window that has come up, once it has a title and stays: programs like Word show a picture first.
        `front`: what was in front. `held`: `agent` has the turn, so another window there was open already and has been brought up."""
        began, since, last = time.monotonic(), 0.0, None
        while time.monotonic() - began < (_HELD_S if held else _OPEN_S):
            await asyncio.sleep(0.1)
            self._clicked |= self.desk.user_clicks()
            new = {x.handle: x for x in await asyncio.to_thread(self._awaited_windows, agent, known)}
            came[:] = sorted([h for h in came if h in new] + [h for h in new if h not in came],
                             key=lambda h: (not self._is_named(h, new[h].pid, cmd), not self._likely(new[h], cmd)))
            if came != last:
                last, since = [*came], time.monotonic()
            if came and time.monotonic() - since > (0.6 if self._likely(new[came[0]], cmd) else _DOUBT_S):
                return came[0], None
            now = self.desk.foreground()
            if came or now not in known or now == front or self._clicked or time.monotonic() - began < (1.5 if held else 3):
                continue
            # It was open already. By its name if a lead that works meanwhile may have gone to another window
            if (held or self._is_named(now, known[now], cmd)) and self._owner.get(now) in (None, agent):
                return now, None
            if held:
                return 0, "it opens only once, and another task is using it"
        now = self.desk.foreground()
        if held or came or now not in known or _page(cmd) or self._owner.get(now) not in (None, agent) or not self._is_named(now, known[now], cmd):
            return 0, None
        return now, None  # it was in front from the start, or the user has gone to it

    def _awaited_windows(self, agent: str, known: dict[int, int]) -> list[Any]:
        with self._lock:
            self._sort_windows(None)
            return [x for x in self.desk.windows() if not x.popup and not x.parent and x.handle not in known
                    and self._owner.get(x.handle) == agent and self.desk.title(x.handle)]

    def _hand_over(self, handles: set[int], agent: str) -> None:
        """With their dialogs: a question that a window asks is answered by whoever has the window."""
        handles = handles | {x.handle for x in self.desk.windows() if x.parent in handles}
        self._owner.update(dict.fromkeys(handles, agent))
        self._users -= handles

    def _take(self, agent: str, known: dict[int, int], handle: int) -> None:
        """`handle` has come up for `agent`, with what else a program shows that has just been started. The rest is not its own."""
        with self._lock:
            self._sort_windows(None)
            self._awaited = None
            there = [x for x in self.desk.windows() if not x.popup and not x.parent]
            if handle in known:  # it was open already, and the task needs it
                self._hand_over({handle}, agent)
            pid = next((x.pid for x in there if x.handle == handle), 0)
            slot = next((s for h, s in self._slots.items() if agent != _MANAGER and self._owner.get(h) == agent), None)
            for x in there:
                if x.handle in known or self._owner.get(x.handle) != agent:
                    continue
                if x.handle != handle and (x.pid != pid or pid in known.values()):
                    self._owner[x.handle] = None
                    continue
                self._opened[x.handle] = self._program(x), time.monotonic()
                if slot is not None:
                    self._slots[x.handle] = slot
                    self._unplaced.append(x.handle)

    def view(self, agent: str, frame: ScreenFrame) -> ScreenFrame:
        """The screen as this lead sees it: what belongs to the other tasks is grey."""
        if not self.shared or not any(self._foreign(agent, x.handle) for x in self.desk.windows()):
            return frame
        with Image.open(io.BytesIO(frame.jpeg_bytes)) as picture:
            covered = self._cover(agent, picture.convert("RGB"), frame.bounds)
        out = io.BytesIO()
        covered.save(out, "JPEG", quality=65)
        return replace(frame, jpeg_bytes=out.getvalue())

    def window(self, agent: str) -> Any | None:
        """The one that this lead has in front."""
        return next((x for x in self.desk.windows()
                     if self._owner.get(x.handle) == agent and not (x.minimized or x.popup or x.parent)), None)

    def front(self, agent: str) -> tuple[int, int, int, int] | None:
        """The monitor with the window that this lead has in front."""
        rect = (mine := self.window(agent)) and mine.rect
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
        if name in self._also:
            return self._also[name]
        raise ValueError(f"there is no window {name}")

    @staticmethod
    def _percent(rect: Rect, area: Rect) -> list[int]:
        left, top, right, bottom = area
        wide, high = right - left, bottom - top
        return [round(100 * v) for v in (
            (rect[0] - left) / wide, (rect[1] - top) / high, (rect[2] - rect[0]) / wide, (rect[3] - rect[1]) / high)]

    def _spot(self, rect: Rect) -> dict[str, Any]:
        """The place of a window on the display that shows most of it."""
        areas = self.desk.areas()

        def shown(area: Rect) -> int:
            wide, high = (min(rect[i + 2], area[i + 2]) - max(rect[i], area[i]) for i in (0, 1))
            return max(0, wide) * max(0, high)

        n = max(range(len(areas)), key=lambda i: shown(areas[i]))
        percent = self._percent(rect, areas[n])
        return {"place": percent, "where": _where(percent), **({"monitor": n + 1} if len(areas) > 1 else {})}

    async def windows(self) -> list[dict[str, Any]]:
        """Front to back, as the task manager is told of them."""
        if not (self._busy or self._kept_from(None)):  # else it need not wait, for a song to end for example: it only reads
            async with self.turn(None):
                pass  # what is new has its owner now
        shown = []
        there = await asyncio.to_thread(self.desk.windows)
        covered = await asyncio.to_thread(self._covered, there)
        with self._lock:
            for x in there:
                title = self.desk.title(x.handle)
                if x.popup or x.parent or not title:
                    continue
                past = self._past.get(x.handle, _Past())
                one = {"window": self._name(x.handle), "title": title[:80], "app": self.desk.program(x.pid),
                       "lead": self._owner.get(x.handle), "used by": past.agent,
                       **({"place": "minimized", "where": "nowhere to be seen"} if x.minimized else self._spot(x.rect)),
                       "you may close it": x.handle in self._opened}
                if x.handle in covered:
                    one["covered by"] = self._name(covered[x.handle])
                if past.pages:
                    one["pages opened in it"] = past.pages
                if self._holds_work(x.handle):
                    one["holds text typed for a task"] = True
                shown.append(one)
            return shown

    async def open(self, what: str, do: Do) -> str:
        """A web address or an app. Returns the name of its window."""
        verb = "open_url" if "://" in what else "open_app"
        await self._user_has_typed()
        done, handle = await self._open(_MANAGER, ActionCommand(verb, {"text": what}, verb), None, do)
        if not done.ok:
            raise ValueError(done.error or "it could not be opened")
        if not handle:
            raise ValueError("no new window has come up. If it was open already, use the window that is in the list")
        with self._lock:
            if verb == "open_url":
                self._past[handle] = _Past(pages=[what[:100]])
            return self._name(handle)

    async def place(self, name: str, percent: list[float], monitor: int = 1) -> str:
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
        await self._user_has_typed()
        async with self.turn(None):
            handle = self._find(name)
            before = next((x.rect for x in self.desk.windows() if x.handle == handle), None)
            now = await asyncio.to_thread(self.desk.place, handle, rect)
            self._slots[handle] = rect
            if (owner := self._owner.get(handle)) is not None and now != before:
                self._moved[owner] = time.time()
            await asyncio.sleep(_REDRAW_S)
            percent = self._percent(now, areas[monitor - 1])
            return f"{percent}, {_where(percent)}{f' of monitor {monitor}' if len(areas) > 1 else ''}"

    def _holds_work(self, handle: int) -> bool:
        browser = any(x.handle == handle and self._is_browser(x) for x in self.desk.windows())
        return self._past.get(handle, _Past()).typed >= (_WORK if browser else 1)

    async def close(self, name: str, *, sure: bool = False) -> None:
        """`sure`: also if work would be lost."""
        async with self.turn(None):
            handle = self._find(name)
            if handle not in self._opened:
                raise ValueError("it was not opened for a task, so only the user closes it")
            if self._holds_work(handle) and not sure:
                raise ValueError("text that was typed for a task is in it and would be lost, so nothing was closed. Say which window it is and "
                                 'what it holds, and ask the user with `say`. Only after their yes, close it with "sure": true')
            if handle not in self._closing or not self._question(handle):  # else it would ask once more, over the first question
                self.desk.close(handle)
            self._closing.add(handle)  # or the next window of the same program would pass for what this one has become
        until = time.monotonic() + _CLOSING_S
        while any(x.handle == handle for x in await asyncio.to_thread(self.desk.windows)):
            if time.monotonic() > until:
                asks = self._question(handle)
                raise ValueError(f'it is still open and asks "{asks[:80]}"' if asks else "it is still open, perhaps because it asks something")
            await asyncio.sleep(0.1)
        self._opened.pop(handle, None)

    def _question(self, handle: int) -> str:
        """The title of a dialog that belongs to this window."""
        return next((title for x in self.desk.windows() if x.parent == handle and (title := self.desk.title(x.handle))), "")

    async def give(self, name: str, agent: str) -> None:
        async with self.turn(None):
            handle = self._find(name)
            self.leads.add(agent)
            with self._lock:
                self._hand_over({handle}, agent)
                self._settled.add(agent)
                self._past.setdefault(handle, _Past()).agent = agent
            self._moved[agent] = time.time()  # it has not seen it as its own yet

    def join(self, agent: str) -> None:
        """Its task goes on: what it has worked in is its own again, if nobody else has it now."""
        with self._lock:
            if agent not in self.leads:
                mine = {h for h, past in self._past.items() if past.agent == agent and self._owner.get(h) is None}
                self._hand_over(mine, agent)
                if mine:
                    self._settled.add(agent)
            self.leads.add(agent)

    def release(self, agent: str) -> None:
        """Its task is over. The windows stay as they are."""
        self.leads.discard(agent)
        self._moved.pop(agent, None)
        self._settled.discard(agent)
        if self._keeper == agent:
            self._keep_until = 0.0
        with self._lock:
            self._leave(lambda a: a == agent)


def _is_browser(desk: Any, x: Any) -> bool:
    browser = os.path.basename(win.users_browser()).lower()
    return bool(browser) and not x.popup and not x.parent and desk.program(x.pid) == browser


def _is_named(desk: Any, handle: int, pid: int, cmd: ActionCommand) -> bool:
    """Whether this window is by its name the app that `cmd` opens. A web page may have the name of an app in its title."""
    name = str(cmd.args.get("text", "")).strip(" \"'").lower()
    if cmd.verb != "open_app" or not name:
        return False
    title, program = desk.title(handle).lower(), desk.program(pid).removesuffix(".exe")
    file = win.WINDOWS_APP_ALIASES.get(name, name).lower().removesuffix(".exe")
    return (
        title.endswith(name)
        or known_app(title, target="windows") == known_app(name, target="windows")  # "Calculator" is "계산기" here
        or bool(program) and any(n in program or program in n for n in (name, file))
    )


def _keys(cmd: ActionCommand) -> set[int | None]:
    """The virtual keys that `cmd` presses."""
    names = [str(k) for k in cmd.args.get("keys", [])] if cmd.verb in ("press", "hotkey") else []
    return {win.resolve_windows_vk(k, in_combo=len(names) > 1) for k in names}


def _where(place: list[int]) -> str:
    """In words, as the user would say it: a model that has to work it out from the numbers gets it wrong at times."""
    def side(start: int, size: int, first: str, last: str) -> str | None:
        """What can be seen of it. "" = from end to end, None = nothing."""
        start, end = max(0, start), min(100, start + size)
        if end - start < 5:
            return None
        middle = (start + end) / 2
        return "" if end - start >= 90 else first if middle < 40 else last if middle > 60 else "middle"

    across, down = side(place[0], place[2], "left", "right"), side(place[1], place[3], "upper", "lower")
    if across is None or down is None:
        return "not on this screen"
    if not across and not down:
        return "all over the screen"
    if {across, down} <= {"", "middle"}:
        return "in the middle"
    return "at the " + " ".join(v for v in (down, across or "part") if v and v != "middle")


def _page(cmd: ActionCommand) -> str:
    """The address of the web page that `cmd` opens, "" = it opens something else."""
    text = str(cmd.args.get("text", "")).strip()
    if cmd.verb == "open_app":
        return "about:blank" if text.strip("\"'").lower() in _BROWSERS else ""
    if cmd.verb != "open_url":
        return ""
    url = text if "://" in text else "https://" + text
    return url if url.startswith(("http://", "https://")) or win.is_page_file(url) else ""


async def open_page(cmd: ActionCommand, otherwise: Do, *, in_front: bool = False) -> ActionResult:
    """Open a web page or a browser in a window of its own: a new tab would cover what another task does in that browser.
    `in_front`: the window there belongs to this task already, so it gets the page."""
    if not (url := _page(cmd)):
        return await otherwise(cmd, None)
    if in_front and url == "about:blank":  # the browser it asks for is what it has
        return ActionResult(command=cmd)
    if await asyncio.to_thread(win.open_in_front_window if in_front else win.open_in_new_window, url):
        return ActionResult(command=cmd)
    return await otherwise(cmd, None)
