"""A hidden web browser for the helper agents: one Chrome or Edge without a window, and in it a space of its own for each.

A page gets its clicks and keys from the browser, not from the mouse and keyboard, so the helpers need not take turns
and the user notices nothing. It is started for the first page and closed when the last helper has left.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

from ..actions.parser import hold_ms
from ..actions.risky import spots
from ..actions.windows_executor import map_windows_coords, resolve_windows_vk
from ..types import ActionCommand, ScreenFrame

SIZE = (1280, 800)
_ANSWER_S = 20.0
_LOAD_S = 10.0  # Then it is looked at as it is
_REFUSALS = {403, 429, 503}
_MODIFIERS = {0x12: 1, 0x11: 2, 0x5B: 4, 0x10: 8}  # Alt, Ctrl, Meta, Shift
_KEYS = {
    0x08: "Backspace", 0x09: "Tab", 0x0D: "Enter", 0x1B: "Escape", 0x21: "PageUp", 0x22: "PageDown", 0x23: "End", 0x24: "Home",
    0x25: "ArrowLeft", 0x26: "ArrowUp", 0x27: "ArrowRight", 0x28: "ArrowDown", 0x2D: "Insert", 0x2E: "Delete",
    **{0x70 + n: f"F{n + 1}" for n in range(12)},
}
# A list that opens outside the page would not be in the picture, and printing would ask on the user's screen
_ON_EVERY_PAGE = """(() => {
  window.print = () => {};
  const sheet = new CSSStyleSheet();
  sheet.replaceSync('select:not([multiple], [size]), ::picker(select) { appearance: base-select !important; }');
  document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet];
})()"""
_SELECTED = """(() => {
  const e = document.activeElement;
  return e && typeof e.selectionStart === 'number' ? e.value.slice(e.selectionStart, e.selectionEnd) : String(getSelection());
})()"""

_PRESSED = """((x, y, enter) => {
  const on = x === null ? document.activeElement : document.elementFromPoint(x, y);
  const e = on?.closest('button, a, [role=button], [role=link], [role=menuitem], input[type=submit], input[type=button], input[type=image]')
    ?? (enter && on?.tagName === 'INPUT' ? on.form?.querySelector('[type=submit], button:not([type])') : null);
  return e && [e.getAttribute('aria-label') || e.innerText || e.value || e.title || e.alt || '', e.matches('a, [role=link]') ? 'link' : 'button',
    [...document.querySelectorAll('textarea, [contenteditable]')].some(t => (t.value || t.innerText || '').trim() !== '')];
})"""


class BrowserError(RuntimeError):
    """Something could not be done in the hidden browser."""


class SiteRefused(BrowserError):
    """The site does not let this browser in."""


def find_browser() -> str:
    import winreg

    for exe in ("chrome.exe", "msedge.exe"):
        for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            with contextlib.suppress(OSError):
                path = winreg.QueryValue(root, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}")
                if os.path.isfile(path):
                    return path
    raise BrowserError("neither Chrome nor Edge is installed")


class _Chrome:
    """The browser's process, spoken to through two pipes. So no other program can reach it, and it ends when the brain does."""

    def __init__(self, on_event: Callable[[str, dict[str, Any]], None]) -> None:
        import msvcrt

        self._on_event = on_event
        self._loop = asyncio.get_running_loop()
        self._ids = itertools.count(1)
        self._answers: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self.gone = False
        for old in Path(tempfile.gettempdir()).glob("miniskydive-web-*"):  # of a brain that was killed at work
            with contextlib.suppress(OSError):  # one still in use cannot be renamed
                shutil.rmtree(old.rename(old.with_name(old.name + ".old")), ignore_errors=True)
        self._profile = Path(tempfile.mkdtemp(prefix="miniskydive-web-"))
        # Edge would list every page in Alt+Tab, and leave the entry behind for good
        (self._profile / "Local State").write_text(
            '{"browser": {"enabled_labs_experiments": ["edge-window-tab-manager@2"]}}', encoding="utf-8")
        its_in, ours_out = os.pipe()
        ours_in, its_out = os.pipe()
        try:
            handles = [msvcrt.get_osfhandle(fd) for fd in (its_in, its_out)]
            for handle in handles:
                os.set_handle_inheritable(handle, True)
            self._process = subprocess.Popen(
                [
                    find_browser(), "--headless=new", "--remote-debugging-pipe",
                    f"--remote-debugging-io-pipes={handles[0]},{handles[1]}", f"--user-data-dir={self._profile}",
                    "--no-first-run", "--no-default-browser-check", "--mute-audio", "--disable-extensions", "--no-startup-window",
                    # If the app runs as administrator, Chrome would end and start itself anew without, and the pipes would be lost
                    "--do-not-de-elevate",
                ],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                startupinfo=subprocess.STARTUPINFO(lpAttributeList={"handle_list": handles}),
            )
        except BaseException:
            os.close(ours_out)
            os.close(ours_in)
            shutil.rmtree(self._profile, ignore_errors=True)
            raise
        finally:
            os.close(its_in)
            os.close(its_out)
        self._out = os.fdopen(ours_out, "wb")
        self._writer = ThreadPoolExecutor(1)  # one after another, and never in the way of the brain
        threading.Thread(target=self._listen, args=(ours_in,), name="hidden-browser", daemon=True).start()

    def _listen(self, pipe: int) -> None:
        with contextlib.suppress(RuntimeError):  # The brain's loop has ended
            with os.fdopen(pipe, "rb", buffering=0) as source:
                rest = b""
                while chunk := source.read(1 << 20):
                    *messages, rest = (rest + chunk).split(b"\0")
                    for message in messages:
                        self._loop.call_soon_threadsafe(self._take, json.loads(message))
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._process.wait(2)
            self._loop.call_soon_threadsafe(self._lost)

    def _take(self, message: dict[str, Any]) -> None:
        if "id" not in message:
            self._on_event(message.get("sessionId", ""), message)
            return
        answer = self._answers.pop(message["id"], None)
        if answer is not None and not answer.done():
            if "error" in message:
                answer.set_exception(BrowserError(message["error"].get("message", "unknown error")))
            else:
                answer.set_result(message["result"])

    def _lost(self) -> None:
        self.gone = True
        print(f"[HIDDEN BROWSER] has closed, exit code {self._process.returncode}", flush=True)
        for answer in self._answers.values():
            if not answer.done():
                answer.set_exception(BrowserError("the hidden browser has closed"))
        self._answers.clear()

    async def call(self, method: str, page: str = "", **params: Any) -> dict[str, Any]:
        if self.gone:
            raise BrowserError("the hidden browser has closed")
        number = next(self._ids)
        answer = self._answers[number] = self._loop.create_future()
        request = {"id": number, "method": method, "params": params, **({"sessionId": page} if page else {})}

        def send() -> None:
            self._out.write(json.dumps(request).encode("utf-8") + b"\0")
            self._out.flush()

        try:
            await self._loop.run_in_executor(self._writer, send)
            return await asyncio.wait_for(answer, _ANSWER_S)
        except TimeoutError:
            raise BrowserError("the page does not answer") from None
        except OSError as exc:
            raise BrowserError("the hidden browser has closed") from exc
        finally:
            self._answers.pop(number, None)

    async def close(self) -> None:
        with contextlib.suppress(BrowserError):
            await self.call("Browser.close")
        await asyncio.to_thread(self._clean_up)

    def _clean_up(self) -> None:
        self._writer.shutdown()
        with contextlib.suppress(OSError):
            self._out.close()  # Chrome ends by itself without it
        try:
            self._process.wait(5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(5)
        for _ in range(20):  # its last helpers may hold a file for a moment longer
            shutil.rmtree(self._profile, ignore_errors=True)
            if not self._profile.exists():
                return
            time.sleep(0.1)


class _Tab:
    def __init__(self, target: str) -> None:
        self.target = target
        self.loading = False


class _Space:
    """One helper's part of the browser. The page opened last is the one it sees."""

    def __init__(self, context: str, folder: Path) -> None:
        self.context, self.folder = context, folder
        self.tabs: dict[str, _Tab] = {}  # by the id under which the browser talks about it
        self.opened = asyncio.Event()
        self.notes: list[str] = []
        self.copied = ""


class HiddenBrowser:
    def __init__(self) -> None:
        self._chrome: _Chrome | None = None
        self._changing = asyncio.Lock()
        self._spaces: dict[str, _Space] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def available(self) -> bool:
        return sys.platform == "win32"  # shortcut: the others need their own way to find a browser and hand it the pipes

    @property
    def running(self) -> bool:
        return self._chrome is not None

    async def _space(self, agent: str, folder: Path) -> _Space:
        async with self._changing:
            if self._chrome is not None and self._chrome.gone:
                await self._chrome.close()
                self._chrome = None
                self._spaces.clear()
            if agent not in self._spaces:
                if self._chrome is None:
                    self._chrome = _Chrome(self._heard)
                    await self._chrome.call(
                        "Target.setAutoAttach", autoAttach=True, waitForDebuggerOnStart=True, flatten=True,
                        filter=[{"type": "page"}])
                context = (await self._chrome.call("Target.createBrowserContext"))["browserContextId"]
                self._spaces[agent] = _Space(context, folder)
                await self._chrome.call(
                    "Browser.setDownloadBehavior", behavior="allow", browserContextId=context, downloadPath=str(folder),
                    eventsEnabled=True)
            return self._spaces[agent]

    async def _call(self, method: str, page: str = "", **params: Any) -> dict[str, Any]:
        if self._chrome is None:
            raise BrowserError("no page is open")
        return await self._chrome.call(method, page, **params)

    async def _page(self, space: _Space) -> str:
        if not space.tabs:  # none yet, or the last one has closed itself
            space.opened.clear()
            await self._call("Target.createTarget", url="about:blank", browserContextId=space.context)
            try:
                await asyncio.wait_for(space.opened.wait(), _ANSWER_S)
            except TimeoutError:
                raise BrowserError("the hidden browser opens no page") from None
        return next(reversed(space.tabs))

    def _heard(self, page: str, event: dict[str, Any]) -> None:
        method, said = event["method"], event.get("params", {})
        if method == "Target.attachedToTarget":
            space = next((s for s in self._spaces.values() if s.context == said["targetInfo"].get("browserContextId")), None)
            if space is not None:
                self._start(self._set_up(space, said["sessionId"], said["targetInfo"]["targetId"]))
            return
        if method == "Target.detachedFromTarget":
            for space in self._spaces.values():
                space.tabs.pop(said["sessionId"], None)
            return
        if method == "Browser.downloadWillBegin":
            space = next((s for s in self._spaces.values() if any(t.target == said["frameId"] for t in s.tabs.values())), None)
            if space is not None:
                space.notes.append(f"`{said['suggestedFilename']}` is being downloaded to {space.folder}")
            return
        space = next((s for s in self._spaces.values() if page in s.tabs), None)
        if space is None:
            return
        tab = space.tabs[page]
        if method in ("Page.frameStartedLoading", "Page.frameStoppedLoading") and said["frameId"] == tab.target:
            tab.loading = method == "Page.frameStartedLoading"
        elif method == "Page.javascriptDialogOpening":
            # shortcut: a question is always declined, as nobody can answer it. Ask the helper if jobs come to need it
            asks = said["type"] in ("confirm", "prompt")
            if said["type"] != "beforeunload":
                space.notes.append(f"the page {'asked (and was told no)' if asks else 'said'}: {said['message'][:300]!r}")
            self._start(self._call("Page.handleJavaScriptDialog", page, accept=not asks))
        elif method == "Page.fileChooserOpened":
            space.notes.append("no file can be handed to a page here")

    def _start(self, work: Awaitable[Any]) -> None:
        async def quietly() -> None:
            with contextlib.suppress(BrowserError):  # The page is gone already
                await work

        task = asyncio.create_task(quietly())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _set_up(self, space: _Space, page: str, target: str) -> None:
        # A new page waits for the last of these before it loads, and some of the others are only answered then
        await asyncio.gather(
            self._call("Page.enable", page),
            self._call("Page.addScriptToEvaluateOnNewDocument", page, source=_ON_EVERY_PAGE),
            self._call("Page.setInterceptFileChooserDialog", page, enabled=True),
            self._call("Emulation.setDeviceMetricsOverride", page, width=SIZE[0], height=SIZE[1], deviceScaleFactor=1, mobile=False),
            self._call("Emulation.setFocusEmulationEnabled", page, enabled=True),
            self._call("Runtime.runIfWaitingForDebugger", page),
        )
        tab = space.tabs[page] = _Tab(target)
        space.opened.set()
        tab.loading = await self._value(page, "document.readyState") != "complete"

    async def _loaded(self, tab: _Tab, limit_s: float) -> None:
        until = time.monotonic() + limit_s
        while tab.loading and time.monotonic() < until:
            await asyncio.sleep(0.05)

    async def _value(self, page: str, expression: str) -> Any:
        return (await self._call("Runtime.evaluate", page, expression=expression, returnByValue=True))["result"].get("value")

    @staticmethod
    async def _said(space: _Space) -> str | None:
        await asyncio.sleep(0.05)  # what comes at once
        notes, space.notes = space.notes, []
        return "; ".join(notes) or None

    async def open(self, agent: str, url: str, folder: Path) -> str | None:
        """Open a web page for `agent`. Its downloads go to `folder`. Returns what there is to know about it."""
        space = await self._space(agent, folder)
        page = await self._page(space)
        tab = space.tabs[page]
        tab.loading = True
        went = await self._call("Page.navigate", page, url=url)
        if went.get("isDownload") or went.get("errorText") == "net::ERR_ABORTED":  # not a page: a file to download
            tab.loading = False
            return await self._said(space)
        if went.get("errorText"):
            await self._loaded(tab, 2)  # the browser's own page about it
            raise BrowserError(f"the page did not open: {went['errorText']}")
        if "loaderId" not in went:  # only another place on the same page
            tab.loading = False
        await self._loaded(tab, _LOAD_S)
        status = await self._value(page, "performance.getEntriesByType('navigation')[0]?.responseStatus")
        if status in _REFUSALS:
            raise SiteRefused(f"this site does not let the hidden browser in (HTTP {status})")
        return await self._said(space)

    async def look(self, agent: str, max_edge: int, jpeg_quality: int) -> tuple[ScreenFrame, str]:
        """The page as a picture, and its address, which the picture does not show."""
        space = self._spaces.get(agent)
        if space is None:
            raise BrowserError("no page is open")
        page = await self._page(space)
        await self._loaded(space.tabs[page], _LOAD_S / 3)
        for last in (False, True):
            try:
                shot = await self._call("Page.captureScreenshot", page, format="jpeg", quality=jpeg_quality)
                break
            except BrowserError:  # just between two pages
                if last:
                    raise
                await asyncio.sleep(0.5)
        data, (width, height) = base64.b64decode(shot["data"]), SIZE
        if max(SIZE) > max_edge:
            small = Image.open(io.BytesIO(data))
            small.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            (width, height), out = small.size, io.BytesIO()
            small.save(out, "JPEG", quality=jpeg_quality)
            data = out.getvalue()
        visited = await self._call("Page.getNavigationHistory", page)
        return ScreenFrame(data, width, height), visited["entries"][visited["currentIndex"]]["url"]

    async def pressed(self, agent: str, cmd: ActionCommand, frame: ScreenFrame | None, coord_space: str) -> tuple[str, str, bool] | None:
        """The button or link that `cmd` would press: its name, "button" or "link", and whether text waits on its page.

        shortcut: not one inside a frame or a shadow root, where `Accessibility.getPartialAXTree` would have to be asked."""
        space = self._spaces.get(agent)
        if space is None:
            return None
        x, y = next((map_windows_coords(*spot, frame=frame, primary_bounds=(0, 0, *SIZE), coord_space=coord_space) for spot in spots(cmd)), (None, None))
        enter = cmd.verb == "type" or bool({"enter", "return"} & {str(k).lower() for k in cmd.args.get("keys", [])})
        return await self._value(await self._page(space), f"{_PRESSED}({json.dumps(x)}, {json.dumps(y)}, {json.dumps(enter)})")

    async def act(self, agent: str, cmd: ActionCommand, frame: ScreenFrame | None, coord_space: str) -> str | None:
        """Returns what there is to know about it that the picture does not show."""
        space = self._spaces.get(agent)
        if space is None:
            raise BrowserError("no page is open")
        await self._do(space, await self._page(space), cmd, frame, coord_space)
        return await self._said(space)

    async def _do(self, space: _Space, page: str, cmd: ActionCommand, frame: ScreenFrame | None, coord_space: str) -> None:
        verb, args = cmd.verb.lower(), cmd.args

        def at(x: str = "x", y: str = "y") -> dict[str, int]:
            px, py = map_windows_coords(args[x], args[y], frame=frame, primary_bounds=(0, 0, *SIZE), coord_space=coord_space)
            return {"x": px, "y": py}

        async def mouse(kind: str, where: dict[str, int], button: str = "left", **more: Any) -> None:
            await self._call("Input.dispatchMouseEvent", page, type=kind, button=button, **where, **more)

        if verb == "move":
            await mouse("mouseMoved", at(), "none")
        elif verb in ("click", "right_click", "double_click"):
            button = "right" if verb == "right_click" else str(args.get("button", "left")).lower()
            await mouse("mouseMoved", at(), "none")
            for count in (1, 2) if verb == "double_click" else (1,):
                await mouse("mousePressed", at(), button, clickCount=count)
                await mouse("mouseReleased", at(), button, clickCount=count)
        elif verb in ("mouse_down", "mouse_up"):
            await mouse("mouseMoved", at(), "none" if verb == "mouse_down" else "left")
            await mouse("mousePressed" if verb == "mouse_down" else "mouseReleased", at(), clickCount=1)
        elif verb == "drag":
            start, end = at("x1", "y1"), at("x2", "y2")
            await mouse("mouseMoved", start, "none")
            await mouse("mousePressed", start, clickCount=1)
            for n in range(1, 15):
                await mouse("mouseMoved", {k: round(start[k] + (end[k] - start[k]) * n / 14) for k in start}, buttons=1)
            await asyncio.sleep(hold_ms(args) / 1000.0)
            await mouse("mouseReleased", end, clickCount=1)
        elif verb == "scroll":
            await mouse("mouseWheel", at(), "none", deltaX=int(args.get("dx", 0)), deltaY=int(args.get("dy", 0)))
            await asyncio.sleep(0.2)  # it glides
        elif verb == "type":
            for n, line in enumerate(str(args.get("text", "")).replace("\r\n", "\n").split("\n")):
                if n:
                    await self._press(space, page, ["enter"])
                if line:
                    await self._call("Input.insertText", page, text=line)
        elif verb in ("press", "hotkey"):
            await self._press(space, page, [str(k).strip().lower() for k in args.get("keys", []) if str(k).strip()])
        else:
            raise BrowserError(f"`{verb}` does not work in the hidden browser")

    async def _press(self, space: _Space, page: str, keys: list[str]) -> None:
        codes = [resolve_windows_vk(k, in_combo=len(keys) > 1) for k in keys]
        held = sum({_MODIFIERS[c] for c in codes if c in _MODIFIERS})
        rest = [(k, c) for k, c in zip(keys, codes) if c not in _MODIFIERS]
        if not rest:
            raise BrowserError(f"`{'+'.join(keys)}` does nothing in the hidden browser")
        name, code = rest[-1]
        # What the browser's own window would do, had it one. Copied text stays with the helper, away from the user's clipboard.
        if held == 2 and name in ("c", "x", "insert"):
            space.copied = str(await self._value(page, _SELECTED) or "")
            if name != "x":
                return
            held, name, code = 0, "delete", 0x2E
        elif (held, name) in ((2, "v"), (8, "insert")):
            await self._call("Input.insertText", page, text=space.copied)
            return
        elif held == 1 and code in (0x25, 0x27):
            visited = await self._call("Page.getNavigationHistory", page)
            there = visited["currentIndex"] + (1 if code == 0x27 else -1)
            if not 0 <= there < len(visited["entries"]):
                raise BrowserError("there is no page to go back or forward to")
            space.tabs[page].loading = True
            await self._call("Page.navigateToHistoryEntry", page, entryId=visited["entries"][there]["id"])
            return
        elif name == "f5" or (held & 2 and name == "r"):
            space.tabs[page].loading = True
            await self._call("Page.reload", page)
            return
        elif held == 2 and name == "w":
            await self._call("Target.closeTarget", targetId=space.tabs[page].target)
            space.tabs.pop(page, None)
            return
        elif held & 2 and name in ("l", "t", "n", "f", "p", "s", "tab"):
            raise BrowserError("the hidden browser shows only the page, without an address bar, tabs or menus. Use `open_url`")
        elif code is None and not held:
            await self._call("Input.insertText", page, text=name)
            return
        text = {0x0D: "\r", 0x20: " "}.get(code or 0) or ("" if len(name) > 1 else name.upper() if held == 8 else name)
        event: dict[str, Any] = {
            "modifiers": held,
            "key": _KEYS.get(code or 0) or text or name,
            "code": _KEYS.get(code or 0) or ("Space" if code == 0x20 else f"Key{name.upper()}" if name.isalpha() else f"Digit{name}" if name.isdigit() else ""),
            "windowsVirtualKeyCode": code or 0,
        }
        await self._call("Input.dispatchKeyEvent", page, type="keyDown", **event, **({"text": text} if text and not held & 7 else {}))
        await self._call("Input.dispatchKeyEvent", page, type="keyUp", **event)

    async def leave(self, agent: str) -> None:
        async with self._changing:
            space = self._spaces.pop(agent, None)
            if self._chrome is None:
                return
            if self._spaces:
                if space is not None:
                    with contextlib.suppress(BrowserError):
                        await self._chrome.call("Target.disposeBrowserContext", browserContextId=space.context)
            else:  # also if it was stopped while the browser was starting for it
                chrome, self._chrome = self._chrome, None
                await chrome.close()

    async def aclose(self) -> None:
        for agent in list(self._spaces) or [""]:
            await self.leave(agent)
