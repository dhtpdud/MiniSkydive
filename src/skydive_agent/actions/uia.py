"""What Windows itself knows about the controls on the screen: names, places, which fields are secret (UI Automation).

Plain COM through ctypes. The numbers of the methods are their places in the vtables of UIAutomationClient.h.
Nothing here raises, moves the focus or looks at MiniSkydive's own windows. An app that does not answer costs a caller its
budget at most, and those after it nothing.
"""
from __future__ import annotations

import contextlib
import ctypes
import re
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from ctypes import wintypes
from dataclasses import dataclass
from functools import reduce
from typing import Any, TypeVar

from . import windows_executor as win

_T = TypeVar("_T")


@dataclass(frozen=True)
class Control:
    """`bounds`: x, y, width, height in pixels of the desktop. `state`: "", "checked", "selected", "expanded".
    `password`: what is in it is nobody's business, a card number too. `value` is empty then.
    """

    id: str
    kind: str
    name: str
    bounds: tuple[int, int, int, int]
    enabled: bool = True
    password: bool = False
    value: str = ""
    state: str = ""
    window: int = 0
    shown: bool = True  # False only from `typed`

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.bounds
        return x + w // 2, y + h // 2


@dataclass(frozen=True)
class Window:
    """An open window that is not minimized. `bounds` as those of a `Control`."""

    handle: int
    pid: int
    bounds: tuple[int, int, int, int]


_FIELD, _DOCUMENT = 50004, 50030
_KINDS = {
    50000: "button", 50002: "checkbox", 50003: "combobox", _FIELD: "field", 50005: "link", 50007: "listitem", 50011: "menuitem",
    50013: "radio", 50015: "slider", 50016: "spinner", 50019: "tab", 50024: "treeitem", 50029: "row", _DOCUMENT: "field",
    50031: "button", 50035: "header",
}
_RUNTIME_ID, _BOUNDS, _PID, _TYPE, _NAME, _ENABLED, _HELP, _PASSWORD, _OFFSCREEN = (
    30000, 30001, 30002, 30003, 30005, 30010, 30013, 30019, 30022)
_CAN_INVOKE, _VALUE, _READ_ONLY, _EXPANDED, _SELECTED, _TOGGLED = 30031, 30045, 30046, 30070, 30079, 30086
_READ = (_RUNTIME_ID, _BOUNDS, _PID, _TYPE, _NAME, _ENABLED, _HELP, _PASSWORD, _CAN_INVOKE, _VALUE, _READ_ONLY, _EXPANDED,
         _SELECTED, _TOGGLED, _OFFSCREEN)
_VT_I4, _VT_R8, _VT_BSTR, _VT_BOOL, _VT_ARRAY = 3, 5, 8, 11, 0x2000
_MOST = 2000  # controls of one window
_PTR = ctypes.c_void_p
_OUT = ctypes.POINTER(_PTR)
# Of fields that show what they hold, such as after "show password"
_SECRET_NAME = re.compile(
    r"(?<![a-z#])(?:card ?(?:number|num|no)|cc-?(?:number|num)|cvc2?|cvv2?|csc|(?:security|verification|one-?time) ?code|otp|pin"
    r"|password(?! (?:length|hint))|passcode|passphrase)(?![a-z]|\.[a-z])"  # `#password-reset`, `password.py`
    r"|카드 ?번호|비밀 ?번호(?! ?(?:찾기|검색|힌트|길이))|암호(?!화(?! ?키))|보안 ?코드|인증 ?(?:번호|코드)|(?:银行|信用)?卡号|密[码碼](?![学學])|[验驗][证證][码碼]|安全[码碼]", re.IGNORECASE)
_CARDS = [re.compile(rf"(?<![\w/=.-])[2-69]{shape}(?!\d)") for shape in (  # not in a web address. 0, 1, 7 and 8 begin no payment card
    r"\d{12,18}", r"\d{3}(?:[\s-]\d{4}){2}[\s-]\d{1,4}", r"\d{3}(?:[\s-]\d{4}){3}[\s-]\d{1,3}", r"\d{3}[\s-]\d{6}[\s-]\d{4,5}")]
# How cards of each length begin. The IMEI of a phone has 15 digits, and order numbers often begin with the year
_ISSUED = re.compile(r"[3-69]\d{15,18}|3[47]\d{13}|3[0689]\d{12}|2(?:2[02-9]|[3-6]\d|7[01])\d{13}|2720\d{12}")


class _Variant(ctypes.Structure):
    class _Value(ctypes.Union):
        _fields_ = [("number", ctypes.c_int32), ("flag", ctypes.c_int16), ("pointer", _PTR), ("size", _PTR * 2)]

    _fields_ = [("vt", ctypes.c_uint16), ("reserved", ctypes.c_uint16 * 3), ("value", _Value)]


def _card_number(text: str) -> bool:
    """Whether a payment card's number is in it: 14 to 19 digits that begin like one, the last of which fits the others (Luhn)."""
    def fits(number: str) -> bool:
        digits = [int(d) for d in reversed(number)]
        return bool(_ISSUED.fullmatch(number)) and sum(digits[::2] + [d * 2 - 9 * (d > 4) for d in digits[1::2]]) % 10 == 0

    return any(fits(re.sub(r"\D", "", found[0])) for shape in _CARDS for found in shape.finditer(text))


def _method(number: int, *args: Any) -> Callable[..., Any]:
    if sys.platform != "win32":
        return lambda *_: None
    return ctypes.WINFUNCTYPE(ctypes.HRESULT, *args)(number, f"uia_{number}")  # raises OSError for a failed call


_element_from_handle = _method(10, wintypes.HWND, _PTR, _OUT)
_element_from_point = _method(11, wintypes.POINT, _PTR, _OUT)
_focused_element = _method(12, _PTR, _OUT)
_control_walker = _method(14, _OUT)
_cache_request = _method(20, _OUT)
_condition = _method(23, ctypes.c_int, _Variant, _OUT)
_both = _method(25, _PTR, _PTR, _OUT)
_either = _method(28, _PTR, _PTR, _OUT)
_auto_set_focus = _method(59, wintypes.BOOL)
_connection_timeout = _method(61, wintypes.DWORD)
_transaction_timeout = _method(63, wintypes.DWORD)
_find_all = _method(8, ctypes.c_int, _PTR, _PTR, _OUT)
_updated = _method(9, _PTR, _OUT)
_property = _method(12, ctypes.c_int, ctypes.POINTER(_Variant))
_parent = _method(9, _PTR, _PTR, _OUT)
_length = _method(3, ctypes.POINTER(ctypes.c_int))
_element = _method(4, ctypes.c_int, _OUT)
_add_property = _method(3, ctypes.c_int)


class _Refs(list):
    """COM objects that are let go at the end of the block, on the thread that got them."""

    def get(self, method: Callable[..., Any], this: Any, *args: Any) -> Any:
        out = _PTR()
        method(this, *args, ctypes.byref(out))
        if out:
            self.append(out)
        return out if out else None

    def __enter__(self) -> _Refs:
        return self

    def __exit__(self, *_: Any) -> None:
        release = ctypes.WINFUNCTYPE(ctypes.c_ulong)(2, "Release")  # type: ignore[attr-defined]
        for ref in reversed(self):
            release(ref)


class _Reader:
    """Lives on the thread of `_pool`, whose COM apartment it needs."""

    def __init__(self) -> None:
        guid = ctypes.c_byte * 16
        clsid, iid = guid(), guid()
        ole = ctypes.OleDLL("ole32")  # type: ignore[attr-defined]
        ole.CLSIDFromString(ctypes.c_wchar_p("{e22ad333-b25f-460c-83d0-0581107395c9}"), ctypes.byref(clsid))  # CUIAutomation8
        ole.CLSIDFromString(ctypes.c_wchar_p("{34723aff-0c9d-49d0-9896-7ab52df8cd8a}"), ctypes.byref(iid))  # IUIAutomation2
        self.automation = _PTR()
        ole.CoCreateInstance(ctypes.byref(clsid), None, 1, ctypes.byref(iid), ctypes.byref(self.automation))
        _auto_set_focus(self.automation, False)
        _connection_timeout(self.automation, 1000)
        _transaction_timeout(self.automation, 2000)
        self.oleaut = ctypes.WinDLL("oleaut32")  # type: ignore[attr-defined]
        for f, args in (("SafeArrayGetUBound", (_PTR, ctypes.c_uint, _PTR)), ("SafeArrayAccessData", (_PTR, _PTR)),
                        ("SafeArrayUnaccessData", (_PTR,)), ("VariantClear", (_PTR,)), ("SysStringLen", (_PTR,))):
            getattr(self.oleaut, f).argtypes = args
        forever = _Refs()  # on purpose without `with`
        self.walker = forever.get(_control_walker, self.automation)
        self.cache = forever.get(_cache_request, self.automation)
        for prop in _READ:
            _add_property(self.cache, prop)

        def when(prop: int, vt: int, value: int) -> Any:
            wanted = _Variant(vt=vt)
            if vt == _VT_BOOL:
                wanted.value.flag = value
            else:
                wanted.value.number = value
            return forever.get(_condition, self.automation, prop, wanted)

        def any_of(conditions: list[Any]) -> Any:
            return reduce(lambda a, b: forever.get(_either, self.automation, a, b), conditions)

        shown = when(_OFFSCREEN, _VT_BOOL, 0)
        secret = when(_PASSWORD, _VT_BOOL, -1)
        usable = any_of([*(when(_TYPE, _VT_I4, kind) for kind in _KINDS), when(_CAN_INVOKE, _VT_BOOL, -1), secret])
        fields = any_of([when(_TYPE, _VT_I4, _FIELD), secret])
        self.usable = forever.get(_both, self.automation, shown, usable)
        self.fields = forever.get(_both, self.automation, shown, fields)
        self.typed = any_of([*(when(_TYPE, _VT_I4, kind) for kind in (50003, 50016, _DOCUMENT)), fields])

    def _get(self, element: Any, prop: int) -> Any:
        got = _Variant()
        _property(element, prop, ctypes.byref(got))
        try:
            if got.vt == _VT_I4:
                return got.value.number
            if got.vt == _VT_BOOL:
                return bool(got.value.flag)
            if got.vt == _VT_BSTR:
                text = got.value.pointer
                return ctypes.wstring_at(text, self.oleaut.SysStringLen(text)) if text else ""
            if got.vt in (_VT_ARRAY | _VT_I4, _VT_ARRAY | _VT_R8) and got.value.pointer:
                last, data = ctypes.c_long(), _PTR()
                self.oleaut.SafeArrayGetUBound(got.value.pointer, 1, ctypes.byref(last))
                if self.oleaut.SafeArrayAccessData(got.value.pointer, ctypes.byref(data)):
                    return None
                try:
                    item = ctypes.c_int32 if got.vt == _VT_ARRAY | _VT_I4 else ctypes.c_double
                    return tuple((item * (last.value + 1)).from_address(data.value))
                finally:
                    self.oleaut.SafeArrayUnaccessData(got.value.pointer)
            return None
        finally:
            self.oleaut.VariantClear(ctypes.byref(got))

    def _control(self, element: Any, window: int, *, any_kind: bool = False) -> Control | None:
        number, place = self._get(element, _TYPE), self._get(element, _BOUNDS) or ()
        kind = _KINDS.get(number) or ("item" if self._get(element, _CAN_INVOKE) else "")
        if number == _DOCUMENT and self._get(element, _READ_ONLY) is not False:
            kind = ""  # A web page, not something to type into
        secret = self._get(element, _PASSWORD) is True
        if secret:
            kind = "field"
        if not (kind or any_kind) or len(place) != 4 or not (0 < place[2] < 1e5 and 0 < place[3] < 1e5):
            return None
        state = ("checked" if self._get(element, _TOGGLED) == 1 else "selected" if self._get(element, _SELECTED) is True
                 else "expanded" if self._get(element, _EXPANDED) == 1 else "")
        name = " ".join((self._get(element, _NAME) or self._get(element, _HELP) or "").split())
        value = "" if secret or kind not in ("field", "combobox", "spinner") else self._get(element, _VALUE) or ""
        if value and (_SECRET_NAME.search(name) or _card_number(value)):
            secret, value = True, ""
        return Control(
            id=".".join(map(str, self._get(element, _RUNTIME_ID) or (window, number, name))), kind=kind or "text", name=name,
            bounds=tuple(round(n) for n in place),  # type: ignore[arg-type]
            enabled=self._get(element, _ENABLED) is not False, password=secret, value=value, state=state, window=window,
            shown=self._get(element, _OFFSCREEN) is not True)

    def read(self, windows: list[int], fields: bool, typed: bool = False) -> list[Control]:
        found: dict[str, Control] = {}
        for window in windows:
            with _Refs() as refs:
                try:
                    root = refs.get(_element_from_handle, self.automation, window, self.cache)
                    which = self.typed if typed else self.fields if fields else self.usable
                    every = root and refs.get(_find_all, root, 7, which, self.cache)
                    if not every:
                        continue
                    count = ctypes.c_int()
                    _length(every, ctypes.byref(count))
                    for i in range(min(count.value, _MOST)):
                        with _Refs() as one:
                            control = self._control(one.get(_element, every, i), window, any_kind=typed)
                        if control:
                            found.setdefault(control.id, control)
                except OSError:  # Closed just now, or it does not answer: the others may still
                    continue
        return list(found.values())

    def under(self, x: int, y: int) -> list[Control]:
        """What is at a point, from the innermost part outwards."""
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        user32.WindowFromPoint.argtypes, user32.WindowFromPoint.restype = [wintypes.POINT], wintypes.HWND
        window = user32.GetAncestor(wintypes.HWND(user32.WindowFromPoint(wintypes.POINT(x, y))), 2) or 0  # GA_ROOT
        with _Refs() as refs:
            return self._outwards(refs, refs.get(_element_from_point, self.automation, wintypes.POINT(x, y), self.cache), window)

    def focused(self) -> list[Control]:
        with _Refs() as refs:
            return self._outwards(refs, refs.get(_focused_element, self.automation, self.cache), front_window() or 0, levels=1)

    def _outwards(self, refs: _Refs, element: Any, window: int, levels: int = 8) -> list[Control]:
        controls: list[Control] = []
        if not element:
            return []
        # Windows leaves the place that comes with it unscaled if its program does not know display scaling
        with contextlib.suppress(OSError):  # The page has just replaced it. All but that place is still right
            again = refs.get(_updated, element, self.cache)
            if again and self._get(again, _PID):
                element = again
        if self._get(element, _PID) in _own_programs():
            return []
        while element and levels:
            if control := self._control(element, window, any_kind=not controls):
                controls.append(control)
            levels -= 1
            if levels:
                element = refs.get(_parent, self.walker, element, self.cache)
        return controls


def _start() -> None:
    ctypes.windll.ole32.CoInitializeEx(None, 0)  # type: ignore[attr-defined]


_pool = ThreadPoolExecutor(1, "uia", _start)
_reader: _Reader | None = None
_hanging: Future[Any] | None = None  # a call that a caller has given up on
_guard = threading.Lock()


def _ask(question: Callable[[_Reader], _T], budget_s: float) -> _T | None:
    global _hanging

    def job() -> _T:
        global _reader
        if _reader is None:
            _reader = _Reader()
        return question(_reader)

    if sys.platform != "win32":
        return None
    with _guard:
        if busy():
            return None
        answer = _pool.submit(job)
    try:
        return answer.result(budget_s)
    except TimeoutError:
        if not answer.cancel():
            with _guard:
                _hanging = answer
    except Exception as exc:
        print(f"[UIA] {type(exc).__name__}: {exc}", flush=True)
    return None


def busy() -> bool:
    """Whether a call hangs that its caller has given up on. Until it is done, all others get None at once."""
    return _hanging is not None and not _hanging.done()


def settle(budget_s: float) -> None:
    """Wait until an earlier call that hangs is done, where a None because of it would be taken for an answer."""
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            _pool.submit(int).result(budget_s)


apps: list[int] = []  # process ids of the connected apps, one entry for each connection


def _own_programs() -> set[int]:
    """Process ids of MiniSkydive's own windows. Its bar is not marked itself, but other windows of the app mostly are."""
    return {*apps, *(_pid(window) for window in win._windows_to_skip() if _marked(window))}


def _marked(window: int) -> bool:
    return bool(ctypes.windll.user32.GetPropW(wintypes.HWND(window), win._OVERLAY_PROP))  # type: ignore[attr-defined]


def _pid(window: int) -> int:
    pid = wintypes.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(wintypes.HWND(window), ctypes.byref(pid))  # type: ignore[attr-defined]
    return pid.value


def visible_windows(*, hidden: bool = False) -> list[Window]:
    """All windows that can be seen, without the desktop and MiniSkydive's own, the topmost first. `hidden`: also the minimized ones
    and those on another virtual desktop."""
    if sys.platform != "win32":
        return []
    user32, dwm, found = ctypes.windll.user32, ctypes.windll.dwmapi, []  # type: ignore[attr-defined]
    ours = _own_programs()

    def visit(handle: int, _param: int) -> bool:
        window, rect, cloaked, name = wintypes.HWND(handle), wintypes.RECT(), wintypes.DWORD(), ctypes.create_unicode_buffer(16)
        if not user32.IsWindowVisible(window) or user32.IsIconic(window) and not hidden or not user32.GetWindowRect(window, ctypes.byref(rect)):
            return True
        dwm.DwmGetWindowAttribute(window, 14, ctypes.byref(cloaked), 4)  # DWMWA_CLOAKED: on another virtual desktop, a sleeping app
        user32.GetClassNameW(window, name, 16)
        w, h, pid = rect.right - rect.left, rect.bottom - rect.top, _pid(handle)
        if w > 0 and h > 0 and (hidden or not cloaked.value) and pid not in ours and name.value not in ("Progman", "WorkerW"):
            found.append(Window(handle, pid, (rect.left, rect.top, w, h)))
        return True

    user32.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(visit), 0)  # type: ignore[attr-defined]
    return found


def front_window() -> int | None:
    """The window the user works in: the one in front, or the one below while they type into MiniSkydive's bar."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    front = user32.GetForegroundWindow() or 0
    if front and _pid(front) not in _own_programs():
        return front
    # Captions and tooltips of other programs that never get the keyboard are no window to work in
    ordinary = (w.handle for w in visible_windows()
                if not user32.GetWindowLongW(wintypes.HWND(w.handle), -20) & 0x08000088)  # NOACTIVATE | TOOLWINDOW | TOPMOST
    return next(ordinary, None)


def _with_popups(window: int) -> list[int]:
    """A window after its open menus and lists, which are windows of their own in front of it."""
    above: list[int] = []
    for other in visible_windows():
        if other.handle == window:
            return [*above, window]
        if other.pid == _pid(window):
            above.append(other.handle)
    return [window]  # The desktop


def read(window: int | None = None, *, fields: bool = False, budget_s: float = 0.3) -> list[Control] | None:
    """The controls on the screen that can be used, of the front window or the given one with its open menus, in the order
    of the window. `fields`: only what is typed into, which is much quicker. None = not known.
    """
    window = window or front_window()
    return _ask(lambda reader: reader.read(_with_popups(window), fields), budget_s) if window else None


def typed(window: int, *, budget_s: float = 0.3) -> list[Control] | None:
    """All that is typed into in this one window, also what is scrolled out of sight, and its web pages (of kind "text"). None = not known."""
    return _ask(lambda reader: reader.read([window], True, typed=True), budget_s)


def at(x: int, y: int, *, budget_s: float = 0.2) -> Control | None:
    """What a click there lands on: the button, not the text in it. None = not known."""
    found = _ask(lambda reader: reader.under(x, y), budget_s) or []
    return next((c for c in found if c.kind != "text"), found[0] if found else None)


def focused(*, budget_s: float = 0.2) -> Control | None:
    """What gets the keys now. None = not known."""
    return next(iter(_ask(lambda reader: reader.focused(), budget_s) or []), None)


def now(control: Control, *, budget_s: float = 0.3) -> Control | None:
    """The same control where it is at present. None = gone, covered by something else, or not known."""
    def there(at: Control) -> Control | None:
        return next((c for c in _ask(lambda reader: reader.under(*at.center), budget_s) or [] if c.id == control.id), None)

    if found := there(control):
        return found
    everything = read(control.window or None, budget_s=budget_s) or []
    moved = [c for c in everything if c.id == control.id]
    return there(moved[0]) if moved else None
