"""What Windows tells about controls, read from a real window on a desktop that nobody sees."""
import ctypes
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from skydive_agent.actions import uia
from skydive_agent.actions.uia import Control, Window

_WINDOW = r'''
import ctypes, json, sys, threading
from ctypes import wintypes as w
from skydive_agent.actions import uia

user = ctypes.WinDLL("user32")
user.CreateDesktopW.restype = user.CreateWindowExW.restype = w.HANDLE
desktop = w.HANDLE(user.CreateDesktopW(sys.argv[1], None, None, 0, 0x10000000, None))
assert desktop and user.SetThreadDesktop(desktop)
start = uia._start
uia._pool._initializer = lambda: (user.SetThreadDesktop(desktop), start())
ready, made = threading.Event(), {}

def window():
    assert user.SetThreadDesktop(desktop)
    def add(kind, text, style, y, parent):
        return user.CreateWindowExW(0, kind, text, style, 20, y, 300, 26, w.HWND(parent), None, None, None)
    made["top"] = top = user.CreateWindowExW(0, "#32770", "Test", 0x10CF0000, 100, 100, 500, 400, None, None, None, None)
    for name, args in {"send": ("BUTTON", "보내기", 0x50010000, 20), "off": ("BUTTON", "Off", 0x58010000, 60),
                       "text": ("EDIT", "Hello", 0x50810000, 100), "secret": ("EDIT", "geheim", 0x50810020, 140),
                       "list": ("LISTBOX", "", 0x50810100, 180)}.items():
        made[name] = add(*args, top)
    add("EDIT", "In a label", 0x50810000, 0, add("STATIC", "Login", 0x50000000, 280, top))
    user.SendMessageW(w.HWND(made["list"]), 0x180, 0, ctypes.c_wchar_p("Row"))  # LB_ADDSTRING
    ready.set()
    msg = w.MSG()
    while user.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        user.DispatchMessageW(ctypes.byref(msg))

threading.Thread(target=window, daemon=True).start()
ready.wait(5)
'''
_READS = _WINDOW + r'''
found = {c.name or c.value or "secret": c for c in uia.read(made["top"], budget_s=10)}
fields = uia.typed(made["top"], budget_s=10)
send = found["보내기"]
user.MoveWindow(w.HWND(made["send"]), 20, 250, 300, 26, True)
moved = [c for c in uia.read(made["top"], budget_s=10) if c.id == send.id]
print(json.dumps({"send": [send.kind, send.enabled, send.bounds[2:]], "off": found["Off"].enabled,
                  "secret": [found["secret"].password, found["secret"].value],
                  "fields": [c.value for c in fields], "down": moved[0].bounds[1] - send.bounds[1]}))
'''
_ASKS_ANOTHER_PROGRAM = r'''
import ctypes, json, subprocess, sys
from ctypes import wintypes as w
from skydive_agent.actions import uia, windows_executor as win

sys.stdout = sys.stderr = open(sys.argv[1], "w", encoding="utf-8")
win.enable_windows_dpi_awareness()
program = subprocess.Popen([sys.executable, "-c", sys.argv[2]], stdin=subprocess.PIPE, stdout=subprocess.PIPE)  # ends with its input
made, box = json.loads(program.stdout.readline()), w.RECT()
row = next(c for c in uia.read(made["top"], budget_s=10) if c.name == "Row")
ctypes.windll.user32.GetWindowRect(w.HWND(made["list"]), ctypes.byref(box))
print(json.dumps({"list": [box.left, box.top, box.right, box.bottom], "read": row.bounds,
                  "at": uia.at(*row.center, budget_s=10).bounds, "now": uia.now(row, budget_s=10).bounds}))
'''


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_a_real_window_tells_its_controls_but_no_password():
    done = subprocess.run([sys.executable, "-c", _READS, f"skydive_test_uia{os.getpid()}"], capture_output=True, text=True, encoding="utf-8", timeout=40,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONIOENCODING": "utf-8"})
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == {
        "send": ["button", True, [300, 26]], "off": False, "secret": [True, ""], "fields": ["Hello", "", "In a label"], "down": 230}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_a_row_in_a_program_that_does_not_know_display_scaling_has_one_place(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(sys.path))
    said, name = tmp_path / "said", f"skydive_test_uia{os.getpid()}"
    user, kernel = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
    user.CreateDesktopW.restype = ctypes.c_void_p
    assert user.CreateDesktopW(name, None, None, 0, 0x10000000, None)
    # Both have to start there: `SetThreadDesktop` is not enough for Windows to ask within the other program
    startup, process = (ctypes.c_void_p * 13)(104, None, ctypes.cast(ctypes.c_wchar_p(name), ctypes.c_void_p)), (ctypes.c_void_p * 3)()
    program = _WINDOW.replace("sys.argv[1]", repr(name)) + "print(json.dumps(made), flush=True); sys.stdin.read()"
    line = ctypes.create_unicode_buffer(subprocess.list2cmdline([sys.executable, "-c", _ASKS_ANOTHER_PROGRAM, str(said), program]))
    assert kernel.CreateProcessW(None, line, None, None, False, 0x08000000, None, None, startup, process)  # CREATE_NO_WINDOW
    if kernel.WaitForSingleObject(ctypes.c_void_p(process[0]), 40_000):
        kernel.TerminateProcess(ctypes.c_void_p(process[0]), 1)
    told = json.loads(said.read_text(encoding="utf-8"))
    left, top, right, bottom = told["list"]
    if right - left == 300:
        pytest.skip("this display is not scaled")
    x, y, w, h = told["read"]
    assert left <= x < x + w <= right and top <= y < y + h <= bottom and w > 300
    assert told["at"] == told["now"] == told["read"]


@pytest.mark.parametrize("levels", [1, 8])  # `focused`, and `at` and `now`
def test_the_place_is_not_the_one_that_comes_with_the_control(monkeypatch, levels):
    """As above, for a display that is not scaled."""
    has = {uia._TYPE: 50007, uia._NAME: "Row", uia._RUNTIME_ID: (1, 2), uia._PID: 5}
    first, asked_for = {**has, uia._BOUNDS: (80, 80, 80, 16)}, {**has, uia._BOUNDS: (100, 100, 100, 20)}
    reader = uia._Reader.__new__(uia._Reader)
    reader.cache = reader.walker = None
    reader._get = lambda element, prop: element.get(prop)
    monkeypatch.setattr(uia, "_own_programs", set)
    refs = type("Refs", (), {"get": lambda _, method, *__: None if method is uia._parent else asked_for})()
    assert [c.bounds for c in reader._outwards(refs, first, 7, levels)] == [(100, 100, 100, 20)]
    assert reader._outwards(refs, None, 7, levels) == []  # nothing has the keyboard

    class Gone:
        def get(self, prop):
            raise OSError(-2147220991, "the page has just replaced it")

    asked_for = Gone()
    assert [c.name for c in reader._outwards(refs, first, 7, levels)] == ["Row"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_only_the_rows_in_sight_of_a_list_are_read_and_everything_beside_it_first(monkeypatch):
    """As its program stands still for each row."""
    asked = []

    def element(kind, name, *parts):
        made = [element(*part) for part in parts]
        for one, after in zip(made, made[1:]):
            one["next"] = after
        return {uia._TYPE: kind, uia._NAME: name, uia._RUNTIME_ID: name, uia._FRAMEWORK: framework, uia._BOUNDS: (0, 0, 9, 99 if name == "high" else 9), uia._EXPANDED: bool(made),
                uia._OFFSCREEN: name.startswith("far"), "first": made and made[0], "parts": made}

    def step(method, _, at, __):
        asked.append(at)
        return at if method is uia._element_from_handle else at.get("first" if method is uia._first_child else "next")

    reader = uia._Reader.__new__(uia._Reader)
    reader.walker = reader.cache = reader.automation = reader.no_button = reader.anything = None
    reader._get = lambda element, prop: element.get(prop)
    reader._all = lambda refs, element, scope, which: asked.append("all of it") or element["parts"]
    reader._at_once = lambda element, *_: [SimpleNamespace(name="at once")]
    framework, windows = "Win32", []
    monkeypatch.setattr(uia, "_windows_in", lambda window: windows)

    def read(typed, *parts, until=float("inf")):
        asked.clear()
        found, missing = reader._step_by_step(SimpleNamespace(get=step), element(50032, "window", *parts), 7, typed, until, 30)
        return [c.name for c in found], missing

    def rows(*names):
        return 50008, "", *((uia._ITEM, name, (uia._TEXT, "a column"), (uia._TEXT, "another")) for name in names)

    far = [f"far {n}" for n in range(500)]
    beside = (50033, "", (uia._FIELD, "name"), (uia._FIELD, "password")), (50000, "OK")
    assert read(False, rows("a", "b", *far), *beside) == (["a", "b", "name", "password", "OK"], 0) and len(asked) < 20
    assert read(True, rows("a", "b", *far), *beside) == (["name", "password"], 0) and len(asked) < 20
    assert read(False, rows(*far, "a"), *beside) == (["name", "password", "OK"], 1) and len(asked) < 50
    for node in (50024, 50023):  # some trees call their nodes trees
        assert read(True, (50023, "", *((node, name) for name in far)), *beside) == (["name", "password"], 0)
    assert read(True, rows("a"), *beside, until=0.0) == ([], 2)
    assert read(True, (50008, "", (uia._ITEM, "", (uia._FIELD, "to be renamed")), (uia._ITEM, "", (uia._FIELD, "this too"))))[0] == ["to be renamed", "this too"]
    assert read(False, (50023, "", (50002, "open", (50002, "in it"))))[0] == ["open", "in it"]  # a tree with checkboxes
    windows.append(element(uia._FIELD, "being typed"))
    real, reader._get = reader._get, lambda element, prop: 5 if prop == uia._HANDLE and element.get(uia._NAME) == "the list" else real(element, prop)
    assert read(True, (50008, "the list", *((uia._ITEM, name) for name in far)))[0] == ["being typed"]
    framework = ""  # Not one of Windows' own lists: any row can hold a field
    assert read(True, (50008, "", (uia._ITEM, "a"), (uia._ITEM, "b", (uia._FIELD, "password"))))[0] == ["password"]
    group = 50026, "", *((uia._FIELD, f"field {n}") for n in range(50))
    assert len(read(True, group, group)[0]) == 100 and "all of it" not in asked  # They could be the rows of a list that does not say so
    framework = "Qt"  # tells all that is in a part as quickly as one
    assert len(read(True, group, group)[0]) == 100 and len(asked) == 3
    login = uia._FIELD, "password"
    assert read(True, (uia._TEXT, "", login), (uia._TEXT, "high", login), (uia._TEXT, ""))[0] == ["password"] and len(asked) == 2
    framework = "WPF"
    assert read(False, *beside)[0] == ["at once"]
    reader._get = lambda element, prop: 5 if prop == uia._HANDLE and element.get(uia._NAME) == "window" else real(element, prop)
    monkeypatch.setattr(uia, "_class", lambda window: "WindowsForms10.SysListView32.app")
    assert read(False, *beside)[0] == ["name", "password", "OK"]  # What is in it may be a long list


def test_an_app_that_hangs_costs_its_budget_once(monkeypatch):
    if sys.platform != "win32":
        monkeypatch.setattr(sys, "platform", "win32")
    import threading
    import time

    monkeypatch.setattr(uia, "_reader", object())
    go_on = threading.Event()
    assert uia._ask(lambda _: go_on.wait(5), 0.05) is None
    began = time.monotonic()
    assert uia._ask(lambda _: "never asked", 2) is None and time.monotonic() - began < 1
    uia.settle(0.01)
    assert uia._ask(lambda _: "never asked", 2) is None and time.monotonic() - began < 1
    threading.Timer(0.05, go_on.set).start()
    uia.settle(5)  # for who needs the answer
    assert uia._ask(lambda _: "answer", 2) == "answer"


def test_a_covered_control_is_not_there_and_a_moved_one_is_found(monkeypatch):
    button = Control("1", "button", "Send", (0, 0, 10, 10), window=7)
    lower = Control("1", "button", "Send", (0, 100, 10, 10), window=7)
    shown = {(5, 5): [], (5, 105): [Control("2", "text", "Send", (0, 100, 5, 5)), lower]}
    monkeypatch.setattr(uia, "_ask", lambda question, _: question(type("Reader", (), {"under": lambda _, x, y: shown[x, y]})()))
    monkeypatch.setattr(uia, "read", lambda window, **_: [lower] if window == 7 else [])
    assert uia.now(button) == lower
    shown[5, 105] = [Control("3", "text", "Another window", (0, 0, 500, 500))]
    assert uia.now(button) is None


def test_open_menus_belong_to_their_window(monkeypatch):
    monkeypatch.setattr(uia, "visible_windows", lambda: [Window(1, 9, (0, 0, 1, 1)), Window(2, 5, (0, 0, 1, 1)), Window(3, 9, (0, 0, 1, 1)), Window(4, 9, (0, 0, 1, 1))])
    monkeypatch.setattr(uia, "_pid", {1: 9, 2: 5, 3: 9, 4: 9}.get)
    assert uia._with_popups(3) == [1, 3]
