"""What Windows tells about controls, read from a real window on a desktop that nobody sees."""
import json
import os
import subprocess
import sys

import pytest

from skydive_agent.actions import uia
from skydive_agent.actions.uia import Control, Window

_WINDOW = r'''
import ctypes, json, sys, threading
from ctypes import wintypes as w
from skydive_agent.actions import uia

user = ctypes.WinDLL("user32")
user.CreateDesktopW.restype = user.CreateWindowExW.restype = w.HANDLE
desktop = w.HANDLE(user.CreateDesktopW("skydive_test_uia", None, None, 0, 0x10000000, None))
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
                       "text": ("EDIT", "Hello", 0x50810000, 100), "secret": ("EDIT", "geheim", 0x50810020, 140)}.items():
        made[name] = add(*args, top)
    ready.set()
    msg = w.MSG()
    while user.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        user.DispatchMessageW(ctypes.byref(msg))

threading.Thread(target=window, daemon=True).start()
ready.wait(5)
found = {c.name or c.value or "secret": c for c in uia.read(made["top"], budget_s=10)}
fields = uia.read(made["top"], fields=True, budget_s=10)
send = found["보내기"]
user.MoveWindow(w.HWND(made["send"]), 20, 250, 300, 26, True)
moved = [c for c in uia.read(made["top"], budget_s=10) if c.id == send.id]
print(json.dumps({"send": [send.kind, send.enabled, send.bounds[2:]], "off": found["Off"].enabled,
                  "secret": [found["secret"].password, found["secret"].value],
                  "fields": [c.value for c in fields], "down": moved[0].bounds[1] - send.bounds[1]}))
'''


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_a_real_window_tells_its_controls_but_no_password():
    done = subprocess.run([sys.executable, "-c", _WINDOW], capture_output=True, text=True, encoding="utf-8", timeout=40,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONIOENCODING": "utf-8"})
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == {
        "send": ["button", True, [300, 26]], "off": False, "secret": [True, ""], "fields": ["Hello", ""], "down": 230}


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
