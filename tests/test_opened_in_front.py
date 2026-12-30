"""What a single task opens comes to the front, and its keys go there: Windows leaves it behind the window the user is in."""
from __future__ import annotations

import asyncio
import os
import sys
import threading
import time

import pytest
from test_agent_team import _cmd
from test_calculator import _Calculator, _dictating
from test_task_crew import _browser_is, _now, _room, _type, _Users
from test_wake_word import _session

from skydive_agent.actions import windows_executor as win
from skydive_agent.agent_screen.shared import _OPEN_S, Alone, open_page
from skydive_agent.types import ActionResult

only_windows = pytest.mark.skipif(sys.platform != "win32", reason="only what is opened on Windows stays behind")
PROGRAMS = {1: "browser.exe", 5: "applicationframehost.exe", 9: "winword.exe"}


class _Behind(_Users):
    """What is opened here stays behind the window the user is in, as Windows does it to a background program."""

    def __init__(self):
        super().__init__()
        self.users, self.stuck = self.new("the user's letter", pid=3), False

    def program(self, pid):
        return PROGRAMS.get(pid, f"program{pid}.exe")

    def show(self, title, pid):
        front = self.foreground()
        handle = self.new(title, pid=pid)
        super().front(front)
        return handle

    def opens(self, title, pid, seconds=0.1):
        async def do(cmd, _frame):
            asyncio.get_running_loop().call_later(seconds, self.show, title, pid)
            return ActionResult(cmd)

        return do

    def front(self, handle):
        if self.stuck:
            raise RuntimeError("your window could not be brought to the front")
        super().front(handle)

    @property
    def shown(self):
        return self.titles[self.foreground()]


@pytest.mark.parametrize(
    ("name", "title", "pid", "seconds"),
    [
        ("Calculator", "계산기", 5, 0.1),  # its window belongs to another process, and has another name than it was opened by
        ("계산기", "계산기", 5, 1.0),
        ("Word", "문서1 - Word", 9, 2.0),
        ("워드", "문서1 - Word", 9, 0.1),  # nothing tells that this is it, but nothing else has come up
    ],
)
def test_what_is_opened_comes_to_the_front(name, title, pid, seconds):
    async def run():
        desk = _Behind()
        alone = Alone(desk)
        began = time.monotonic()
        assert (await alone.open(_cmd("open_app", text=name), desk.opens(title, pid, seconds))).ok
        assert time.monotonic() - began < 2.3  # a slow program does not hold up everything
        await alone.before_typing(began)  # only the keys wait for it
        assert desk.shown == title and time.monotonic() - began < seconds + (2.5 if name == "워드" else 1.0)

    asyncio.run(run())


@pytest.mark.parametrize("page", ["example.com", "file:///C:/notes/plan.html"])
def test_what_is_open_already_comes_to_the_front(monkeypatch, page):
    async def run():
        desk = _Behind()
        _browser_is(monkeypatch, desk)
        desk.show("Vivaldi", 1)
        desk.show("문서1 - Word", 9)
        began = time.monotonic()
        assert (await Alone(desk).open(_cmd("open_url", text=page), _type)).ok
        assert desk.shown == "Vivaldi" and time.monotonic() - began < 0.5  # the page is another tab
        assert (await Alone(desk).open(_cmd("open_app", text="Word"), _type)).ok
        assert desk.shown == "문서1 - Word"

    asyncio.run(run())


def test_a_step_that_is_stopped_midway_still_brings_up_what_it_has_opened():
    async def run():
        desk = _Behind()
        alone = Alone(desk)
        opening = asyncio.create_task(alone.open(_cmd("open_app", text="계산기"), desk.opens("계산기", 5, 0.4)))
        await asyncio.sleep(0.1)
        opening.cancel()
        await asyncio.gather(opening, return_exceptions=True)
        assert desk.foreground() == desk.users
        await alone.before_typing(0.0)  # the next step waits for it
        assert desk.shown == "계산기"

    asyncio.run(run())


def test_nothing_comes_up_after_the_user_has_stopped_it():
    async def run():
        desk = _Behind()
        alone = Alone(desk)
        opening = asyncio.create_task(alone.open(_cmd("open_app", text="계산기"), desk.opens("계산기", 5, 0.4)))
        await asyncio.sleep(0.1)
        alone.give_up()
        await asyncio.gather(opening, return_exceptions=True)
        await asyncio.sleep(0.6)
        await alone.before_typing(0.0)
        assert desk.rect("계산기") and desk.foreground() == desk.users

    asyncio.run(run())


def test_keys_go_to_what_was_opened_and_nowhere_else():
    async def run():
        desk = _Behind()
        alone = Alone(desk)
        began = time.monotonic()
        await alone.open(_cmd("open_app", text="계산기"), desk.opens("계산기", 5))
        calculator = desk.foreground()
        desk.front(desk.users)
        await alone.before_typing(began)
        assert desk.foreground() == calculator

        asks = desk.new("붙여넣기", pid=5)  # what it shows itself is where the keys belong
        await alone.before_typing(began)
        assert desk.foreground() == asks
        desk.close(asks)

        desk.front(desk.users)
        desk.stuck = True
        with pytest.raises(RuntimeError):
            await alone.before_typing(began)
        await alone.before_typing(time.monotonic())  # another request: "write it here", in the window the user has gone to
        alone.leave()
        await alone.before_typing(began)
        assert desk.foreground() == desk.users

    asyncio.run(run())


def test_an_app_without_a_window_does_not_take_that_of_the_user(monkeypatch):
    monkeypatch.setattr("skydive_agent.agent_screen.shared._OPEN_S", 2.0)
    assert _OPEN_S >= 5

    async def run():
        desk = _Behind()
        mail = desk.show("mail", 4)

        async def user_goes_to_the_mail(cmd, _frame):
            desk.front(mail)
            desk.clicked = True
            return ActionResult(cmd)

        alone = Alone(desk)
        assert (await alone.open(_cmd("open_app", text="tray"), user_goes_to_the_mail)).ok
        assert alone._window == 0 and desk.foreground() == mail

    asyncio.run(run())


def test_a_task_that_gets_company_still_has_what_it_opened_alone(monkeypatch):
    """The user's calculator of 2026-12-27: a click in it was refused as if it were the user's own window."""
    async def run():
        desk, room, _ = _room(monkeypatch, "a")
        desk.new("the user's letter", pid=3)
        await room.use("a", _cmd("press", keys=["esc"]), _now(), _type)
        alone = Alone(desk)

        async def do(cmd, _frame):
            def show():
                front = desk.foreground()
                desk.new("계산기", pid=5)
                desk.front(front)

            async def start(cmd, _frame):
                asyncio.get_running_loop().call_later(0.1, show)
                return ActionResult(cmd)

            return await alone.open(cmd, start)

        assert (await room.use("a", _cmd("open_app", text="계산기"), _now(), do)).ok
        room.leads.add("b")
        done = await room.use("a", _cmd("click", x=10, y=10), _now(), _type)
        assert done.ok, done.error
        assert desk.titles[desk.foreground()] == "계산기"

    asyncio.run(run())


def test_a_second_app_of_a_task_comes_out_from_behind_its_first(monkeypatch):
    async def run():
        desk, room, _ = _room(monkeypatch, "a", "b")

        async def behind(cmd, _frame):
            front = desk.foreground()
            desk.new(cmd.args["text"], pid={"Word": 9}.get(cmd.args["text"], 7))
            if front:
                desk.front(front)
            return ActionResult(cmd)

        for app in ("Word", "계산기"):
            assert (await room.use("a", _cmd("open_app", text=app), _now(), behind)).ok
            assert desk.titles[desk.foreground()] == app

    asyncio.run(run())


@only_windows
def test_the_first_thing_opened_after_the_start(tmp_path, monkeypatch):
    """No task has begun yet, so nobody keeps track of the windows."""
    async def run():
        desk, typed = _Behind(), []
        monkeypatch.setattr("skydive_agent.api.skydive_session.Alone", Alone)
        monkeypatch.setattr("skydive_agent.api.skydive_session.UsersDesk", lambda: desk)
        session, _ = _session(tmp_path, wake=False, device_target="windows")
        session.mode = "drive"
        assert session.crew.room is None
        hands = session._wire_executor

        class Local:
            async def execute(self, cmd, frame):
                if cmd.verb == "open_app":
                    return await desk.opens("계산기", 5)(cmd, frame)
                typed.append((desk.shown, cmd.args["text"]))
                return ActionResult(cmd)

        hands._local_executor = Local
        session.runtime.goal_at = time.monotonic()
        assert (await hands.execute(_cmd("open_app", text="Calculator"), None)).ok
        assert (await hands.execute(_cmd("type", text="1+2="), None)).ok
        desk.front(desk.users)
        desk.stuck = True
        refused = await hands.execute(_cmd("type", text="3+4="), None)
        assert not refused.ok and "nothing was typed" in refused.error
        assert typed == [("계산기", "1+2=")]

    asyncio.run(run())


class _DeskCalculator(_Calculator):
    """The calculator on the desk above: it takes keys only while it is in front."""

    def __init__(self, desk):
        super().__init__()
        self.desk, self.elsewhere = desk, []

    def calculator_in_front(self):
        return self.desk.shown == "계산기"

    async def execute(self, cmd, _frame):
        if cmd.verb == "open_app":
            self.opened += 1
            return await self.desk.opens("계산기", 5, 0.5)(cmd, None)
        self.elsewhere.append(self.desk.shown)
        return ActionResult(cmd)


def _on_the_desk(tmp_path, monkeypatch):
    desk = _Behind()
    monkeypatch.setattr("skydive_agent.api.skydive_session.Alone", Alone)
    monkeypatch.setattr("skydive_agent.api.skydive_session.UsersDesk", lambda: desk)
    calc = _DeskCalculator(desk)
    return desk, calc, *_dictating(tmp_path, calc)


@only_windows
def test_the_sum_of_the_user_reaches_the_calculator(tmp_path, monkeypatch):
    """As it was heard on 2026-12-27, when the calculator stayed behind and showed 0."""
    async def run():
        _, calc, _, started, _, say = _on_the_desk(tmp_path, monkeypatch)
        for heard in ("계상기 열고.", "1 더하기 1932 빼기.", "52 곱하기.", "아 아니, 아니 나누기 플러스 8941는?"):
            await say(heard)
        assert calc.opened == 1 and calc.total == 10822
        assert len(started) == 1  # only to read out the result

    asyncio.run(run())


@only_windows
def test_what_was_opened_while_the_user_spoke_gets_the_keys(tmp_path, monkeypatch):
    async def run():
        desk, calc, session, _, _, say = _on_the_desk(tmp_path, monkeypatch)
        hands = session._wire_executor
        await say("계산기 열고 회의는 세 시라고 적어줘.")
        assert session.runtime.goal_at == session._speech_started_at <= hands._alone._at  # however long they went on after that
        desk.front(desk.users)
        desk.stuck = True
        assert not (await hands.execute(_cmd("type", text="회의는 세 시"), None)).ok and calc.elsewhere == []
        await session._handle_global_esc(False)  # what was stopped has no say in what comes next
        assert (await hands.execute(_cmd("type", text="안녕"), None)).ok and calc.elsewhere == ["the user's letter"]

    asyncio.run(run())


@only_windows
@pytest.mark.parametrize("line", [("open_url", "file:///C:/notes/plan.xyz"), ("open_url", "example.com"), ("open_app", "ms-settings:"), ("open_app", "WeChat")])
def test_a_question_of_windows_does_not_stop_the_app(monkeypatch, line):
    """As on 2026-12-30: "choose an app" came up, and until it was answered 9 minutes later the app neither heard nor did anything."""
    answered, asked = threading.Event(), []

    def startfile(target):
        asked.append(target)
        answered.wait(3)

    async def run():
        monkeypatch.setattr(os, "startfile", startfile)
        monkeypatch.setattr(win, "_OPENING_S", 0.3)
        monkeypatch.setattr(win, "_find_windows_shortcut", lambda _: None)
        longest, last = 0.0, time.monotonic()

        async def listen():
            nonlocal longest, last
            while True:
                await asyncio.sleep(0.01)
                longest, last = max(longest, time.monotonic() - last), time.monotonic()

        listening = asyncio.create_task(listen())
        hands = win.WindowsExecutor(app_open_wait_ms=0)
        began = time.monotonic()
        for _ in range(2):  # the next one does not wait for the first
            assert (await hands.execute(_cmd(line[0], text=line[1]), None)).ok
        assert time.monotonic() - began < 2.5 and longest < 1 and len(asked) == 2
        listening.cancel()

    try:
        asyncio.run(run())
    finally:
        answered.set()


@only_windows
def test_what_windows_cannot_open_is_told(monkeypatch):
    def startfile(target):
        raise FileNotFoundError(2, "not found", target)

    monkeypatch.setattr(os, "startfile", startfile)
    done = asyncio.run(win.WindowsExecutor(app_open_wait_ms=0).execute(_cmd("open_url", text="file:///C:/gone.txt"), None))
    assert not done.ok and "not found" in done.error


@only_windows
@pytest.mark.parametrize(("verb", "page", "by_browser"), [
    ("open_url", "file:///{url}/my%20plan.html", True),
    ("open_url", "file:///{url}/PLAN.HTM?a=1#part", True),
    ("open_app", r"{path}\C# notes\plan.html", True),
    ("open_url", "file:///{url}/gone.html", False),  # Windows tells that it is not there
    ("open_app", r"{path}\gone.html", False),
    ("open_url", "file:///{url}/plan.pdf", False),
    ("open_url", "https://example.com/plan.html", False),
])
def test_a_page_on_this_pc_goes_to_the_browser(monkeypatch, tmp_path, verb, page, by_browser):
    """Windows may ask which app to use for these although it has one."""
    (tmp_path / "C# notes").mkdir()
    for name in ("my plan.html", "plan.htm", "C# notes/plan.html", "plan.pdf"):
        (tmp_path / name).touch()
    target = page.format(url=tmp_path.as_posix(), path=tmp_path)
    browser, editor = "C:/browser.exe", "C:/editor.exe"
    monkeypatch.setattr(win, "_find_windows_shortcut", lambda _: None)
    for web, html in ((browser, browser), ("", ""), (browser, editor)):  # "" = it is not known which one they use
        started, spawned = [], []
        monkeypatch.setattr(os, "startfile", started.append)
        monkeypatch.setattr(win.subprocess, "Popen", spawned.append)
        monkeypatch.setattr(win, "users_browser", lambda what="https", web=web, html=html: html if what == ".html" else web)
        assert asyncio.run(win.WindowsExecutor(app_open_wait_ms=0).execute(_cmd(verb, text=target), None)).ok
        assert (spawned, started) == (([[browser, target]], []) if by_browser and web == html == browser else ([], [target]))


@only_windows
@pytest.mark.parametrize("in_front", [True, False])
def test_a_page_that_is_gone_is_told_with_several_tasks_too(monkeypatch, tmp_path, in_front):
    async def otherwise(cmd, _frame):
        return ActionResult(cmd, ok=False, error="not found")

    monkeypatch.setattr(win, "users_browser", lambda *_: "C:/browser.exe")
    monkeypatch.setattr(win.subprocess, "Popen", lambda _: None)
    (tmp_path / "plan.html").touch()
    for name, there in (("plan.html", True), ("gone.html", False)):
        cmd = _cmd("open_url", text=f"file:///{tmp_path.as_posix()}/{name}")
        assert asyncio.run(open_page(cmd, otherwise, in_front=in_front)).ok == there
