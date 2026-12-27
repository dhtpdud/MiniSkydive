"""What a single task opens comes to the front, and its keys go there: Windows leaves it behind the window the user is in."""
from __future__ import annotations

import asyncio
import sys
import time

import pytest
from test_agent_team import _cmd
from test_task_crew import _browser_is, _now, _room, _type, _Users
from test_wake_word import _session

from skydive_agent.agent_screen.shared import _OPEN_S, Alone
from skydive_agent.types import ActionResult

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
        began = time.monotonic()
        assert (await Alone(desk).open(_cmd("open_app", text=name), desk.opens(title, pid, seconds))).ok
        assert desk.shown == title and time.monotonic() - began < seconds + (2.5 if name == "워드" else 1.0)

    asyncio.run(run())


def test_what_is_open_already_comes_to_the_front(monkeypatch):
    async def run():
        desk = _Behind()
        _browser_is(monkeypatch, desk)
        desk.show("Vivaldi", 1)
        desk.show("문서1 - Word", 9)
        began = time.monotonic()
        assert (await Alone(desk).open(_cmd("open_url", text="example.com"), _type)).ok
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


@pytest.mark.skipif(sys.platform != "win32", reason="only what is opened on Windows stays behind")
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
        assert (await hands.execute(_cmd("open_app", text="Calculator"), None)).ok
        session.runtime.goal_at = time.monotonic()
        assert (await hands.execute(_cmd("type", text="1+2="), None)).ok
        desk.front(desk.users)
        desk.stuck = True
        refused = await hands.execute(_cmd("type", text="3+4="), None)
        assert not refused.ok and "nothing was typed" in refused.error
        assert typed == [("계산기", "1+2=")]

    asyncio.run(run())
