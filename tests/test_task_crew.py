"""Several tasks of the user at the same time: a task manager, a lead for each task, and one mouse for all of them."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image, ImageDraw

from skydive_agent.agent_screen.shared import _GONE, _LEAVES, _MOVED, _TAKEN, _USERS, UsersRoom, _Past, _where, open_page
from skydive_agent.agent_screen.worker import Window
from skydive_agent.agent import manager
from skydive_agent.api import task_crew
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.config import AIProfile, LLMConfig, ModeProfile
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult, ScreenFrame
from test_agent_team import SIZE, _cmd, _Desk, _owner, _Screen, _Web

TRAVEL = "그리스 여행 코스 짜줘. 숙소도 골라줘."
GAMES = "조사하는 동안 오목이랑 스네이크 틀어줘. 화면을 2개로 나눠서 좌측 오목, 우측 스네이크 플레이 해"
YACHT = "게임 하나 더 하자. 4개 화면으로 하고 좌측상단 오목, 우측상단 스네이크, 좌측하단 Yacht 플레이 해"
FOOD = "갈 만한 식당을 찾아줘"
WORD = "아니다 Yacht는 하지 말자. 대신 하단에 워드 틀어 놓고, 여행 조사 끝나면 여기 적어줘"


class _Users(_Desk):
    """The user's desktop in memory, with what the app's own client does on it."""

    def __init__(self):
        super().__init__()
        self.titles: dict[int, str] = {}
        self.typed: dict[int, str] = {}
        self.clicks: list[tuple[int, float]] = []
        self.typing = self.clicked = False
        self.asks: dict[int, str] = {}  # what a window wants to know before it closes
        self.asked: list[str] = []

    def new(self, title, rect=(0, 0, *SIZE), pid=1):
        handle = self.add(pid=pid, rect=rect)
        self.titles[handle] = title
        return handle

    def title(self, handle):
        return self.titles.get(handle, "")

    def areas(self):
        return [(0, 0, *SIZE)]

    def user_is_typing(self):
        return self.typing

    def user_clicks(self):
        clicked, self.clicked = self.clicked, False
        return clicked

    def program(self, pid):
        return {1: "browser.exe", 9: "winword.exe"}.get(pid, f"program{pid}.exe")

    def place(self, handle, rect):
        self.front(handle)
        x = self.open[0]
        self.open[0] = Window(handle, x.pid, x.parent, rect)
        return rect

    def close(self, handle):
        if question := self.asks.get(handle):
            self.asked.append(question)
            self.titles[self.add(pid=1, parent=handle, popup=True)] = question
            return
        self.open = [x for x in self.open if handle not in (x.handle, x.parent)]

    def rect(self, title):
        return next((x.rect for x in self.open if self.titles.get(x.handle) == title), None)

    def picture(self):
        screen = Image.new("RGB", SIZE, "black")
        for x in reversed(self.windows()):
            left, top, right, bottom = x.rect
            ImageDraw.Draw(screen).rectangle((left, top, right - 1, bottom - 1), fill="white")
        out = io.BytesIO()
        screen.save(out, "JPEG")
        return ScreenFrame(out.getvalue(), *SIZE)


def _browser_is(monkeypatch, desk):
    """The user's browser: a page comes up in a window of its own, or takes the place of the one in front."""
    def in_new_window(url):
        desk.new(url)
        return True

    def in_front_window(url):
        desk.titles[desk.foreground()] = url
        return True

    monkeypatch.setattr("skydive_agent.agent_screen.shared.win.users_browser", lambda *_: "C:/browser.exe")
    monkeypatch.setattr("skydive_agent.agent_screen.shared.win.open_in_new_window", in_new_window)
    monkeypatch.setattr("skydive_agent.agent_screen.shared.win.open_in_front_window", in_front_window)


def _white(messages):
    """The middle of what is white in the last screenshot the model was sent: its own window."""
    urls = [p["image_url"]["url"] for m in messages if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image_url"]
    with Image.open(io.BytesIO(base64.b64decode(urls[-1].split(",", 1)[1]))) as im:
        box = im.convert("L").point(lambda v: 255 * (v > 200)).getbbox()
    return None if box is None else ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)


class _LLM:
    """`world`: the test, which holds the script. One of these for each agent, known by the name of its session."""

    last_ttft_ms = 1.0

    def __init__(self, world, name="default", model="main"):
        self.world, self.name, self.model, self.last_usage, self.turn = world, name, model, {}, 0

    def for_session(self, name, cfg=None):
        return _LLM(self.world, name, cfg.model if cfg else self.model)

    def stream_deep_action(self, messages):
        return self.stream_fast_action(messages)

    async def stream_fast_action(self, messages):
        text = str(messages[-1]["content"])
        self.turn += 1
        self.last = text
        self.world.asked.append((self.name, text))
        await asyncio.sleep(0.02)
        async for line in self.world.act(self, text, messages):
            yield line + "\n"

    async def reflect_low_thinking(self, messages):
        text = str(messages[-1]["content"])
        if self.name.startswith(("manager", "choice")):
            reply = await self.world.manage(self, text)
        elif "BACKGROUND WORK]" in text:
            reply = {"task_completed": True, "should_continue": False, "next_action_plan": 'say "조사를 맡겼어요"'}
        elif "REPORTS FROM" in self.last:
            reply = {"task_completed": True, "should_continue": False, "next_action_plan": ""}
        elif FOOD in self.last and self.name.startswith("task-"):
            reply = {"task_completed": False, "should_continue": True, "next_action_plan": "run_agents\n- 맛집: 산토리니\n- 맛집: 아테네"}
        elif self.turn == 1 and self.name.startswith("s_"):
            reply = {"task_completed": False, "should_continue": True, "next_action_plan": "run_agents\n- 명소 조사\n- 숙소 조사"}
        else:
            reply = {"task_completed": False, "should_continue": True, "next_action_plan": "go on"}
        return LLMCallResult(content=json.dumps(reply, ensure_ascii=False), elapsed_ms=1.0)


class _World(SkydiveAppSession):
    """An app session whose client is the desktop above."""

    def __init__(self, tmp_path, monkeypatch, modes=(), profiles=()):
        self.desk, self.asked, self.sent, self.managers = _Users(), [], [], []
        self.researched, self.slow, self.eaten = asyncio.Event(), asyncio.Event(), asyncio.Event()
        self.mine = self.desk.new(MINE)  # the user has something open already
        self.slow.set()
        self.answers: dict[str, list] = {}  # by a part of the request: what the task manager does, a turn at a time
        self.at_mouse, self.request = False, ""
        rt = _owner(tmp_path, "")
        rt.llm = _LLM(self)
        rt.cfg.agent.modes, rt.cfg.agent.profiles, rt.cfg.agent.max_tasks = list(modes), list(profiles), 8
        monkeypatch.setattr("skydive_agent.agent.team._SETTLE_MS", 0)
        monkeypatch.setattr(task_crew, "UsersDesk", lambda: self.desk)
        monkeypatch.setattr(task_crew, "make_platform_executor", lambda **_: self)
        _browser_is(monkeypatch, self.desk)
        monkeypatch.setattr("skydive_agent.agent_screen.shared._REDRAW_S", 0.02)
        super().__init__(None, rt, _Screen(), _Web())
        self.mode = "drive"
        self.runtime.cfg.agent.fast_burst_max_steps = 4

    latest_app_frame = property(lambda self: self.desk.picture(), lambda self, _: None)

    async def execute(self, cmd, frame):  # the hands of the task manager, for anything but web pages
        self.desk.new(cmd.args["text"], pid=77)
        return ActionResult(cmd)

    async def emit(self, kind, **data):
        self.sent.append((kind, json.loads(json.dumps(data))))
        if kind == "computer.commands":
            asyncio.create_task(self._carry_out(data["cmds"][0]))

    async def _carry_out(self, item):
        assert not self.at_mouse, "two tasks at the mouse at once"
        self.at_mouse = True
        verb, *rest = item["line"].split(" ", 1)
        if verb == "click":
            handle = self.desk.at(*map(int, rest[0].split()[:2]))
            self.desk.clicks.append((handle, time.monotonic()))
            if handle:
                self.desk.front(handle)
        elif verb == "type":
            handle = self.desk.foreground()
            self.desk.typed[handle] = self.desk.typed.get(handle, "") + rest[0]
        await asyncio.sleep(0.005)
        self.at_mouse = False
        self._resolve(item["cmd_id"], {"ok": True})

    async def act(self, llm, text, messages):
        if "Your job: " in text:
            await (self.eaten if "맛집: " in text else self.researched).wait()
            yield 'say "산토리니가 좋아요"'
            yield 'done "ok"'
        elif "REPORTS FROM THE BACKGROUND" in text and FOOD in text:
            yield 'remember "해산물을 좋아함"'
            yield 'say "맛집 두 곳을 찾았어요"'
            yield 'done "ok"'
        elif "REPORTS FROM THE BACKGROUND" in text:
            if "여기 적어줘" in text:
                x, y = _white(messages)
                yield f"click {x} {y}"
                yield 'type "산토리니 3박"'
            yield 'say "여행 조사 끝났어요"'
            yield 'done "ok"'
        elif llm.name.startswith("task-") and FOOD not in text:
            await self.slow.wait()
            spot = _white(messages)
            yield f"click {spot[0]} {spot[1]}" if spot else "wait 100"
        else:
            yield 'escalate "plan it"'

    async def manage(self, llm, text):
        self.managers.append((llm.name, llm.model, text))
        if llm.name.startswith("choice"):
            return {"agent": "반장감"}
        news = text.split("Tasks, the newest last")[0]
        self.request = next((k for k in self.answers if k in news), self.request)
        turns = self.answers[self.request]
        await asyncio.sleep(0.05)
        return {"do": turns.pop(0) if turns else []}

    async def say(self, text):
        await self.handle_json(json.dumps({"type": "input.text.append", "data": {"text": text}}))

    async def until(self, true, seconds=6.0):
        try:
            async with asyncio.timeout(seconds):
                while not true():
                    await asyncio.sleep(0.01)
        except TimeoutError:
            raise AssertionError([(k, d) for k, d in self.sent if k in ("say", "error")][-15:] + [self.cards(), self.managers[-1:]]) from None

    async def close(self):  # as when the app disconnects
        await self.crew.aclose()
        await self.runtime.agents.stop()
        await self.runtime.aclose()

    def cards(self):
        return {rec["title"]: rec["state"] for rec in self._tasks.values()}

    def said(self):
        return [d["text"] for k, d in self.sent if k == "say"]

    def played(self, title, since=0.0):
        return sum(1 for handle, at in self.desk.clicks if self.desk.titles.get(handle) == title and at > since)


MINE = "the user's own document"
OMOK, SNAKE, YACHT_URL = "https://omok.example/", "https://snake.example/", "https://yacht.example/"


def _games(world):
    """What the task manager answers to the four requests of the user's example."""
    world.answers = {
        WORD: [[
            {"op": "open", "what": "Word", "as": "word"},
            {"op": "place", "window": "word", "at": [0, 50, 100, 50]},
            {"op": "tell", "task": "1", "text": "여행 조사 끝나면 여기 적어줘", "window": "word", "later": True},
        ]],
        YACHT: [[
            {"op": "place", "window": "w2", "at": [0, 0, 50, 50]},
            {"op": "place", "window": "w3", "at": [50, 0, 50, 50]},
            {"op": "open", "what": YACHT_URL, "as": "yacht"},
            {"op": "place", "window": "yacht", "at": [0, 50, 50, 50]},
            {"op": "start", "title": "Yacht", "job": "Yacht 플레이", "window": "yacht"},
        ]],
        GAMES: [[
            {"op": "open", "what": OMOK, "as": "a"},
            {"op": "place", "window": "a", "at": [0, 0, 50, 100]},
            {"op": "open", "what": SNAKE, "as": "b"},
            {"op": "place", "window": "b", "at": [50, 0, 50, 100]},
            {"op": "start", "title": "오목", "job": "오목 플레이", "window": "a"},
            {"op": "start", "title": "스네이크", "job": "스네이크 플레이", "window": "b"},
        ]],
    }


async def _playing(world):
    """Up to where both games are played while the research goes on."""
    _games(world)
    await world.say(TRAVEL)
    await world.until(lambda: "조사를 맡겼어요" in world.said() and world._active_task_id is None)
    await world.say(GAMES)
    await world.until(lambda: world.played(OMOK) > 2 and world.played(SNAKE) > 2)


def test_it_listens_as_long_as_a_task_is_shown_as_running(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        world.runtime.cfg.voice.wake_enabled = world._awake = True
        await world.say(TRAVEL)
        await world.until(lambda: "조사를 맡겼어요" in world.said() and world._active_task_id is None)
        assert world.cards() == {TRAVEL: "active"}  # only its helpers are at work, but the user sees a running task
        world._awake_until = 0.0
        await world._sleep_if_idle()
        assert world._awake
        world.researched.set()
        await world.until(lambda: world.cards() == {TRAVEL: "done"})
        world._awake_until = 0.0
        await world._sleep_if_idle()
        assert not world._awake
        await world.close()

    asyncio.run(run())


def test_the_greek_journey_two_games_and_a_change_of_mind(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        # The research still counts as going on, although its lead only waits for its helpers
        assert world.cards() == {TRAVEL: "active", "오목": "active", "스네이크": "active"}
        assert world.desk.rect(OMOK) == (0, 0, 200, 300) and world.desk.rect(SNAKE) == (200, 0, 400, 300)
        assert {name for name, _, _ in world.managers} == {world.managers[0][0]}  # one task manager, and no choice without other agents
        leads = {lead.name: lead.runtime for lead in world.crew._leads}
        assert len(leads) == 2 and all(rt.agents.ready and rt._keeps_routes == world.runtime._keeps_routes for rt in leads.values())

        began = time.monotonic()
        await world.say(YACHT)
        await world.until(lambda: world.desk.rect(YACHT_URL))  # it is still at it, when the user changes their mind
        await world.say(WORD)
        await world.until(lambda: not world.crew.deciding and world.desk.rect("Word"))
        assert "Yacht" not in world.cards() and world.desk.rect("Word") == (0, 150, 400, 300)
        assert "NOT carried out" in world.managers[-1][2] and WORD in world.managers[-1][2]
        assert world.played(OMOK, began) > 2 and world.played(SNAKE, began) > 2  # nobody stopped them
        assert world.desk.rect(OMOK) == (0, 0, 200, 150) and world.desk.rect(SNAKE) == (200, 0, 400, 150)

        world.researched.set()
        await world.until(lambda: world.cards()[TRAVEL] == "done")
        word = next(h for h, title in world.desk.titles.items() if title == "Word")
        assert not world.played(MINE) and world.crew.room._owner[world.mine] is None  # nobody has touched what is the user's
        assert set(world.desk.typed) == {word} and "산토리니 3박" in world.desk.typed[word]
        assert any(said.startswith("[그리스 여행") and said.endswith("여행 조사 끝났어요") for said in world.said())
        report = next(text for name, text in world.asked if name.startswith("s_") and "REPORTS FROM THE BACKGROUND" in text)
        assert "산토리니가 좋아요" in report and "여행 조사 끝나면 여기 적어줘" in report
        # Its end is not that of the others
        assert world.cards() == {TRAVEL: "done", "오목": "active", "스네이크": "active"}
        began = time.monotonic()
        await world.until(lambda: world.played(OMOK, began) and world.played(SNAKE, began))
        assert world.status_label == "Working"
        assert not [d for k, d in world.sent if k == "error"]
        await world.close()

    asyncio.run(run())


def test_who_stops_when(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        await world._handle_global_esc(False)  # what is on the screen, not the research elsewhere
        assert world.cards() == {TRAVEL: "active", "오목": "stopped", "스네이크": "stopped"} and not world.crew.working
        world.researched.set()
        await world.until(lambda: world.cards()[TRAVEL] == "done" and world.runtime.is_idle)
        assert not world.crew.takes_requests  # so the next request is the default agent's again

        for stop in ("그만", "nack", "esc esc"):
            world.researched.clear()
            world._tasks.clear()
            world.desk.open.clear()
            world.desk.clicks.clear()
            world.runtime.llm.turn = 0
            world.sent.clear()
            world.crew.manager, world.crew.room = None, None
            _games(world)
            for turn in (t for turns in world.answers.values() for ops in turns for t in ops):
                if turn.get("task") == "1":
                    turn["task"] = str(world._task_serial + 1)
            await world.say(TRAVEL)
            await world.until(lambda: world.runtime.agents.busy and world._active_task_id is None)
            await world.say(GAMES)
            await world.until(lambda: world.played(OMOK) and world.played(SNAKE))
            if stop == "그만":
                await world.say(stop)
            elif stop == "nack":
                await world.handle_json(json.dumps({"type": "computer.input.nack", "data": {"scope": "user"}}))
            else:
                await world._handle_global_esc(True)
            assert [world.cards()[t] for t in (TRAVEL, "오목", "스네이크")] == ["stopped"] * 3, stop
            assert not world.crew.working and not world.runtime.agents.busy
            await world.runtime.stop_current()
        await world.close()

    asyncio.run(run())


def test_what_the_user_adds_reaches_the_right_lead(tmp_path, monkeypatch):
    """Running, waiting for its helpers, or done: the lead gets it, and never as a new task."""
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        tasks = {t["title"]: t["task"] for t in world.crew.tasks()}
        omok = next(t.lead for t in world.crew._tasks if t.title == "오목")
        world.answers = {
            "더 세게": [[{"op": "tell", "task": tasks["오목"], "text": "더 세게 둬"}]],
            "예산": [[{"op": "tell", "task": "1", "text": "예산은 200만원이야"}]],
            "하나 더": [[{"op": "stop", "task": tasks["스네이크"]}, {"op": "start", "job": "", "title": "x"}],
                       [{"op": "say", "text": "못 했어요"}]],
            "이어서": [[{"op": "tell", "task": tasks["스네이크"], "text": "이어서 해"}]],
            "옆 사람": [[]],
        }
        await world.say("오목 더 세게 둬")
        await world.until(lambda: any(name == omok.name and "더 세게 둬" in text for name, text in world.asked))
        await world.say("예산도 생각해")
        await world.until(lambda: any("예산은 200만원이야" in text and "still at work" in text for name, text in world.asked if name.startswith("s_")))
        assert world.runtime.agents.busy
        await world.runtime.stop_current("superseded")  # its answer to that is of no interest here
        await world.say("하나 더")
        await world.until(lambda: "못 했어요" in world.said())  # what failed goes back to the task manager
        assert "`job` is missing" in world.managers[-1][2] and world.cards()["스네이크"] == "stopped" and world.cards()["오목"] == "active"
        await world.say("이어서")
        await world.until(lambda: world.cards()["스네이크"] == "active")
        # What the microphone picks up may be for somebody else, and the task manager is told so
        world.crew.hear("옆 사람한테 하는 말", sure=False)
        await world.until(lambda: not world.crew.deciding)
        assert "perhaps not meant for you" in world.managers[-1][2]
        assert len(world.crew._tasks) == 3
        await world.handle_json(json.dumps({"type": "task.dismiss", "data": {"task_id": tasks["오목"]}}))  # Stop, in the task list
        assert world.cards()["오목"] == "stopped" and world.cards()["스네이크"] == world.cards()[TRAVEL] == "active"
        world.researched.set()
        await world.until(lambda: any("REPORTS FROM" in text and "예산은 200만원이야" in text for _, text in world.asked))
        await world.close()

    asyncio.run(run())


def test_every_lead_has_helpers_of_its_own_and_may_remember(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        monkeypatch.setenv("SKYDIVE_NOTES_DIR", str(tmp_path))
        world.runtime.cfg.agent.max_agents = 3
        world.runtime._keeps_routes = True
        _games(world)
        world.answers = {FOOD: [[{"op": "start", "title": "맛집", "job": FOOD}]]}
        await world.say(TRAVEL)
        await world.until(lambda: "조사를 맡겼어요" in world.said() and world._active_task_id is None)
        await world.say(FOOD)

        def at_work():
            jobs = [text for name, text in world.asked if name.startswith("helper-")]
            return sum("맛집: " in job for job in jobs), sum("맛집: " not in job for job in jobs)

        await world.until(lambda: at_work() == (1, 2))  # 3 at once, for both tasks together
        food = next(t for t in world.crew._tasks if t.title == "맛집")
        await world.notify_config_updated()
        assert food.lead.runtime.cfg.agent.read_controls  # but the user's windows are no business of the helpers
        assert not any(helper.cfg.agent.read_controls for helper in world.runtime.agents.helpers)
        at_once = {"read_controls": False, "hide_secrets": False, "confirm_actions": False, "daily_limit_usd": 1.0}
        for key, value in at_once.items():
            setattr(world.runtime.cfg.agent, key, value)
        await world.notify_config_updated()
        working = [food.lead.runtime, *world.runtime.agents.helpers]
        assert len(working) == 4  # what the user sets holds for all of them, not only for the next
        assert all(getattr(rt.cfg.agent, key) == value for rt in working for key, value in at_once.items())
        await world.until(lambda: not food.lead.working)
        assert food.lead.runtime.agents.busy and world.runtime.agents.busy
        assert world.cards() == {TRAVEL: "active", "맛집": "active"}  # it goes on, although its lead only waits
        world.eaten.set()
        await world.until(lambda: world.cards()["맛집"] == "done")
        assert at_work() == (2, 2) and len(world.runtime.agents.helpers) == 2
        report = [name for name, text in world.asked if "REPORTS FROM THE BACKGROUND" in text]
        assert set(report) == {food.lead.name} and "[맛집] 맛집 두 곳을 찾았어요" in world.said()
        assert "해산물을 좋아함" in world.runtime.memory.system_prompt  # everybody knows what one has been told to remember

        # Stopping such a task ends its helpers, and nobody else's
        world.eaten.clear()
        world.answers = {FOOD: [[{"op": "start", "title": "맛집 2", "job": FOOD}]]}
        await world.say(FOOD)
        await world.until(lambda: any(t.title == "맛집 2" and not t.lead.working and t.lead.runtime.agents.busy for t in world.crew._tasks))
        again = next(t for t in world.crew._tasks if t.title == "맛집 2")
        await world.crew.stop_lead(again.id)
        assert world.cards() == {TRAVEL: "active", "맛집": "done", "맛집 2": "stopped"}
        assert not again.lead.runtime.agents.busy and world.runtime.agents.busy
        await world.close()

    asyncio.run(run())


def test_the_user_says_how_many_tasks_run_at_once(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        world.runtime.cfg.agent.max_tasks = 2
        world.answers = {"게임 둘": [
            [{"op": "start", "title": title, "job": "플레이"} for title in ("오목", "스네이크")], [{"op": "say", "text": "둘까지만 돼요"}]]}
        await world.say(TRAVEL)
        await world.until(lambda: "조사를 맡겼어요" in world.said() and world._active_task_id is None)
        await world.say("게임 둘")
        await world.until(lambda: "둘까지만 돼요" in world.said())
        assert "no more than 2 tasks" in world.managers[-1][2] and set(world.cards()) == {TRAVEL, "오목"}
        for n in range(60):  # over long ago, and yet a task that still runs is not forgotten
            world.crew._tasks.append(task_crew.Task(f"x{n}", "x", "x", world.crew.default, outcome="done"))
        world.crew.ended(next(t["task"] for t in world.crew.tasks() if t["title"] == "오목"), "done")
        assert world.crew.takes_requests and world.crew.tasks()[0]["title"] == TRAVEL
        await world.close()

        one = _World(tmp_path / "one", monkeypatch)  # one at a time, as it was before there were several
        one.runtime.cfg.agent.max_tasks = 1
        one.runtime.sync_target_prompt()
        assert "SEVERAL TASKS" in world.runtime.memory.system_prompt and "SEVERAL TASKS" not in one.runtime.memory.system_prompt
        await one.say(TRAVEL)
        await one.until(lambda: "조사를 맡겼어요" in one.said() and one._active_task_id is None)
        await one.say("게임 둘")
        await one.until(lambda: any("게임 둘" in text for name, text in one.asked if name.startswith("s_")))
        assert not one.managers and one.crew.room is None
        await one.close()

    asyncio.run(run())


def test_what_is_spoken_goes_to_the_manager_too_and_stop_ends_all(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        world.runtime.cfg.voice.wake_enabled = False

        async def speak(text):
            async def transcribe(*_):
                return SimpleNamespace(text=text, elapsed_ms=1.0)

            world.runtime.asr = SimpleNamespace(transcribe=transcribe)
            world._speech_started_at = time.monotonic()
            world._spawn_asr_job(b"", live=True)
            await asyncio.gather(*world._asr_tasks)

        await _playing(world)
        world.answers = {"메모장": [[], [{"op": "say", "text": "알겠어요"}]]}
        await speak("메모장도 하나 열고")
        await world.until(lambda: not world.crew.deciding)
        assert "perhaps not meant for you): 메모장도 하나 열고" in world.managers[-1][2]
        await speak("거기에 점수 적어줘")  # the rest of the same sentence
        await world.until(lambda: "알겠어요" in world.said())
        assert "The whole request now (heard by the microphone, perhaps not meant for you): 메모장도 하나 열고 거기에 점수 적어줘" in world.managers[-1][2]
        assert set(world.cards().values()) == {"active"} and len(world.cards()) == 3
        asked = len(world.managers)
        await speak("멈춰")
        await world.until(lambda: not world.crew.working)
        assert [world.cards()[t] for t in (TRAVEL, "오목", "스네이크")] == ["stopped"] * 3
        assert len(world.managers) == asked and not world.runtime.agents.busy
        await world.close()

    asyncio.run(run())


def test_the_manager_can_be_another_agent_and_choose_one_for_each_task(tmp_path, monkeypatch):
    ais = [AIProfile(name, name, LLMConfig(model=name)) for name in ("main", "quick", "clever")]
    modes = [ModeProfile("나", "deep", "main", chosen=True), ModeProfile("반장감", "deep", "quick", use_for="정리")]

    async def run():
        world = _World(tmp_path, monkeypatch, modes, ais)
        _games(world)
        world.answers[GAMES][0][-2]["agent"] = "+ 오목 기사 | clever | - | 오목 | 신중하게"
        await world.say(TRAVEL)
        await world.until(lambda: world.runtime.agents.busy and world._active_task_id is None)
        await world.say(GAMES)
        await world.until(lambda: world.played(OMOK) and world.played(SNAKE))
        choice, first = world.managers[0], world.managers[1]
        assert choice[0].startswith("choice") and first[0].startswith("manager") and first[1] == "quick"
        models = {t.title: t.lead.runtime.llm.model for t in world.crew._tasks}
        assert models["오목"] == "clever" and models["스네이크"] == world.runtime.cfg.llm.model
        names = {d["title"]: d["agent"] for k, d in world.sent if k == "task.updated"}
        assert (names["오목"], names["스네이크"], names[TRAVEL]) == ("오목 기사", "나", "나")

        def shown():
            return [d["mode"]["mode_name"] for k, d in world.sent if k == "mode.made"]

        assert shown() == ["오목 기사"] and world.cards()["오목"] == "active"  # the user can keep it at once
        world.runtime.cfg.agent.modes.append(ModeProfile("오목 기사", "deep", "clever", use_for="오목"))  # and does
        await world.notify_config_updated()
        moves = world.played(OMOK)
        await world.until(lambda: world.played(OMOK) > moves + 1)  # which does not disturb it
        await world.handle_json(json.dumps({"type": "computer.input.nack", "data": {"scope": "user"}}))
        assert shown() == ["오목 기사"] and world.cards()["오목"] == "stopped"
        assert not any(t.lead.runtime.agents.tried_modes() for t in world.crew._tasks)
        await world.close()

    asyncio.run(run())


def test_the_user_can_set_who_the_task_manager_is(tmp_path, monkeypatch):
    ais = [AIProfile(name, name, LLMConfig(model=name, reflect_reasoning_effort=effort))
           for name, effort in (("main", "low"), ("quick", "none"), ("clever", "high"))]

    def modes(manager=""):
        return [ModeProfile(*m, chosen=m[0] == "나", manages=m[0] == manager) for m in (
            ("나", "deep", "main"), ("반장감", "deep", "quick"), ("관리자", "normal", "quick", "clever"), ("고장", "deep", "gone"))]

    async def run():
        world = _World(tmp_path, monkeypatch, modes("관리자"), ais)
        world.answers = {f"말 {n}": [[{"op": "say", "text": f"네 {n}"}]] for n in range(6)}
        await world.say(TRAVEL)
        await world.until(lambda: "조사를 맡겼어요" in world.said() and world._active_task_id is None)

        async def ask(n):
            """Who has heard this: with which AI, and whether the default agent was asked to choose somebody first."""
            before = len(world.managers)
            await world.say(f"말 {n}")
            await world.until(lambda: f"네 {n}" in world.said() and not world.crew.deciding)
            return world.managers[-1][1], any(name.startswith("choice") for name, *_ in world.managers[before:])

        def set_manager(name):
            world.runtime.cfg.agent.modes = modes(name)
            world.crew.settings_changed()

        efforts = []
        config_of = manager.config_of
        monkeypatch.setattr(manager, "config_of", lambda *a: efforts.append((cfg := config_of(*a)).llm.reflect_reasoning_effort) or cfg)
        assert await ask(0) == ("clever", False) and efforts == ["high"]  # its planner, with the effort of that one
        set_manager("나")
        assert await ask(1) == (world.runtime.cfg.llm.model, False)  # the default agent itself, which is not asked either
        set_manager("고장")
        assert await ask(2) == ("quick", True)  # its AI is gone: as if none had been set
        set_manager("")
        assert await ask(3) == ("quick", True)

        await world.say("말 4")
        await world.until(lambda: world.crew.manager is not None and world.crew.deciding)
        set_manager("관리자")  # while the old one is deciding
        await world.until(lambda: "네 4" in world.said() and not world.crew.deciding)
        assert world.managers[-1][1] == "quick" and await ask(5) == ("clever", False)
        await world.close()

    asyncio.run(run())


def test_a_failing_manager_leaves_the_tasks_alone(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        world.answers = {}  # its model raises
        await world.say("뭔가 더 해줘")
        await world.until(lambda: any(k == "error" for k, _ in world.sent))
        began = time.monotonic()
        await world.until(lambda: world.played(OMOK, began) and world.played(SNAKE, began))
        assert set(world.cards().values()) == {"active"} and not world.crew.room.arranging
        await world.close()

    asyncio.run(run())


def test_a_task_that_dies_before_its_first_step_is_over_and_reported(tmp_path, monkeypatch):
    """On 2026-12-27 one counted as going on for half an hour, and took in every question about it."""
    async def run():
        world = _World(tmp_path, monkeypatch)
        world.answers = {GAMES: [[{"op": "open", "what": OMOK, "as": "a"}, {"op": "start", "title": "오목", "job": "오목 플레이", "window": "a"}]]}

        def full(store, *_, **__):
            if store.session_id == broken:
                raise OSError(28, "No space left on device")
            return append(store.history_path, "x")

        append, broken = HistoryStore._append, world.runtime.history.session_id
        with monkeypatch.context() as patch:
            patch.setattr(HistoryStore, "_append_line", full)
            with pytest.raises(OSError):
                await world.runtime.submit_partial_speech("그리스 여행")
            assert world.runtime.is_idle
            await world.say(TRAVEL)
            await world.until(lambda: world.cards() == {TRAVEL: "stopped"})
            assert world.runtime.is_idle and world._active_task_id is None and not world.crew.takes_requests
            assert world.crew.tasks()[0]["state"] == "over (error)" and world.status_label != "Working"
            assert ["No space left" in d["message"] for k, d in world.sent if k == "error"] == [True]

        await world.say(FOOD)  # and the next one is worked on as ever
        await world.until(lambda: "조사를 맡겼어요" in world.said())
        assert world.cards()[FOOD] == "active"

        save = HistoryStore.save_frame

        def no_frame(store, *args, **how):
            if store.session_id.startswith("task-"):
                raise OSError(28, "No space left on device")
            return save(store, *args, **how)

        monkeypatch.setattr(HistoryStore, "save_frame", no_frame)
        await world.say(GAMES)
        await world.until(lambda: world.cards().get("오목") == "stopped")
        assert world.crew.tasks()[-1]["state"] == "over (error)" and not any(lead.working for lead in world.crew._leads)
        await world.close()

    asyncio.run(run())


def test_the_users_screen_is_shared_window_by_window(monkeypatch):
    async def run():
        desk = _Users()
        mine = desk.new("the user's own")
        room = UsersRoom(desk, "pixel")
        done = []

        async def do(cmd, frame):
            done.append((cmd.verb, desk.foreground()))
            if cmd.verb == "open_url":
                desk.new(cmd.args["text"])
            return ActionResult(cmd)

        now = lambda: ScreenFrame(b"", *SIZE, ts=time.time() + 1)  # noqa: E731
        room.leads = {"a"}
        assert (await room.use("a", _cmd("click", x=5, y=5), now(), do)).ok and room._owner[mine] == "a"  # alone, as ever
        room.release("a")
        assert room._owner[mine] is None

        room.leads = {"a", "b"}
        for lead in "ab":
            assert (await room.use(lead, _cmd("open_url", text=lead), now(), do)).ok
        names = {x["title"]: x["window"] for x in await room.windows()}
        assert await room.place(names["a"], [0, 0, 50, 100]) == "[0, 0, 50, 100], at the left"
        await room.place(names["b"], [50, 0, 50, 100])
        old = ScreenFrame(b"", *SIZE, ts=time.time() - 1)
        assert (await room.use("a", _cmd("click", x=5, y=5), old, do)).error == _MOVED
        assert (await room.use("a", _cmd("click", x=305, y=5), now(), do)).error == _TAKEN
        assert (await room.use("a", _cmd("click", x=5, y=5), now(), do)).ok
        assert (await room.use("b", _cmd("type", text="x"), old, do)).ok and done[-1] == ("type", desk.open[0].handle)
        assert desk.titles[done[-1][1]] == "b"  # its own window has come to the front for that
        # Another window of the same lead goes where its first one is, and only what was opened for a task is closed
        await room.use("a", _cmd("open_url", text="a2"), now(), do)
        assert desk.rect("a2") == (0, 0, 200, 300)
        with pytest.raises(ValueError, match="only the user"):
            await room.close(names["the user's own"])
        # What the user had open is not taken by a click, but if a task needs it
        assert (await room.use("b", _cmd("click", x=5, y=5), now(), do)).error == _TAKEN
        await room.place(names["the user's own"], [50, 0, 50, 100])
        assert (await room.use("b", _cmd("click", x=305, y=5), now(), do)).ok  # its own window has come before it
        with pytest.raises(ValueError, match="would be lost"):  # it has typed there
            await room.close(names["b"])
        await room.close(names["b"], sure=True)
        assert desk.rect("b") is None
        assert (await room.use("b", _cmd("click", x=305, y=5), now(), do)).error == _USERS and room._owner[mine] is None
        for keys in (_cmd("press", keys=["a"]), _cmd("rhythm", map="a song")):  # they go to the window in front
            assert (await room.use("b", keys, now(), do)).error in (_TAKEN, _USERS)

        async def bring_up(cmd, frame):
            desk.front(mine)
            return ActionResult(cmd)

        monkeypatch.setattr("skydive_agent.agent_screen.shared._OPEN_S", 0.3)
        assert (await room.use("b", _cmd("open_app", text="own"), now(), bring_up)).ok and room._owner[mine] == "b"
        assert (await room.use("b", _cmd("click", x=305, y=5), now(), do)).ok
        # Nobody takes the keyboard away while the user is typing to MiniSkydive
        desk.typing, count = True, len(done)
        waiting = asyncio.create_task(room.use("a", _cmd("type", text="y"), now(), do))
        await asyncio.sleep(0.4)
        assert len(done) == count
        desk.typing = False
        assert (await waiting).ok

    asyncio.run(run())


def test_a_program_with_a_splash_screen_keeps_its_place():
    async def run():
        desk = _Users()
        room = UsersRoom(desk, "pixel")
        room.leads = {"a", "b"}

        async def do(cmd, frame):
            desk.new("loading", pid=9)
            return ActionResult(cmd)

        name = await room.open("Word", do)
        await room.place(name, [0, 50, 100, 50])
        await room.give(name, "a")
        desk.close(desk.open[0].handle)
        word = desk.new("Document1", pid=9)
        assert [(x["window"], x["title"], x["lead"]) for x in await room.windows()] == [(name, "Document1", "a")]
        assert desk.rect("Document1") == (0, 150, 400, 300) and room._owner[word] == "a"

    asyncio.run(run())


# What went wrong when the user first tried it with real games and a real browser


def _room(monkeypatch, *leads):
    desk = _Users()
    room = UsersRoom(desk, "pixel")
    room.leads |= set(leads)
    _browser_is(monkeypatch, desk)

    async def do(cmd, frame):
        return await open_page(cmd, None, in_front=room.in_own_browser)

    return desk, room, do


def _now():
    return ScreenFrame(b"", *SIZE, ts=time.time() + 1)


def test_a_window_is_closed_only_when_it_is_gone(monkeypatch):
    monkeypatch.setattr("skydive_agent.agent_screen.shared._CLOSING_S", 0.2)

    async def run():
        desk, room, do = _room(monkeypatch, "a", "b")
        name = await room.open(OMOK, do)
        page = desk.foreground()
        desk.asks[page] = "사이트에서 나가시겠습니까?"
        for _ in range(2):  # it is not asked again over the first question, and stays a window that may be closed
            with pytest.raises(ValueError, match="사이트에서 나가시겠습니까"):
                await room.close(name)
        assert desk.asked == ["사이트에서 나가시겠습니까?"]
        desk.asks.clear()
        desk.close(page)  # somebody has answered it
        # The next window of the same browser is a new one, and not what that one has become
        assert await room.open(SNAKE, do) != name
        await room.close(next(x["window"] for x in await room.windows()))
        assert desk.rect(SNAKE) is None

        # What was written for a task is not lost by a mistake
        await room.open(YACHT_URL, do)
        room._owner[desk.foreground()] = "a"
        assert (await room.use("a", _cmd("type", text="산토리니 3박, 아테네 2박 " * 3), _now(), do_nothing)).ok
        shown = (await room.windows())[0]
        assert shown["holds text typed for a task"] and shown["pages opened in it"] == [YACHT_URL] and shown["app"] == "browser.exe"
        with pytest.raises(ValueError, match="sure"):
            await room.close(shown["window"])
        await room.close(shown["window"], sure=True)
        assert desk.rect(YACHT_URL) is None

    async def do_nothing(cmd, frame):
        return ActionResult(cmd)

    asyncio.run(run())


def test_a_moved_window_is_not_mistaken_for_somebody_elses(monkeypatch):
    async def run():
        desk, room, do = _room(monkeypatch, "snake", "omok")
        desk.new("notepad")
        await room.windows()
        await room.use("snake", _cmd("open_url", text=SNAKE), _now(), do)
        name = (await room.windows())[0]["window"]
        await room.place(name, [50, 0, 50, 100])
        old = ScreenFrame(b"", *SIZE)
        await room.place(name, [50, 0, 50, 50])  # the task manager makes four parts of the screen
        click = _cmd("click", x=300, y=225)
        assert (await room.use("snake", click, old, do)).error == _MOVED
        assert (await room.use("snake", click, _now(), do)).error == _USERS
        moved = dict(room._moved)
        await room.place(name, [50, 0, 50, 50])  # where it is already, so its lead's screenshot is still right
        assert room._moved == moved

    asyncio.run(run())


def test_a_lead_stays_in_the_browser_window_it_has(monkeypatch):
    async def run():
        desk, room, do = _room(monkeypatch, "snake", "omok")
        for lead, page in (("omok", OMOK), ("snake", SNAKE)):
            await room.use(lead, _cmd("open_url", text=page), _now(), do)
        windows = len(desk.open)
        began = time.monotonic()
        assert (await room.use("omok", _cmd("open_url", text="omok.example/2"), _now(), do)).ok
        assert (await room.use("snake", _cmd("open_app", text="chrome"), _now(), do)).ok
        assert time.monotonic() - began < 3 and len(desk.open) == windows
        assert {desk.title(x.handle) for x in desk.open} == {"https://omok.example/2", SNAKE}
        assert desk.title(desk.foreground()) == SNAKE

    asyncio.run(run())


def test_a_covered_window_is_brought_forward_for_its_lead_and_the_manager_is_told(monkeypatch):
    async def run():
        desk, room, do = _room(monkeypatch, "snake", "omok")
        for lead, page in (("omok", OMOK), ("snake", SNAKE)):
            await room.use(lead, _cmd("open_url", text=page), _now(), do)
        names = {x["title"]: x for x in await room.windows()}
        assert names[OMOK]["covered by"] == names[SNAKE]["window"] and "covered by" not in names[SNAKE]
        assert room.covered_leads({"omok", "snake"}) == [(names[OMOK]["window"], names[SNAKE]["window"])]
        await room.uncover("omok")
        assert desk.title(desk.foreground()) == OMOK
        await room.place(names[SNAKE]["window"], [50, 0, 50, 100])  # it can be seen well enough now
        await room.uncover("omok")
        assert desk.title(desk.foreground()) == SNAKE
        desk.new("the user's own")  # what the user puts in front stays there
        await room.windows()
        await room.uncover("omok")
        assert desk.title(desk.foreground()) == "the user's own"

    asyncio.run(run())


def test_the_rest_of_a_sentence_goes_to_the_manager_even_if_the_last_task_has_ended(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        world.runtime.cfg.voice.wake_enabled = False

        async def speak(text):
            async def transcribe(*_):
                return SimpleNamespace(text=text, elapsed_ms=1.0)

            world.runtime.asr = SimpleNamespace(transcribe=transcribe)
            world._speech_started_at = time.monotonic()
            world._spawn_asr_job(b"", live=True)
            await asyncio.gather(*world._asr_tasks)

        await _playing(world)
        world.answers = {"숙소도": [[], []]}
        await speak("숙소도 한국인 평가가 좋은 곳으로")
        await world.until(lambda: not world.crew.deciding)
        for task in world.crew._tasks:
            await world.crew._stop(task, "over")
        await world.until(lambda: not world.crew.takes_requests)
        asked, logged = len(world.asked), []
        monkeypatch.setattr(world.runtime.history, "log_user_input", lambda text, **_: logged.append(text))
        await speak("그렇게 해줘")
        await world.until(lambda: "not meant for you): 숙소도 한국인 평가가 좋은 곳으로 그렇게 해줘" in world.managers[-1][2])
        assert "숙소도 한국인 평가가 좋은 곳으로 그렇게 해줘" in logged  # whoever looks into the history finds it
        await world.until(lambda: not world.crew.deciding)
        assert not [text for name, text in world.asked[asked:] if name.startswith("s_")]
        await speak("새로운 이야기")  # not the rest of anything any more, once they have been silent
        await world.close()

    asyncio.run(run())


def _manager_hears(world, *news):
    return [text.split("\n\nTasks, the newest last")[0] for _, _, text in world.managers if all(n in text for n in news)]


def test_the_manager_waits_for_the_whole_sentence_and_does_it_once(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        start = [{"op": "start", "title": "Yacht", "job": "Yacht 플레이"}]
        speaking = False
        monkeypatch.setattr(type(world), "hears_user", property(lambda _: speaking))

        async def manage(llm, text):  # any answer to a request that is not complete yet starts the wrong thing
            world.managers.append((llm.name, llm.model, text))
            await asyncio.sleep(0.1)
            return {"do": start if "컴퓨터랑" in text else [{"op": "start", "title": "wrong", "job": "Yacht"}]}

        world.manage = manage
        world.crew.hear("야추도 하나 하자")
        await asyncio.sleep(0.05)
        world.crew.hear("야추도 하나 하자 컴퓨터랑", whole=True)  # while the model is being asked
        await world.until(lambda: "Yacht" in world.cards() and not world.crew.deciding)
        assert "wrong" not in world.cards() and list(world.cards().values()).count("active") == 4
        assert "The whole request" not in _manager_hears(world, "컴퓨터랑")[0]  # nothing had been done for its first part

        speaking, world.managers[:] = True, []  # the user goes on speaking when the answer is there
        world.crew.hear("아니다")
        await world.until(lambda: world.managers)
        await asyncio.sleep(0.3)
        assert "wrong" not in world.cards()
        start[:] = [{"op": "say", "text": "네"}]
        world.crew.hear("아니다 컴퓨터랑 하지 말자", whole=True)
        speaking = False
        await world.until(lambda: "네" in world.said())
        assert "wrong" not in world.cards()
        await world.close()

    asyncio.run(run())


def test_the_manager_promises_nothing_that_has_failed_and_shows_no_json(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        promise = [{"op": "close", "window": "w99"}, {"op": "say", "text": "닫았어요"}]
        world.answers = {"닫아": [promise] * 9}
        await world.say("그거 닫아")
        await world.until(lambda: any(k == "error" for k, _ in world.sent))
        assert "닫았어요" not in world.said()
        assert "NOT said" in world.managers[-1][2] and "last try" in world.managers[-1][2]
        assert not [d for k, d in world.sent if k == "error" and "{" in d["message"]]
        assert world.cards()["오목"] == world.cards()["스네이크"] == "active"

        # An answer that is no JSON is asked for again, and what is said while a call fails is not lost
        replies = iter(["Sure, I will close it!", json.dumps({"do": [{"op": "say", "text": "이제 됐어요"}]})])
        monkeypatch.setattr(world.crew.manager._llm, "reflect_low_thinking", None, raising=False)

        async def reflect(messages):
            text = str(messages[-1]["content"])
            world.managers.append(("manager", "", text))
            reply = next(replies)
            if reply is None:
                world.crew.hear("하나 더 부탁해")
                raise RuntimeError("overloaded")
            return LLMCallResult(content=reply, elapsed_ms=1.0)

        world.crew.manager._llm.reflect_low_thinking = reflect
        await world.say("다시 해봐")
        await world.until(lambda: "이제 됐어요" in world.said())
        assert "다시 해봐" in world.managers[-1][2] and "was not the JSON" in world.managers[-1][2]
        assert "Sure, I will" not in str(world.crew.manager.memory.messages())
        replies = iter([None, json.dumps({"do": [{"op": "say", "text": "그것도요"}]})])
        await world.say("이건 안 될 거야")
        await world.until(lambda: "그것도요" in world.said())
        await world.close()

    asyncio.run(run())


def test_a_task_whose_lead_does_something_else_now_is_taken_over_with_all_that_was_found(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        world.researched.set()
        await world.until(lambda: world.cards()[TRAVEL] == "done" and world.runtime.is_idle)
        travel = world.crew._tasks[0]
        assert "산토리니가 좋아요" in travel.found
        world.crew._tasks.append(task_crew.Task("99", "다른 일", "다른 일", world.crew.default))
        world.answers = {"워드에": [[{"op": "tell", "task": travel.id, "text": "워드에 다 적어줘"}]]}
        await world.say("워드에 다 적어줘")
        await world.until(lambda: any(name.startswith("task-") and "You take over" in text for name, text in world.asked))
        job = next(text for name, text in world.asked if "You take over" in text)
        assert "산토리니가 좋아요" in job and "여행 조사 끝났어요" in job and "워드에 다 적어줘" in job and TRAVEL in job
        await world.close()

    asyncio.run(run())


def test_a_lead_begins_with_a_screenshot_that_shows_its_window(tmp_path, monkeypatch):
    """The app sends a new one only now and then, so the latest there is may be from before its window was opened."""
    shot = None

    class Slow(_World):
        latest_app_frame = property(lambda self: shot or self.desk.picture(), lambda self, _: None)

        async def _capture_fresh_frame(self, seq):
            nonlocal shot
            await asyncio.sleep(0.01)
            shot = self.desk.picture()
            return shot

    async def run():
        world = Slow(tmp_path, monkeypatch)
        await _playing(world)
        refused = [(name, reason) for name, text in world.asked for reason in (_MOVED, _USERS) if name.startswith("task-") and reason in text]
        assert not refused
        await world.close()

    asyncio.run(run())


def _late(desk, seconds, pid=9):
    async def do(cmd, frame):
        asyncio.get_running_loop().call_later(seconds, lambda: desk.new(cmd.args["text"], pid=pid))
        return ActionResult(cmd)

    return do


async def _type(cmd, frame):
    return ActionResult(cmd)


def test_only_the_window_that_was_opened_counts_as_the_new_one(monkeypatch):
    """Whatever the user or another lead brings up while a program starts."""
    async def run():
        for who in ("manager", "a"):
            desk, room, _ = _room(monkeypatch, "a", "b")
            bank = desk.new("bank", pid=5)

            def go_there(desk=desk, bank=bank):
                desk.front(bank)
                desk.clicked = True

            asyncio.get_running_loop().call_later(0.4, go_there)
            if who == "manager":
                name = await room.open("Word", _late(desk, 3.2))
                assert desk.titles[room._find(name)] == "Word"
            else:
                assert (await room.use("a", _cmd("open_app", text="Word"), _now(), _late(desk, 3.2))).ok
                assert room._owner[next(h for h, t in desk.titles.items() if t == "Word")] == "a"
            assert room._owner[bank] is None

        # Two programs at once, and the slow one was asked for first
        desk, room, do = _room(monkeypatch, "a", "b")
        word = asyncio.create_task(room.open("Word", _late(desk, 1.5)))
        await asyncio.sleep(0.1)
        assert (await room.use("a", _cmd("open_url", text=OMOK), _now(), do)).ok
        assert desk.titles[room._find(await word)] == "Word" and room._owner[next(h for h, t in desk.titles.items() if t == OMOK)] == "a"
        # What the user opens after that is theirs, also in the same browser
        async def then_private(cmd, frame):
            asyncio.get_running_loop().call_later(0.4, lambda: desk.new("private", pid=1))
            return await do(cmd, frame)

        assert (await room.use("b", _cmd("open_url", text=SNAKE), _now(), then_private)).ok
        private = next(h for h, t in desk.titles.items() if t == "private")
        assert room._owner[private] is None and private not in room._opened

    asyncio.run(run())


def test_a_slow_program_or_a_song_does_not_stop_the_others(monkeypatch):
    monkeypatch.setattr("skydive_agent.agent_screen.shared._HELD_S", 0.3)

    async def run():
        desk, room, do = _room(monkeypatch, "a", "b")
        await room.use("b", _cmd("open_url", text=SNAKE), _now(), do)
        slow = asyncio.create_task(room.use("a", _cmd("open_app", text="Word"), _now(), _late(desk, 2)))
        await asyncio.sleep(0.1)
        began = time.monotonic()
        assert (await room.use("b", _cmd("press", keys=["left"]), _now(), _type)).ok
        assert time.monotonic() - began < 1 and not slow.done()
        assert (await slow).ok and room._owner[next(h for h, t in desk.titles.items() if t == "Word")] == "a"

        async def song(cmd, frame):
            await asyncio.sleep(1)
            return ActionResult(cmd)

        playing = asyncio.create_task(room.use("b", _cmd("rhythm", map="x"), _now(), song))
        await asyncio.sleep(0.3)
        assert {x["title"] for x in await room.windows()} >= {SNAKE, "Word"} and not playing.done()  # it can be told to stop
        assert (await playing).ok

    asyncio.run(run())


def test_a_lead_whose_window_is_gone_leaves_the_others_alone(monkeypatch):
    async def run():
        desk, room, do = _room(monkeypatch, "a", "b")
        for lead, page in (("a", OMOK), ("b", SNAKE)):
            await room.use(lead, _cmd("open_url", text=page), _now(), do)
        desk.new("a chat the user has just opened", pid=7)
        desk.close(next(h for h, t in desk.titles.items() if t == OMOK))
        assert (await room.use("a", _cmd("press", keys=["right"]), _now(), _type)).error == _GONE
        assert room._owner[desk.foreground()] is None
        assert (await room.use("a", _cmd("open_url", text=OMOK), _now(), do)).ok
        assert (await room.use("a", _cmd("press", keys=["right"]), _now(), _type)).ok

        # A task that goes on later has its window again, and not the one the user is in
        room.release("a")
        document = desk.new("the user's document", pid=2)
        await room.windows()
        room.join("a")
        assert (await room.use("a", _cmd("press", keys=["right"]), _now(), _type)).ok
        assert desk.title(desk.foreground()) == OMOK and room._owner[document] is None

    asyncio.run(run())


def test_what_a_task_opened_can_be_closed_however_it_ended(monkeypatch):
    async def run():
        desk, room, do = _room(monkeypatch, "a", "b")
        opening = asyncio.create_task(room.use("a", _cmd("open_url", text=YACHT_URL), _now(), _late(desk, 0.1, pid=1)))
        await asyncio.sleep(0.4)
        opening.cancel()  # the user has stopped it
        await asyncio.gather(opening, return_exceptions=True)
        room.release("a")
        await room.close(next(x["window"] for x in await room.windows() if x["title"] == YACHT_URL))

        # Alone at first, so nothing had to be shared, and the window came up a little later
        desk, room, _ = _room(monkeypatch, "default")
        assert (await room.use("default", _cmd("open_url", text=OMOK), _now(), _late(desk, 0.1, pid=1))).ok
        await asyncio.sleep(0.2)
        room.arranging = True
        shown = (await room.windows())[0]
        assert shown["lead"] == "default" and shown["you may close it"]

        # A wrong name leaves nobody behind who would share the screen for ever
        with pytest.raises(ValueError, match="no window"):
            await room.give("yacht", "task-x")
        assert room.leads == {"default"}

    asyncio.run(run())


def test_a_correction_goes_to_the_manager_while_it_still_thinks(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        thought, manage = asyncio.Event(), world.manage
        world.answers = {"표": [[{"op": "say", "text": "엑셀에 할게요"}]]}

        async def slowly(llm, text):
            await thought.wait()
            return await manage(llm, text)

        world.manage = slowly
        await world.say("워드에 표 만들어")
        for task in world.crew._tasks:
            await world.crew._stop(task, "over")
        await world.say("아니 엑셀에")
        thought.set()
        await world.until(lambda: "엑셀에 할게요" in world.said())
        assert "워드에 표 만들어" in world.managers[-1][2] and "아니 엑셀에" in world.managers[-1][2]
        assert not any("엑셀에" in text for name, text in world.asked if name.startswith("s_"))
        await world.close()

    asyncio.run(run())


def test_a_window_that_comes_up_before_its_splash_screen_goes(monkeypatch):
    """Word's window had no owner then: its task was told for minutes that its window was gone, and opened two more."""
    async def run():
        for before in ((), ("Document0",)):  # also if Word was open already
            desk, room, _ = _room(monkeypatch, "a", "b")
            for title in before:
                desk.new(title, pid=9)
            game = desk.new(SNAKE, pid=1)
            room._claim(None)
            room._owner[game] = "b"
            name = await room.open("Word", _late(desk, 0.1))
            splash = room._find(name)
            await room.place(name, [0, 50, 100, 50])
            await room.give(name, "a")
            word = desk.new("Document1", pid=9)
            assert (await room.use("b", _cmd("press", keys=["left"]), _now(), _type)).ok  # another task takes it for its own
            other = {x["title"]: x["window"] for x in await room.windows()}["Document1"]
            assert room._owner[word] is None and room._owner[splash] == "a"
            desk.close(splash)
            shown = {x["title"]: (x["window"], x["lead"]) for x in await room.windows()}
            assert shown["Document1"] == (name, "a") and desk.rect("Document1") == (0, 150, 400, 300)
            assert room._find(other) == word and all(shown[title][1] is None for title in before)
            assert (await room.use("a", _cmd("type", text="Athens"), _now(), _type)).ok and desk.foreground() == word

    asyncio.run(run())


def test_a_window_the_user_opens_is_not_taken_for_the_one_that_is_awaited(monkeypatch):
    async def run():
        for slow, users, clicked in ((1.0, 0.3, True), (3.0, 0.5, True), (3.0, 0.5, False)):  # or by a key, or a messenger shows itself
            desk, room, _ = _room(monkeypatch, "a", "b")

            def chat(desk=desk, clicked=clicked):
                desk.new("a chat", pid=7)
                desk.clicked = clicked

            asyncio.get_running_loop().call_later(users, chat)
            assert (await room.use("a", _cmd("open_app", text="Word"), _now(), _late(desk, slow))).ok
            owner = {t: room._owner[h] for h, t in desk.titles.items()}
            assert owner == {"a chat": None, "Word": "a"} and not any(desk.titles[h] == "a chat" for h in room._opened)

        # Alone: a page has come up as a tab, and what the user opens next is not the AI's to close
        for browser in ("C:/browser.exe", ""):  # also if it is not known which browser they use
            desk, room, _ = _room(monkeypatch, "default")
            monkeypatch.setattr("skydive_agent.agent_screen.shared.win.users_browser", lambda browser=browser: browser)
            assert (await room.use("default", _cmd("open_url", text=OMOK), _now(), _type)).ok
            letter = desk.new("a letter", pid=9)
            assert (await room.use("default", _cmd("click", x=5, y=5), _now(), _type)).ok
            assert letter not in room._opened

    asyncio.run(run())


def test_a_lead_goes_on_in_what_has_replaced_its_window(monkeypatch):
    """A launcher closes, and the game comes up. It is told once, as it has not seen that yet."""
    async def run():
        desk, room, _ = _room(monkeypatch, "a", "b")
        assert (await room.use("a", _cmd("open_app", text="launcher"), _now(), _late(desk, 0.1, pid=5))).ok
        desk.close(desk.foreground())
        game = desk.new("the game", pid=6)
        assert (await room.use("a", _cmd("click", x=5, y=5), _now(), _type)).error == _GONE
        assert (await room.use("a", _cmd("click", x=5, y=5), _now(), _type)).ok and room._owner[game] == "a"

        # But not in what the user opens some time later
        monkeypatch.setattr("skydive_agent.agent_screen.shared._OPEN_S", 0.3)
        desk.close(game)
        assert (await room.use("a", _cmd("press", keys=["w"]), _now(), _type)).error == _GONE
        await asyncio.sleep(0.4)
        letter = desk.new("a letter", pid=4)
        assert (await room.use("a", _cmd("type", text="w"), _now(), _type)).error == _USERS
        desk.close(letter)
        monkeypatch.setattr("skydive_agent.agent_screen.shared._OPEN_S", 10.0)
        assert (await room.use("a", _cmd("open_app", text="launcher"), _now(), _late(desk, 0.1, pid=5))).ok
        game = desk.foreground()

        # A task that is over leaves its window in front of another's, which comes out from under it all the same
        await room.use("b", _cmd("open_app", text="notes"), _now(), _late(desk, 0.1, pid=8))
        room.release("b")
        room.arranging = True
        assert desk.titles[desk.foreground()] == "notes"
        await room.uncover("a")
        assert desk.foreground() == game

    asyncio.run(run())


def test_what_was_done_is_not_called_undone(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        manage = world.manage
        world.answers = {"야추": [[{"op": "open", "what": YACHT_URL, "as": "y"}, {"op": "start", "title": "야추", "job": "야추 플레이", "window": "y"}]]}

        async def then_down(llm, text):
            if "can hardly be seen now" in text:
                raise RuntimeError("overloaded")
            return await manage(llm, text)

        world.manage = then_down
        await world.say("야추도 하자")
        await world.until(lambda: "야추" in world.cards() and not world.crew.deciding)
        assert not any(kind == "error" for kind, _ in world.sent)
        await world.close()

    asyncio.run(run())


def test_esc_while_a_task_is_being_started_leaves_nothing_behind(tmp_path, monkeypatch):
    """It had no card yet, so this stop and every later one failed, and the helpers went on."""
    async def run():
        for again in (False, True):
            world = _World(tmp_path / str(again), monkeypatch)
            await _playing(world)
            if again:
                snake = next(t for t in world.crew._tasks if t.title == "스네이크")
                await world.crew.stop_lead(snake.id)
                world.answers = {"하나 더": [[{"op": "tell", "task": snake.id, "text": "계속해"}]]}
            else:
                world.answers = {"하나 더": [[{"op": "start", "title": "야추", "job": "야추 플레이"}]]}
            looking, look = asyncio.Event(), world.crew.look

            async def slowly(lead, seq):
                looking.set()
                await asyncio.sleep(0.5)
                return await look(lead, seq)

            world.crew.look = slowly
            await world.say("하나 더")
            await asyncio.wait_for(looking.wait(), 5)
            await world.crew.stop("esc")
            assert "active" not in [state for title, state in world.cards().items() if title != TRAVEL]
            assert not world.crew.working and world.crew.room.leads <= {"default"}
            await world.crew.stop("esc")
            await world.close()

    asyncio.run(run())


def test_a_lead_that_was_closed_or_paused_while_it_began_is_not_lost(tmp_path, monkeypatch):
    async def run():
        for how in ("dismissed", "paused"):
            world = _World(tmp_path / how, monkeypatch)
            await _playing(world)
            task = next(t for t in world.crew._tasks if t.title == "스네이크")
            looking, look = asyncio.Event(), world.crew.look

            async def slowly(lead, seq):
                looking.set()
                await asyncio.sleep(0.3)
                return await look(lead, seq)

            if how == "paused":  # its helpers are at work, so its card stays open
                monkeypatch.setattr(world.crew, "holds_for_helpers", lambda t: t is task)
            await world.crew.pause("esc")
            world.crew.look = slowly
            beginning = asyncio.create_task(world.crew.work(task, "go on", "agents"))
            await looking.wait()
            await (world.crew.stop_lead(task.id) if how == "dismissed" else world.crew.pause("esc"))
            await beginning
            await asyncio.sleep(0.1)
            assert task.lead.runtime.is_idle if how == "dismissed" else task.lead.working
            await world.close()

    asyncio.run(run())


def test_a_name_stands_only_for_the_window_that_was_opened_with_it(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        manager, room = world.crew.manager, world.crew.room
        owner = lambda url: room._owner[next(h for h, t in world.desk.titles.items() if t == url)]  # noqa: E731
        named = {}
        await manager._do({"op": "open", "what": YACHT_URL}, named)
        assert named == {}  # or whoever is told something without a window would get this one
        await manager._do({"op": "open", "what": YACHT_URL, "as": "a"}, named)

        async def fails(what):
            raise ValueError("no such app")

        monkeypatch.setattr(world.crew, "open_window", fails)
        for action in ({"op": "open", "what": "Minesweeper", "as": "a"}, {"op": "place", "window": "a", "at": [0, 0, 50, 50]}):
            with pytest.raises(ValueError):
                await manager._do(action, named)
        assert owner(OMOK) is not None
        await world.close()

    asyncio.run(run())


def test_an_app_that_is_open_already_is_taken_only_if_no_new_window_comes(monkeypatch):
    monkeypatch.setattr("skydive_agent.agent_screen.shared._OPEN_S", 2.5)
    monkeypatch.setattr("skydive_agent.agent_screen.shared._HELD_S", 1.8)

    async def run():
        for title, pid in (("My thesis - Word", 9), ("word - Google 검색", 1)):
            desk, room, _ = _room(monkeypatch, "a", "b")
            users = desk.new(title, pid=pid)
            assert (await room.use("a", _cmd("open_app", text="Word"), _now(), _late(desk, 2.5))).ok
            assert room._owner[users] is None and room._owner[next(h for h, t in desk.titles.items() if t == "Word")] == "a"
        desk, room, _ = _room(monkeypatch, "a", "b")  # an app with only one window, which is in front
        chat = desk.new("카카오톡", pid=7)
        assert (await room.use("a", _cmd("open_app", text="카카오톡"), _now(), _type)).ok and room._owner[chat] == "a"

        # A link that another lead has just clicked opens a window of its own, not the awaited one
        desk, room, do = _room(monkeypatch, "a", "b")
        await room.use("b", _cmd("open_url", text=SNAKE), _now(), do)
        opening = asyncio.create_task(room.use("a", _cmd("open_app", text="Word"), _now(), _late(desk, 2.4)))
        await asyncio.sleep(1.9)
        # ... also if it takes a moment to come up
        asyncio.get_running_loop().call_later(0.1, lambda desk=desk: desk.new("linked later", pid=1))
        assert (await room.use("b", _cmd("click", x=5, y=5), _now(), lambda cmd, frame: _late(desk, 0, pid=1)(_cmd("open_url", text="linked"), frame))).ok
        assert (await opening).ok
        owner = {t: room._owner[h] for h, t in desk.titles.items()}
        assert owner[SNAKE] == "b" and owner["Word"] == "a" and not {owner["linked"], owner["linked later"]} - {"b", None}

    asyncio.run(run())


def test_whoever_gets_a_window_may_answer_its_question(monkeypatch):
    async def run():
        desk, room, do = _room(monkeypatch, "a", "b")
        await room.use("a", _cmd("open_url", text=YACHT_URL), _now(), do)
        page = desk.foreground()
        desk.asks[page] = "Leave site?"
        name = next(x["window"] for x in await room.windows())
        with pytest.raises(ValueError, match="Leave site"):
            await room.close(name)
        question = next(h for h, t in desk.titles.items() if t == "Leave site?")
        room.release("a")
        await room.give(name, "c")
        assert room._owner[question] == "c" and question not in room._users
        room.release("c")
        room.join("c")
        assert room._owner[question] == "c"

    asyncio.run(run())


def test_nobody_takes_the_keyboard_from_the_user_when_a_slow_program_comes_up(monkeypatch):
    async def run():
        desk, room, _ = _room(monkeypatch, "a", "b")
        chat = desk.new("MiniSkydive", pid=3)
        opening = asyncio.create_task(room.use("a", _cmd("open_app", text="Word"), _now(), _late(desk, 0.5)))
        await asyncio.sleep(0.3)
        desk.typing = True
        await asyncio.sleep(0.5)
        desk.front(chat)
        await asyncio.sleep(1)
        assert desk.foreground() == chat and not opening.done()
        desk.typing = False
        assert (await opening).ok and desk.titles[desk.foreground()] == "Word"

    asyncio.run(run())


def test_a_window_that_no_task_gets_is_not_opened_and_leads_know_the_users_own_words(tmp_path, monkeypatch):
    """What it did in the user's trial of 2026-12-27: two games, and one lead that could see only the first of them."""
    async def run():
        world = _World(tmp_path, monkeypatch)
        _games(world)
        both = "좌측에 오목 우측에 야추 띄어서 플레이를 맡아 하자"
        opens = [
            {"op": "open", "what": OMOK, "as": "a"}, {"op": "place", "window": "a", "at": [0, 0, 50, 100]},
            {"op": "open", "what": YACHT_URL, "as": "b"}, {"op": "place", "window": "b", "at": [50, 0, 50, 100]}]
        one = [*opens, {"op": "start", "title": "오목과 야추", "job": "둘 다 플레이", "window": "a"}]
        two = [*opens, {"op": "start", "title": "오목", "job": "오목 플레이", "window": "a"},
               {"op": "start", "title": "야추", "job": "야추 플레이", "window": "b"}]
        world.answers[both] = [one, two]
        await world.say(TRAVEL)
        await world.until(lambda: "조사를 맡겼어요" in world.said() and world._active_task_id is None)
        await world.say(both)
        await world.until(lambda: world.played(OMOK) and world.played(YACHT_URL))
        assert "오목과 야추" not in world.cards() and list(world.desk.titles.values()).count(OMOK) == 1
        assert "but give it to no task" in world.managers[1][2]
        lead = next(name for name, text in world.asked if name.startswith("task-") and "야추 플레이" in text)
        assert any(name == lead and both in text for name, text in world.asked)

        # The user only wants to see it: the same answer again is carried out
        world.answers = {"영상": [show := [{"op": "open", "what": "https://video.example/", "as": "v"}, {"op": "start", "title": "요약", "job": FOOD}], show]}
        await world.say("영상 띄워 놓고 요약도 해줘")
        await world.until(lambda: "요약" in world.cards() and world.desk.rect("https://video.example/"))
        await world.close()

    asyncio.run(run())


def test_the_manager_lets_the_user_finish_and_what_it_acts_on_is_in_the_history(tmp_path, monkeypatch):
    async def run():
        monkeypatch.setattr(manager, "_REST_S", 0.3)
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        logged = []
        monkeypatch.setattr(world.runtime.history, "log_user_input", lambda text, **_: logged.append(text))
        said = len(world.said())
        world.answers = {"거기 들어가서": [[{"op": "say", "text": "네, 열게요"}]], "인터넷 들어가서": [[{"op": "wait"}], [{"op": "say", "text": "무엇을 열까요?"}]]}
        world.crew.hear("인터넷 들어가서", sure=False)
        await world.until(lambda: len(world.managers) and "인터넷" in world.managers[-1][2])
        await asyncio.sleep(0.15)
        assert "무엇을 열까요?" not in world.said()[said:] and world.crew.manager.awaits_rest
        await world.until(lambda: "무엇을 열까요?" in world.said())  # nothing has followed
        assert not world.crew.manager.awaits_rest and "has not gone on" in world.managers[-1][2] and "인터넷 들어가서" in world.managers[-1][2]
        world.answers = {"그럼": [[]]}
        world.crew.hear("그럼 이만", sure=False)
        await world.until(lambda: not world.crew.deciding)
        assert logged == ["인터넷 들어가서"]  # the other one was meant for somebody else
        await world.close()

    asyncio.run(run())


def test_a_window_hidden_by_any_of_its_actions_is_shown_to_the_manager(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        monkeypatch.setattr(world.crew, "covered", lambda: [("w2", "w9")])
        tell = {"op": "tell", "task": "2", "text": "있는 창을 써"}
        world.answers = {"왜 또": [[tell], []], "계속": [[tell]]}
        await world.say("야추를 왜 또 트는 거?")
        await world.until(lambda: "w2 (behind w9)" in world.managers[-1][2] and not world.crew.deciding)
        asked = len(world.managers)
        await world.say("계속 해")  # it knows of that now
        await world.until(lambda: len(world.managers) > asked and not world.crew.deciding)
        assert len(world.managers) == asked + 1
        await world.close()

    asyncio.run(run())


def test_where_a_window_is_in_words():
    assert [_where(p) for p in ([0, 0, 50, 100], [50, 0, 50, 100], [0, 0, 100, 100], [50, 50, 50, 50], [0, 50, 100, 50], [30, 0, 40, 100], [30, 30, 40, 40],
                                    [0, 0, 75, 100], [0, 33, 100, 34], [-1, -1, 102, 104], [60, 0, 90, 100], [105, 10, 40, 60], [-100, 0, 100, 100])] == [
        "at the left", "at the right", "all over the screen", "at the lower right", "at the lower part", "in the middle", "in the middle",
        "at the left", "in the middle", "all over the screen", "at the right", "not on this screen", "not on this screen"]


def test_a_lead_stays_out_of_the_window_switcher_and_keeps_what_its_keys_have_opened(monkeypatch):
    async def run():
        desk, room, do = _room(monkeypatch, "omok", "letter")
        await room.use("omok", _cmd("open_url", text=OMOK), _now(), do)

        async def word(cmd, frame):
            desk.new("Word", pid=9)
            return ActionResult(cmd)

        await room.use("letter", _cmd("open_app", text="word"), _now(), word)

        async def nothing(cmd, frame):
            return ActionResult(cmd)

        for keys in (["alt", "tab"], ["win", "d"], ["win"], ["ctrl", "esc"], ["ctrl", "n"], ["ctrl", "shift", "n"]):
            assert (await room.use("omok", _cmd("hotkey", keys=keys), _now(), nothing)).error == _LEAVES
        assert (await room.use("omok", _cmd("hotkey", keys=["ctrl", "l"]), _now(), nothing)).ok

        async def new_document(cmd, frame):
            asyncio.get_running_loop().call_later(0.3, lambda: desk.new("Document2", pid=9))
            return ActionResult(cmd)

        assert (await room.use("letter", _cmd("hotkey", keys=["ctrl", "n"]), _now(), new_document)).ok
        await room.use("letter", _cmd("type", text="hello"), _now(), _type_into(desk))
        assert [desk.titles[h] for h in desk.typed] == ["Document2"]
        users = desk.new("the user's letter", pid=9)
        await room.use("letter", _cmd("type", text="!"), _now(), _type_into(desk))
        assert users not in desk.typed and room._owner[users] is None

    asyncio.run(run())


def _type_into(desk):
    async def do(cmd, frame):
        front = desk.foreground()
        desk.typed[front] = desk.typed.get(front, "") + cmd.args["text"]
        return ActionResult(cmd)

    return do


def test_written_work_is_closed_only_after_the_user_was_asked(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        close = {"op": "close", "window": "word", "sure": True}
        world.answers = {
            "세 줄": [[{"op": "open", "what": "Word", "as": "word"}]],
            "창 지워": [[close], [{"op": "say", "text": "적은 글이 사라지는데 닫을까요?"}]],
            "응": [[close]]}
        await world.say("워드에 세 줄 적어줘")
        await world.until(lambda: not world.crew.deciding and world.desk.rect("Word"))
        handle = next(h for h, title in world.desk.titles.items() if title == "Word")
        world.crew.room._past[handle] = _Past(typed=10)
        await world.say("워드 검한 거 창 지워")
        await world.until(lambda: "적은 글이 사라지는데 닫을까요?" in world.said() and not world.crew.deciding)
        assert world.desk.rect("Word")
        await world.say("응")
        await world.until(lambda: not world.desk.rect("Word"))
        await world.close()

    asyncio.run(run())


def test_a_television_neither_blocks_the_manager_nor_speaks_for_the_user(tmp_path, monkeypatch):
    """What the review of the second fix has found."""
    async def run():
        monkeypatch.setattr(manager, "_PATIENCE_S", 0.3)
        monkeypatch.setattr(manager, "_REST_S", 0.2)
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        show = [{"op": "open", "what": "https://video.example/", "as": "v"}, {"op": "start", "title": "요약", "job": FOOD}]
        replies = [show]

        async def manage(llm, text):
            world.managers.append((llm.name, llm.model, text))
            await asyncio.sleep(0.05)
            world.crew.hear("다음 뉴스입니다", sure=False) if len(world.managers) < 60 else None
            return {"do": replies[0]}

        world.manage, world.managers[:] = manage, []
        world.crew.hear("영상 띄워 놓고 요약도 해줘")
        await world.until(lambda: "요약" in world.cards())
        job = next(t.request for t in world.crew._tasks if t.title == "요약")
        assert "영상 띄워 놓고 요약도 해줘" in job and "다음 뉴스입니다 (perhaps not meant for you)" in job
        replies[0] = []
        await world.until(lambda: not world.crew.deciding)

        async def fails(llm, text):
            return {"do": [{"op": "wait"}]}

        world.manage = fails
        world.crew.hear("인터넷 들어가서")
        await world.until(lambda: world.crew.manager.awaits_rest)
        await world.crew.pause("user_esc")
        assert not world.crew.manager.awaits_rest  # or what is said later would be glued to that
        assert not manager.TaskManager._for_nobody([{"op": "open", "what": OMOK, "as": "a"}, {"op": "start", "window": "a"}])
        assert manager.TaskManager._for_nobody([{"op": "open", "what": OMOK}, {"op": "start", "job": "play"}]) == OMOK
        await world.close()

    asyncio.run(run())


def test_the_user_hears_how_a_task_ended_also_from_a_lead_that_forgets_to_say_it(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        act = world.act

        async def ends(llm, text, messages):
            if "조용히" in text:
                yield 'done "세 줄을 다 적었어요"'
            elif "보고하고" in text:
                yield 'say "보고: 다 됐어요"'
                yield 'done "보고까지 다 마쳤어요"'
            else:
                async for line in act(llm, text, messages):
                    yield line

        world.act = ends
        for job in ("조용히", "보고하고"):  # "REPORTS FROM": the planner of this world is content then
            world.answers = {job: [[{"op": "start", "title": job, "job": f"{job} REPORTS FROM"}]]}
            await world.say(f"{job} 해줘")
            await world.until(lambda: world.cards().get(job) == "done")
        assert [s for s in world.said() if "다 " in s] == ["[조용히] 세 줄을 다 적었어요", "[보고하고] 보고: 다 됐어요"]
        assert next(t.said for t in world.crew._tasks if t.title == "조용히") == "세 줄을 다 적었어요"
        await world.close()

    asyncio.run(run())


async def _never(*_):
    return ""


def _hands_over(world, *requests):
    """The default agent finds several tasks in these requests."""
    act = world.act

    async def splitting(llm, text, messages):
        if llm.name.startswith("s_") and any(r in text for r in requests):
            yield "hand_over"
            yield 'say "제가 할게요"'  # it has nothing to say any more
        else:
            async for line in act(llm, text, messages):
                yield line

    world.act = splitting


def test_several_things_in_one_request_go_to_the_task_manager(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        _games(world)
        _hands_over(world, GAMES)
        await world.say(GAMES)  # nothing else is going on
        await world.until(lambda: GAMES in world.cards() and world.crew.takes_requests and world.cards()[GAMES] == "stopped")
        await world.say("야추도")  # at once, so the manager gets it after the first
        await world.until(lambda: world.played(OMOK) > 2 and world.played(SNAKE) > 2)
        assert world.cards() == {GAMES: "stopped", "오목": "active", "스네이크": "active"}
        assert world.desk.rect(OMOK) == (0, 0, 200, 300) and world.desk.rect(SNAKE) == (200, 0, 400, 300)
        closed = next(d for k, d in world.sent if k == "task.outcome")
        assert (closed["outcome"], closed["reason"]) == ("superseded", "handed_over")
        news = world.managers[0][2]
        assert f"New request of the user: {GAMES}\\nNew request of the user: 야추도" in news and "the newest last:\\nnone\\n" in news  # not as if somebody were at it
        assert len([a for a in world.asked if a[0].startswith("s_")]) == 1  # the default agent is done with it
        assert "제가 할게요" not in world.said() and not [d for k, d in world.sent if k == "error"]
        assert "interrupted" not in str(world.runtime.memory.messages())

        await world.crew.stop("over")
        await world.until(lambda: not world.crew.takes_requests)
        _games(world)
        began = time.monotonic()
        await world.say(GAMES)  # the same manager once more
        await world.until(lambda: world.played(OMOK, began) and world.played(SNAKE, began))
        assert len({name for name, _, _ in world.managers}) == 1
        await world.close()

    asyncio.run(run())


def test_the_rest_of_a_request_that_was_handed_over_goes_to_the_manager(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        world.runtime.cfg.voice.wake_enabled = False

        async def speak(text):
            async def transcribe(*_):
                return SimpleNamespace(text=text, elapsed_ms=1.0)

            world.runtime.asr = SimpleNamespace(transcribe=transcribe)
            world._speech_started_at = time.monotonic()
            world._spawn_asr_job(b"", live=True)
            await asyncio.gather(*world._asr_tasks)

        _hands_over(world, "오목이랑 야추")
        world.answers = {"오목이랑 야추": [[], [{"op": "say", "text": "알겠어요"}]]}
        await speak("오목이랑 야추 해줘")
        await world.until(lambda: world.managers and not world.crew.deciding and not world.crew.takes_requests)
        await speak("오목은 왼쪽에")
        await world.until(lambda: "알겠어요" in world.said())
        assert "The whole request now: 오목이랑 야추 해줘 오목은 왼쪽에" in world.managers[-1][2]
        assert len([a for a in world.asked if a[0].startswith("s_")]) == 1
        await world.close()

    asyncio.run(run())


@pytest.mark.parametrize("source", ["schedule", "undo"])
def test_what_is_due_or_to_be_taken_back_is_not_handed_over(tmp_path, monkeypatch, source):
    """The task manager is told neither that nobody may be there nor what was done."""
    async def run():
        world = _World(tmp_path, monkeypatch)
        _hands_over(world, GAMES)
        await world._start_task(GAMES, source=source)
        await world.until(lambda: "제가 할게요" in world.said())
        assert not world.managers and len(world.cards()) == 1  # still with the default agent
        await world.close()

    asyncio.run(run())


@pytest.mark.parametrize("begun", [
    [["click 100 100"], ["hand_over"]], [["click 100 100", "hand_over"]], [['background "그리스 조사"', "hand_over"]]])
def test_a_request_is_handed_over_only_before_anything_is_done_for_it(tmp_path, monkeypatch, begun):
    async def run():
        world = _World(tmp_path, monkeypatch)
        monkeypatch.setattr(world.runtime, "_breaks_off", _never)  # else it may not even get to it
        steps = iter([*begun[:-1], [*begun[-1], 'say "하나씩 할게요"']])
        planned, orders, order = [], [], world.runtime.agents.order
        monkeypatch.setattr(world.runtime.agents, "order", lambda *job: orders.append(job) or order(*job))

        async def act(llm, text, messages):
            for line in next(steps, ['done "ok"']) if llm.name.startswith("s_") else ('say "산토리니"', 'done "ok"'):
                yield line

        async def reflect(messages):
            planned.append(str(messages[-1]["content"]))
            done = len(planned) > 1
            return LLMCallResult(content=json.dumps({"task_completed": done, "should_continue": not done, "next_action_plan": "go on"}), elapsed_ms=1.0)

        world.runtime.llm.reflect_low_thinking = reflect
        world.act = act
        await world.say("글 쓰면서 오목 둬줘")
        await world.until(lambda: "하나씩 할게요" in world.said() and planned)
        assert "do all of it yourself" in planned[0] and not world.managers  # and goes on with it
        assert list(world.cards()) == ["글 쓰면서 오목 둬줘"] and world.crew._tasks[0].lead is world.crew.default
        assert len(orders) == ("background" in str(begun))
        await world.close()

    asyncio.run(run())


def test_what_the_manager_tells_the_default_agent_does_not_come_back(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        _hands_over(world, "식당이랑 날씨도")
        world.answers = {"식당이랑 날씨도": [[{"op": "tell", "task": "1", "text": "식당이랑 날씨도"}]]}
        await world.say("식당이랑 날씨도")
        await world.until(lambda: any(text.endswith("제가 할게요") for text in world.said()))  # it was refused, so what follows it is carried out
        await world.until(lambda: not world.crew.deciding)
        assert len(_manager_hears(world, "식당이랑 날씨도")) == 1
        assert next(t for t in world.crew._tasks if t.request.startswith(TRAVEL)).lead is world.crew.default
        await world.close()

    asyncio.run(run())


def test_esc_stops_a_request_that_was_just_handed_over(tmp_path, monkeypatch):
    ais = [AIProfile(name, name, LLMConfig(model=name)) for name in ("main", "quick")]
    modes = [ModeProfile("나", "deep", "main", chosen=True), ModeProfile("반장감", "deep", "quick", use_for="정리")]

    async def run():
        world = _World(tmp_path, monkeypatch, modes, ais)
        _games(world)
        _hands_over(world, GAMES)
        choosing, manage = asyncio.Event(), world.manage

        async def slowly(llm, text):
            if llm.name.startswith("choice"):
                choosing.set()
                await asyncio.sleep(0.3)
            return await manage(llm, text)

        world.manage = slowly
        await world.say(GAMES)
        await asyncio.wait_for(choosing.wait(), 5)
        await world.handle_json(json.dumps({"type": "computer.input.nack", "data": {"scope": "user"}}))
        await asyncio.sleep(0.5)
        assert not world.crew.takes_requests and world.cards() == {GAMES: "stopped"} and not world.managers[1:]
        await world.close()

    asyncio.run(run())


def test_only_the_default_agent_is_told_of_handing_over_and_only_where_it_can(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        world.runtime.sync_target_prompt()
        assert "`hand_over`" in world.runtime.memory.system_prompt
        lead = world.crew._make_lead("task-x", None)
        assert "SEVERAL TASKS" in lead.runtime.memory.system_prompt and "`hand_over`" not in lead.runtime.memory.system_prompt
        await world.crew._dismiss(lead)
        world.runtime.cfg.agent.device_target = "android"
        world.runtime.sync_target_prompt()
        assert "SEVERAL TASKS" not in world.runtime.memory.system_prompt
        await world.close()

    asyncio.run(run())


@pytest.mark.parametrize("most, by", [(8, "helper"), (1, "helper"), (1, "task")])
def test_stopping_the_only_helper_of_a_task_ends_the_task_and_nothing_else(tmp_path, monkeypatch, most, by):
    async def run():
        world = _World(tmp_path, monkeypatch, [ModeProfile("반장", "normal", "x", chosen=True)])
        world.runtime.cfg.agent.max_tasks = most
        helpers = lambda: next(([*d["helpers"]] for k, d in reversed(world.sent) if k == "agents.working"), [])  # noqa: E731
        await world.say(TRAVEL)
        await world.until(lambda: "조사를 맡겼어요" in world.said() and world._active_task_id is None and helpers())
        (card,) = (tid for tid, rec in world._tasks.items() if rec["title"] == TRAVEL)
        assert {h["task_id"] for h in helpers()} == {card} and world.cards()[TRAVEL] == ("active" if most > 1 else "done")

        world.runtime.stop_current = stop = AsyncMock()  # what the default agent does now belongs to another request
        world._active_task_id = "99"
        if by == "task":
            await world.handle_json(json.dumps({"type": "task.dismiss", "data": {"task_id": card}}))
        else:
            for h in helpers():
                await world.handle_json(json.dumps({"type": "agents.stop", "data": {"id": h["id"]}}))
        del world.runtime.stop_current
        assert not stop.called and not helpers() and not world.runtime.agents.busy and world.cards()[TRAVEL] == "stopped"
        cards = [d for k, d in world.sent if k == "task.updated"]
        assert cards[-1]["state"] == "stopped" and {d["agent"] for d in cards} == {"반장"}
        assert not any("REPORTS FROM" in text for _, text in world.asked)
        await world.close()

    asyncio.run(run())
