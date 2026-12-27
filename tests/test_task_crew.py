"""Several tasks of the user at the same time: a task manager, a lead for each task, and one mouse for all of them."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from skydive_agent.agent_screen.shared import _MOVED, _TAKEN, _USERS, UsersRoom
from skydive_agent.agent_screen.worker import Window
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
        self.typing = False

    def new(self, title, rect=(0, 0, *SIZE), pid=1):
        handle = self.add(pid=pid, rect=rect)
        self.titles[handle] = title
        return handle

    def title(self, handle):
        return self.titles.get(handle, "")

    def area(self):
        return (0, 0, *SIZE)

    def user_is_typing(self):
        return self.typing

    def place(self, handle, rect):
        self.front(handle)
        x = self.open[0]
        self.open[0] = Window(handle, x.pid, x.parent, rect)
        return rect

    def close(self, handle):
        self.open = [x for x in self.open if x.handle != handle]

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
        rt.cfg.agent.modes, rt.cfg.agent.profiles = list(modes), list(profiles)
        monkeypatch.setattr("skydive_agent.agent.team._SETTLE_MS", 0)
        monkeypatch.setattr(task_crew, "UsersDesk", lambda: self.desk)
        monkeypatch.setattr(task_crew, "make_platform_executor", lambda **_: self)
        monkeypatch.setattr("skydive_agent.agent_screen.shared.win.open_in_new_window", self._browser)
        monkeypatch.setattr("skydive_agent.agent_screen.shared._REDRAW_S", 0.02)
        super().__init__(None, rt, _Screen(), _Web())
        self.mode = "drive"
        self.runtime.cfg.agent.fast_burst_max_steps = 4

    latest_app_frame = property(lambda self: self.desk.picture(), lambda self, _: None)

    def _browser(self, url):
        self.desk.new(url)
        return True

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
        await world.until(lambda: not food.lead.working)
        assert food.lead.runtime.agents.busy and world.runtime.agents.busy
        assert world.cards() == {TRAVEL: "active", "맛집": "active"}  # it goes on, although its lead only waits
        world.eaten.set()
        await world.until(lambda: world.cards()["맛집"] == "done")
        assert at_work() == (2, 2)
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
        assert "The whole request now: 메모장도 하나 열고 거기에 점수 적어줘" in world.managers[-1][2]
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
        assert await room.place(names["a"], [0, 0, 50, 100]) == [0, 0, 50, 100]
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
        await room.close(names["b"])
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
