"""Scheduled runs: what the user asks to have done later, or again and again."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from skydive_agent.actions.parser import LineActionParser, command_lines, match_instant_partial_prep, parse_action_line
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.runtime import SCHEDULED_RUN
from skydive_agent.api import server, skydive_session
from skydive_agent.api.server import SessionManager
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.config import LLMConfig
from skydive_agent.context import saved_notes, schedules
from skydive_agent.llm import spending
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult
from test_keep_requests import _frame
from test_saved_notes import _runtime
from test_task_crew import _World
from windows import ui_i18n

MAIL = "네이버 메일 열고 새 메일을 읽어 줘"
LIST = "## Scheduled runs"


class _Clock:
    """A Tuesday."""

    def __init__(self):
        self.now = datetime(2026, 12, 29, 14, 22, 50).timestamp()

    def __call__(self):
        return self.now

    def go(self, at):
        self.now = datetime.fromisoformat(at).timestamp()


@pytest.fixture(autouse=True)
def clock(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYDIVE_NOTES_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("SKYDIVE_TASK_ROUTES", str(tmp_path / "user" / "task_routes.jsonl"))
    monkeypatch.setattr(server, "windows_locked", lambda: False)
    monkeypatch.setattr(server, "seconds_since_input", lambda: 0.0)
    monkeypatch.setattr(schedules, "clock", clock := _Clock())
    return clock


def _next():
    return [f"{run.key} {datetime.fromtimestamp(run.due):%Y-%m-%d %H:%M:%S}" for run in schedules._runs(saved_notes._read("T")["notes"])]


# ---------------------------------------------------------------- the command and the times

@pytest.mark.parametrize("line, args", [
    (f'schedule "daily 09:00" "{MAIL}"', {"when": "daily 09:00", "text": MAIL}),
    (f"schedule “in 10m” “{MAIL}”", {"when": "in 10m", "text": MAIL}),
    ('schedule "in 10m" "\\"회의\\" 알려 줘"', {"when": "in 10m", "text": '"회의" 알려 줘'}),
    ("schedule daily 09:00", {}),
    ("unschedule T3", {"id": "T3"}),
    ('unschedule "t3"', {"id": "T3"}),
    ('schedule "daily 09:00" "읽어 줘 #1"  # every day', {"when": "daily 09:00", "text": "읽어 줘 #1"}),
    ('schedule "daily 09:00" "What\'s new"  # it\'s for later', {"when": "daily 09:00", "text": "What's new"}),
    ('schedule "daily 09:00" Slack #general 새 글 읽어 줘', {"when": "daily 09:00", "text": "Slack #general 새 글 읽어 줘"}),  # never cut short
    ('schedule "in 10m" "\\"회의\\" #3 알려 줘"', {"when": "in 10m", "text": '"회의" #3 알려 줘'}),
    ("schedule 'in 10m' 'don't forget #3 today'", {"when": "in 10m", "text": "don't forget #3 today"}),
    ("unschedule T3  # the old one", {"id": "T3"}),
    ("unschedule #3", {"id": "#3"}),
])
def test_the_commands_are_read(line, args):
    assert parse_action_line(line).args == args


def test_the_commands_are_read_in_a_plan_a_tool_call_and_over_several_lines():
    assert [cmd.verb for cmd in command_lines(f'unschedule T3\nschedule "daily 10:00" "{MAIL}"\ndone "saved"')] == ["unschedule", "schedule", "done"]

    def block(verb, **params):
        inner = "".join(f'<｜DSML｜parameter name="{k}">{v}</｜DSML｜parameter>\n' for k, v in params.items())
        return LineActionParser().feed(f'<｜DSML｜invoke name="{verb}">\n{inner}</｜DSML｜invoke>\n')[0].args

    assert block("schedule", when="daily 09:00", what=MAIL) == block("schedule", what=MAIL, when="daily 09:00") == {"when": "daily 09:00", "text": MAIL}
    assert block("unschedule", id="T3") == {"id": "T3"}
    assert LineActionParser().feed('schedule "in 10m" "첫 줄\n둘째 줄"\n')[0].args["text"] == "첫 줄\n둘째 줄"


@pytest.mark.parametrize("when, first, then", [
    ("2026-12-30 09:00", "2026-12-30 09:00:00", None),
    ("2026-12-30T09:00:00", "2026-12-30 09:00:00", None),
    ("in 10m", "2026-12-29 14:32:50", None),
    ("in 1h 30min", "2026-12-29 15:52:50", None),
    ("daily 09:00", "2026-12-30 09:00:00", "2026-12-31 09:00:00"),
    ("Daily 14:30", "2026-12-29 14:30:00", "2026-12-30 14:30:00"),
    ("mon,wed 18:30", "2026-12-30 18:30:00", "2027-01-04 18:30:00"),
    ("Tuesday 9:00", "2027-01-05 09:00:00", "2027-01-12 09:00:00"),
    ("every 2h", "2026-12-29 16:22:50", "2026-12-29 18:22:50"),
])
def test_when_it_runs_in_local_time(clock, when, first, then):
    shown = schedules.add(when, MAIL)
    assert shown.startswith(first[:16]) and shown.endswith(MAIL) and _next() == [f"T1 {first}"] and not schedules.due()
    clock.go(first)
    clock.now += 40  # it had to wait a little, which must not move the next time
    [run] = schedules.due()
    assert schedules.take(run) and not schedules.take(run) and not schedules.due()
    assert _next() == ([f"T1 {then}"] if then else [])


@pytest.mark.parametrize("when", [
    "2026-12-29 14:22", "2026-02-30 09:00", "25:00", "daily 25:00", "daily", "monthly 09:00", "every 1 month", "every 30s", "in 0m", "in a while", "",
])
def test_a_time_that_cannot_be_is_refused(when):
    with pytest.raises(ValueError):
        schedules.add(when, MAIL)
    assert not schedules.prompt()


def test_the_same_is_kept_once_and_there_is_an_end(clock, monkeypatch):
    monkeypatch.setattr(schedules, "_MAX", 2)
    for what in (MAIL, MAIL, "물 마시라고 알려 줘"):
        schedules.add("daily 09:00", what)
    with pytest.raises(ValueError, match="already"):
        schedules.add("daily 09:00", "하나 더")
    monkeypatch.setattr(schedules, "_MAX", 3)
    schedules.add("in 10m", "창문 닫기")
    clock.now += 5
    schedules.add("in 10m", "창문 닫기")  # the AI repeats itself
    assert len(_next()) == 3 and schedules.remove("T3")
    monkeypatch.setattr(schedules, "_MAX", 2)
    assert schedules.remove("T2").endswith("물 마시라고 알려 줘") and [line[:4] for line in _next()] == ["T1 2"]
    schedules.add("daily 10:00", "하나 더")
    assert _next()[1].startswith("T4 ")  # never a number again that the conversation may still mention


def test_nine_stays_nine_when_the_clocks_change(tmp_path):
    """In a process of its own: Python on Windows cannot change its time zone while it runs."""
    code = """if True:
        from datetime import datetime as d
        from skydive_agent.context import schedules as s
        def times(when, start, n):
            s.clock = lambda now=d.fromisoformat(start).timestamp(): now
            out, after = [], s.clock()
            for _ in range(n):
                due = s._next(when, after)
                out.append((d.fromtimestamp(due).strftime("%d %H:%M"), round((due - after) / 3600, 1)))
                after = due
            return out
        assert times("daily 09:00", "2026-03-07 09:00", 2) == [("08 09:00", 23.0), ("09 09:00", 24.0)], times("daily 09:00", "2026-03-07 09:00", 2)
        assert times("daily 02:30", "2026-03-07 02:30", 2) == [("08 03:30", 24.0), ("09 02:30", 23.0)]  # there is no 02:30
        assert times("daily 01:30", "2026-10-31 01:30", 2) == [("01 01:30", 24.0), ("02 01:30", 25.0)]  # there are two 01:30
        assert times("every 12h", "2026-03-07 21:00", 2) == [("08 10:00", 12.0), ("08 22:00", 12.0)]
        s.clock = lambda: d.fromisoformat("2026-11-01 01:55").timestamp()  # five minutes before it is one o'clock again
        s.add("in 10m", "x")
        s.clock = lambda now=s.clock() + 599: now
        assert not s.due()
        s.clock = lambda now=s.clock() + 1: now
        assert s.due()
    """
    env = {**os.environ, "TZ": "EST5EDT", "SKYDIVE_NOTES_DIR": str(tmp_path), "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert done.returncode == 0, done.stderr


# ---------------------------------------------------------------- the AI

def test_only_windows_is_told_of_it_and_an_empty_list_adds_nothing(tmp_path):
    for target in ("macos", "linux", "android"):
        assert "schedule" not in build_system_prompt(target)
    assert '     schedule "WHEN" "WHAT"' in build_system_prompt("windows") and not schedules.prompt()
    rt, _, _ = _runtime(tmp_path)
    before = rt._system_prompt()
    assert LIST not in before
    schedules.add("daily 09:00", MAIL)
    schedules.add("in 10m", "물 마시라고 알려 줘")
    assert rt._system_prompt().removeprefix(before) == schedules.prompt()
    assert schedules.prompt().endswith(f"- T1 daily 09:00: {MAIL}\n- T2 2026-12-29 14:32: 물 마시라고 알려 줘")


def test_the_ai_saves_it_and_the_user_sees_when_it_runs(tmp_path):
    async def run():
        rt, llm, shown = _runtime(tmp_path, f'schedule "daily 09:00" "{MAIL}"\ndone "saved"\n', 'unschedule T1\nschedule "daily 10:00" "메일"\ndone "saved"\n')
        assert (await rt.submit_text("매일 아침 9시에 새 메일을 읽어 줘"))["status"] == "completed"
        assert shown == [f"⏰ 2026-12-30 09:00 (daily 09:00) · {MAIL}"] and not llm.checks and len(llm.prompts) == 1
        assert f"({time.strftime('%A')})" in llm.prompts[0]  # or "on Friday" could not be worked out
        await rt.submit_text("아니다, 10시로 바꿔")
        assert LIST in llm.systems[1] and shown[1:] == [f"🗑️ daily 09:00: {MAIL}", "⏰ 2026-12-30 10:00 (daily 10:00) · 메일"]
        assert f"({time.strftime('%A')})" in llm.prompts[1]
        await rt.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("source, kept", [("text", 1), ("task manager", 1), ("schedule", 0), ("agents", 0)])
def test_only_a_request_of_the_user_can_schedule(tmp_path, source, kept):
    async def run():
        rt, llm, shown = _runtime(tmp_path, f'schedule "in 10m" "{MAIL}"\n', 'done "ok"\n')
        await rt.submit_text("보고서", source=source)
        assert len(saved_notes._read("T")["notes"]) == len(shown) == kept
        assert kept or "only when the user asks for it" in str(llm.prompts + llm.checks + rt.memory.messages())
        await rt.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("said, opens", [
    ("in 10 minutes open youtube", False), ("open youtube tomorrow at 9", False), ("every morning open youtube", False),
    ("in half an hour launch chrome", False), ("10分钟后打开b站", False), ("明天九点打开浏览器", False), ("10분 뒤에 유튜브 열어 줘", False),
    ("open youtube now", True), ("打开b站", True), ("유튜브 열어 줘", True),
    *((later, False) for later in (
        "at nine open YouTube|at noon open the calculator|on Friday at nine open YouTube|next Monday open YouTube|this evening open YouTube"
        "|later today open YouTube|after lunch open Chrome|when I say hi open Chrome|remind me to open YouTube|open YouTube at nine"
        "|十分钟之后打开油管|后天打开浏览器|下周一打开浏览器|晚上打开油管|每个星期一打开浏览器|提醒我打开浏览器|一会儿打开油管|유튜브 열어 줘 10분 뒤에").split("|")),
    *((now, True) for now in (
        "I want to open YouTube|Let's open YouTube|let’s go to YouTube|Can you please open YouTube|Could you open Chrome for me|Hey Skydive! Open YouTube"
        "|Okay so open YouTube|Go ahead and open YouTube|I'd like you to open the calculator|open YouTube and play jazz|帮我打开浏览器然后|打开B站看个视频"
        "|把浏览器打开|请帮我把油管打开|我想打开油管|你能打开油管吗|麻烦你打开油管|用浏览器打开油管|打开 Safari 再打开微信|现在打开油管").split("|")),
])
def test_what_is_for_later_does_not_open_while_it_is_said(said, opens):
    assert (match_instant_partial_prep(said, target="windows") is not None) is opens
    assert match_instant_partial_prep(said, target="macos") is not None or said.startswith("10분")  # which cannot schedule


def test_what_only_mentions_opening_opens_nothing():
    for said in ("유튜브 켜는 거 내일 아침으로 예약해 줘", "유튜브 열어 주는 걸로 매일 아침 예약해 줘", "크롬 열어 달라고 9시에 알려 줘", "크롬 켜 두는 거 알림 맞춰 줘"):
        assert match_instant_partial_prep(said, target="windows") is None, said
    for said in ("유튜브 열어 줘", "유튜브 열어 달라", "크롬 켜", "크롬 켜 주실래요?", "크롬 열고 KTX 예약해 줘", "유튜브 켜 놔"):
        assert match_instant_partial_prep(said, target="windows") is not None, said
    saved_notes.save_quick_opens(["my chat"], "https://chat.example")  # the user's own names as well
    assert match_instant_partial_prep("please open my chat", target="windows") and not match_instant_partial_prep("at nine open my chat", target="windows")


def test_a_realtime_model_is_told_and_the_user_sees_only_what_is_done(tmp_path, monkeypatch):
    async def run():
        manager, [app], _ = _manager(tmp_path)
        said = []

        class _Bridge:
            async def submit_text(self, text, title=None):
                said.append((text, title))

        monkeypatch.setattr(app, "_realtime_active", lambda: True)
        monkeypatch.setattr(app, "_ensure_realtime_bridge", _Bridge)
        await app.run_scheduled(MAIL)
        assert said == [(f"{SCHEDULED_RUN}: {MAIL}", f"⏰ {MAIL}")]

    asyncio.run(run())


# ---------------------------------------------------------------- when it is due

class _App(SkydiveAppSession):
    """A connected app that notes what it would have been told."""

    def __init__(self, manager, rt):
        super().__init__(None, rt)
        self.mode, self.sent = "drive", []
        self.runtime.executor = rt.executor
        self.runtime.sync_target_prompt()
        manager.register_app_session(self)

    async def emit(self, kind, **data):
        self.sent.append((kind, data))

    def titles(self):
        return [data["title"] for kind, data in self.sent if kind == "task.updated" and data["state"] == "active"]

    def told(self):
        return [data["what"] for kind, data in self.sent if kind == "error" and data["code"] == "schedule_undone"]

    async def finish(self):
        if self.runtime._active_task is not None:
            await self.runtime._active_task
        await asyncio.sleep(0)


def _manager(tmp_path, *actions, apps=1):
    rt, llm, _ = _runtime(tmp_path, *actions)
    rt.cfg.agent.auto_capture_screen = False
    manager = SessionManager(rt)
    return manager, [_App(manager, rt) for _ in range(apps)], llm


async def _tick(manager):
    """As the server does every second."""
    manager._quiet_since -= 1.0
    await manager.run_due()


def test_it_runs_once_and_never_as_if_the_user_had_said_it_again(tmp_path, clock):
    schedules.add("in 10m", MAIL)

    async def run():
        manager, (old, app), llm = _manager(tmp_path, 'say "새 메일 없음"\ndone "ok"\n', apps=2)
        app.runtime.cfg.context.keep_requests = app._keep_requests = True
        await _tick(manager)
        assert not app.sent
        clock.go("2026-12-29 14:32:55")
        await asyncio.gather(_tick(manager), _tick(manager))
        await app.finish()
        await _tick(manager)
        assert app.titles() == [f"⏰ {MAIL}"] and not old.sent and len(llm.prompts) == 1 and not app.told()
        assert f"{SCHEDULED_RUN} (schedule): {MAIL}" in llm.prompts[0] and "User request" not in llm.prompts[0]
        assert LIST not in llm.systems[0]  # a single one is over once it has begun
        assert app._requests_task is None  # and costs no AI call to look for standing requests in it
        digest = app.runtime.history.build_startup_digest()
        assert f"Scheduled run: {MAIL} -> Assistant: 새 메일 없음" in digest and "User:" not in digest
        assert MAIL[:20] not in app.runtime.history.session_index()

    asyncio.run(run())


def test_the_second_request_of_a_conversation_is_not_the_users_either(tmp_path, clock):
    async def run():
        manager, [app], llm = _manager(tmp_path)
        await app._start_task("안녕", source="text")
        await app.finish()
        schedules.add("daily 14:30", MAIL)
        clock.go("2026-12-29 14:30:01")
        await _tick(manager)
        await app.finish()
        assert f"{SCHEDULED_RUN} (schedule): {MAIL}" in llm.prompts[1] and _next() == ["T1 2026-12-30 14:30:00"]

    asyncio.run(run())


def test_what_was_missed_is_not_done_late_but_the_user_hears_of_a_single_one(tmp_path, clock, monkeypatch):
    schedules.add("in 10m", "물 마시라고 알려 줘")
    schedules.add("daily 14:30", MAIL)
    clock.go("2026-12-31 08:00")  # the app was closed, or the PC asleep

    async def run():
        manager, [app], llm = _manager(tmp_path)
        monkeypatch.setattr(server, "seconds_since_input", lambda: 60.0)
        await _tick(manager)
        await _tick(manager)
        assert _next() == ["T1 2026-12-29 14:32:50", "T2 2026-12-31 14:30:00"] and not app.sent  # nobody is there to read it
        monkeypatch.setattr(server, "seconds_since_input", lambda: 0.0)
        await _tick(manager)
        await _tick(manager)
        assert app.told() == ["2026-12-29 14:32 물 마시라고 알려 줘"] and not app.titles() and not llm.prompts
        assert _next() == ["T2 2026-12-31 14:30:00"]
        assert "물 마시라고 알려 줘" in str(app.runtime.memory.messages())  # for "then tell me now"

    asyncio.run(run())


def test_ten_minutes_late_is_not_missed(tmp_path, clock):
    schedules.add("in 10m", MAIL)
    clock.go("2026-12-29 14:42:50")

    async def run():
        manager, [app], _ = _manager(tmp_path)
        await _tick(manager)
        await app.finish()
        assert app.titles() == [f"⏰ {MAIL}"]

    asyncio.run(run())


def test_it_waits_for_what_runs_however_long_but_not_through_a_sleep_of_the_pc(tmp_path, clock):
    schedules.add("in 10m", MAIL)
    schedules.add("in 10m", "잊은 일")
    schedules.add("in 10m", "물 마시라고 알려 줘")

    async def run():
        manager, [app], llm = _manager(tmp_path, "hang")
        await app._start_task("오목 두자", source="text")
        while not llm.prompts:
            await asyncio.sleep(0.01)
        for minute in range(30, 60, 9):
            clock.go(f"2026-12-29 14:{minute}:00")
            await _tick(manager)
        assert app.titles() == ["오목 두자"] and len(_next()) == 3
        schedules.remove("T2")  # while it waits
        await app.runtime.stop_current("user_stop")
        for text in (MAIL, "물 마시라고 알려 줘"):  # one after the other
            await _tick(manager)
            assert app.titles()[-1] == f"⏰ {text}"
            await app.finish()
        await _tick(manager)
        assert len(app.titles()) == 3 and not _next() and not app.told()

        schedules.add("in 10m", MAIL)
        app._asr_in_flight = 1  # the user is speaking
        clock.now += 601
        await _tick(manager)
        clock.now += 3600  # the PC was asleep
        app._asr_in_flight = 0
        await _tick(manager)
        await _tick(manager)
        assert len(app.titles()) == 3 and len(app.told()) == 1

    asyncio.run(run())


@pytest.mark.parametrize("busy", [
    lambda s: setattr(s, "_active_task_id", "1"),
    lambda s: setattr(s, "_enroll", asyncio.Queue()),
    lambda s: s._pending.update(question=None),
    lambda s: setattr(s, "_requests_task", asyncio.create_task(asyncio.sleep(1))),
    lambda s: setattr(s, "mode", "dry-run"),
    lambda s: setattr(s.runtime, "agents", SimpleNamespace(busy=True)),
])
def test_it_interrupts_nothing(tmp_path, clock, busy):
    schedules.add("in 10m", MAIL)

    async def run():
        manager, [app], _ = _manager(tmp_path)
        busy(app)
        clock.now += 601
        await _tick(manager)
        assert not app.titles() and len(_next()) == 1

    asyncio.run(run())


def realtime(app):
    """The bridge of `app` to an OpenAI Realtime model, what it sends there, and a way to let events come in."""
    app.runtime.cfg.llm = LLMConfig(base_url="wss://api.openai.com/v1/realtime", model="gpt-realtime-2.1")
    bridge, sent = app._ensure_realtime_bridge(), []

    async def send(raw):
        sent.append(json.loads(raw)["type"])

    async def execute(cmd, _frame):
        return ActionResult(cmd)

    async def hears(*events):
        async def stream():
            for event in events:
                yield json.dumps(event)

        await bridge._consume_openai_realtime(stream())
        await asyncio.sleep(0.02)

    bridge.provider, bridge.ensure_connected, bridge._ws = "openai_realtime", AsyncMock(return_value=True), SimpleNamespace(send=send)
    bridge._execute_action, bridge._capture_fresh = execute, AsyncMock(return_value=None)
    return bridge, sent, hears


SPEAKS = {"type": "input_audio_buffer.speech_started"}


def answered(said, line):
    return ({"type": "conversation.item.input_audio_transcription.completed", "transcript": said},
            {"type": "response.text.delta", "delta": f"{line}\n"}, {"type": "response.done", "response": {"status": "completed"}})


def test_it_does_not_begin_while_the_user_speaks_to_a_realtime_model(tmp_path, clock):
    schedules.add("in 10m", MAIL)

    async def run():
        manager, [app], _ = _manager(tmp_path)
        bridge, _, hears = realtime(app)
        worker = asyncio.create_task(bridge._action_worker_loop())
        clock.now += 601
        await hears(SPEAKS, {"type": "response.done", "response": {"status": "cancelled"}})  # the end of the answer they speak into
        await _tick(manager)
        assert not app.titles() and len(_next()) == 1
        await hears(*answered("메모장 열어 줘", 'done "ok"'))
        await _tick(manager)
        assert app.titles() == ["메모장 열어 줘", f"⏰ {MAIL}"]
        await bridge.cancel_current()

        async def gemini(*events):
            async def stream():
                for event in events:
                    yield json.dumps({"serverContent": event})

            await bridge._consume_gemini_live(stream())

        for heard in ({"inputTranscription": {"text": "메모"}}, {"interrupted": True}):
            assert app._realtime is bridge and not bridge.hears_user
            await gemini(heard)
            assert bridge.hears_user and not app.at_rest
            await gemini({"turnComplete": True})
        bridge._heard_at = time.monotonic() - 31  # an answer that never came
        assert not bridge.hears_user
        worker.cancel()

    asyncio.run(run())


def test_nothing_happens_while_the_screen_is_locked(tmp_path, clock, monkeypatch):
    schedules.add("in 10m", MAIL)
    clock.go("2026-12-29 14:33:00")
    monkeypatch.setattr(server, "windows_locked", lambda: True)

    async def run():
        manager, [app], _ = _manager(tmp_path)
        await _tick(manager)
        clock.go("2026-12-29 15:00:00")
        await _tick(manager)
        assert not app.sent and len(_next()) == 1
        monkeypatch.setattr(server, "windows_locked", lambda: False)
        await _tick(manager)
        await _tick(manager)
        assert app.told() == [f"2026-12-29 14:32 {MAIL}"] and not app.titles()

    asyncio.run(run())


def test_the_user_hears_later_what_was_not_done_because_nobody_answered(tmp_path, clock, monkeypatch):
    schedules.add("in 10m", "엄마에게 도착했다고 보내 줘")
    clock.now += 601

    async def run():
        manager, [app], _ = _manager(tmp_path, "click 5 5\n", 'done "not sent"\n')
        execute = app.runtime.executor.execute

        async def refuse(cmd, frame):
            res = await execute(cmd, frame)
            if cmd.verb == "click":
                return replace(res, ok=False, error="nobody answered, do not do it in another way")
            return res

        app.runtime.executor.execute = refuse
        monkeypatch.setattr(server, "seconds_since_input", lambda: 60.0)
        for _ in range(3):
            await _tick(manager)
            await app.finish()
        assert app.undone and not app.told()
        manager.unregister_app_session(app.session_id)  # the PC goes to sleep, and the app connects again
        app = _App(manager, manager.base)
        monkeypatch.setattr(server, "seconds_since_input", lambda: 0.0)
        await _tick(manager)
        await _tick(manager)
        assert app.told() == ["엄마에게 도착했다고 보내 줘"]

    asyncio.run(run())
    for lang in ("en", "ko", "zh-CN"):
        assert ui_i18n.tr(lang, "msg_schedule_undone", what=MAIL).endswith(MAIL)


@pytest.mark.parametrize("why", ["shell", "limit", "network"])
def test_the_user_hears_later_of_everything_that_kept_it_from_being_done(tmp_path, clock, monkeypatch, why):
    schedules.add("in 10m", "임시 파일을 지워 줘")
    monkeypatch.setattr(skydive_session, "_ANSWER_S", 0.05)  # nobody answers

    async def run():
        rt, llm, _ = _runtime(tmp_path, 'escalate "delete them"\n', 'done "not deleted"\n', allow_slow_bash=True)
        rt.cfg.agent.auto_capture_screen = False
        manager = SessionManager(rt)
        app = _App(manager, rt)
        app.runtime.ask_user = lambda *a: app.ask_user(app.crew.default, *a)
        plans = [{"task_completed": False, "should_continue": True, "next_action_plan": "run_bash del C:\\x\\*.tmp"},
                 {"task_completed": True, "should_continue": False, "next_action_plan": ""}]

        async def reflect(_messages):
            return LLMCallResult(content=json.dumps(plans.pop(0)), elapsed_ms=1.0)

        async def unreachable(_messages):
            raise OSError("no network")
            yield

        llm.reflect_low_thinking = reflect
        if why == "network":
            llm.stream_fast_action = unreachable
        if why == "limit":
            app.runtime.cfg.llm = LLMConfig(base_url="https://api.openai.com/v1", model="gpt-4.1")
            monkeypatch.setattr(spending.Budget, "_spent", lambda *_: (5.02, True))
        monkeypatch.setattr(server, "seconds_since_input", lambda: 60.0)
        clock.now += 601
        for _ in range(3):
            await _tick(manager)
            await app.finish()
        asked = [data["question"] for kind, data in app.sent if kind == "confirm.request"]
        assert len(asked) == (why != "network") and not _next() and not app.told()
        monkeypatch.setattr(server, "seconds_since_input", lambda: 0.0)
        for _ in range(3):
            await _tick(manager)
        assert app.told() == ["임시 파일을 지워 줘"]

    asyncio.run(run())


def test_what_fails_after_a_run_or_in_another_task_is_not_held_against_it(tmp_path, clock, monkeypatch):
    schedules.add("in 10m", MAIL)
    monkeypatch.setattr(skydive_session, "_ANSWER_S", 0.05)

    async def run():
        manager, [app], llm = _manager(tmp_path, 'done "ok"\n')
        ask, asked = app.ask_user, []

        async def during(*_):
            asked.append(await ask(SimpleNamespace(name="task-1", runtime=app.runtime), "delete", "del a.txt"))  # that of another task

        reply = llm.stream_fast_action

        async def stream(messages):
            await during()
            async for part in reply(messages):
                yield part

        llm.stream_fast_action = stream
        clock.now += 601
        await _tick(manager)
        await app.finish()
        assert app.titles() == [f"⏰ {MAIL}"] and asked == [None]

        async def unreachable(_messages):
            raise OSError("no network")
            yield

        llm.stream_fast_action = unreachable
        await app.runtime.submit_screen_watch(_frame(), wait=True)
        assert "no network" in str(app.sent) and not app.undone

    asyncio.run(run())


def test_what_could_not_be_told_or_begun_since_the_app_was_just_leaving_is_told_to_the_next_one(tmp_path, clock):
    for minutes, what in ((10, "첫째"), (11, "둘째"), (40, MAIL)):
        schedules.add(f"in {minutes}m", what)

    async def run():
        manager, [app], llm = _manager(tmp_path)

        async def gone(*_, **__):
            raise RuntimeError("the connection is closed")

        app.undone = ["보고서"]
        for now in ("2026-12-29 14:50", "2026-12-29 15:03"):  # too late for the first two, and in time for the last
            clock.go(now)
            app.emit = gone
            for _ in range(2):
                with contextlib.suppress(RuntimeError):
                    await _tick(manager)
            manager.unregister_app_session(app.session_id)
            app = _App(manager, manager.base)
        assert not _next() and not llm.prompts
        await _tick(manager)
        await _tick(manager)
        [told] = app.told()
        assert sorted(told.split("\n")) == sorted(["보고서", "2026-12-29 14:32 첫째", "2026-12-29 14:33 둘째", f"2026-12-29 15:02 {MAIL}"])

    asyncio.run(run())


def test_with_several_tasks_at_once_it_waits_for_all_of_them(tmp_path, monkeypatch, clock):
    schedules.add("in 10m", "저녁 메뉴 알려 줘")

    async def run():
        world = _World(tmp_path, monkeypatch)
        manager = SessionManager(world.base_runtime)
        manager.register_app_session(world)
        world.runtime._keeps_routes = True
        await world.say("그리스 여행 계획 짜줘")  # its helpers work on in the background
        await world.until(lambda: len([1 for name, _ in world.asked if name.startswith("helper")]) == 2 and world.runtime.is_idle)
        clock.now += 601
        await _tick(manager)
        assert not any("⏰" in title for title in world.cards())
        world.researched.set()
        await world.until(lambda: world.at_rest)
        await _tick(manager)
        await world.until(lambda: "⏰ 저녁 메뉴 알려 줘" in world.cards())
        assert not _next() and LIST not in world.runtime.memory.system_prompt
        await world.close()

    asyncio.run(run())


def test_the_server_looks_every_second(tmp_path, monkeypatch):
    monkeypatch.setattr(schedules, "clock", time.time)
    rt, llm, _ = _runtime(tmp_path, 'say "메일 없음"\ndone "ok"\n')
    monkeypatch.setattr(SkydiveAppSession, "_capture_local_target", lambda *_, **how: _frame())  # never the real screen
    with TestClient(server.create_app(runtime=rt)) as client, client.websocket_connect("/v1/session") as ws:
        ws.send_json({"type": "session.create", "data": {"mode": "drive"}})
        schedules.add("in 1s", MAIL)
        while (event := ws.receive_json())["type"] != "task.updated":
            pass
        assert event["data"]["title"] == f"⏰ {MAIL}" and not _next()
