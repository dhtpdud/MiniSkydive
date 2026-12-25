"""Ongoing requests ("subtitle every English line") that outlive a restart: the `keep_requests` option."""
from __future__ import annotations

import asyncio
import json
from io import BytesIO

import pytest
from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame

SUBTITLES = "영어 대사마다 자막 달아줘"


def _frame(shade=0):
    buf = BytesIO()
    Image.new("RGB", (320, 200), (shade, 40, 60)).save(buf, "JPEG")
    return ScreenFrame(jpeg_bytes=buf.getvalue(), width=320, height=200, seq=1)


class _LLM:
    """Answers every action prompt with `action`, and every question about standing requests with `standing`."""
    last_ttft_ms = 1.0

    def __init__(self, action='caption "자막"\ndone "ok"\n', standing=(SUBTITLES,)):
        self.action, self.standing, self.last_usage = action, list(standing), {}
        self.asked, self.prompts, self.remaining = 0, [], []
        self.gate: asyncio.Event | None = None

    async def stream_fast_action(self, messages):
        self.prompts.append(json.dumps(messages, ensure_ascii=False))
        yield self.action

    async def reflect_low_thinking(self, messages):
        text = str(messages[-1]["content"])
        if "standing_requests" in text:
            self.asked += 1
            if self.gate:
                await self.gate.wait()
            reply = self.standing if isinstance(self.standing, str) else json.dumps({"standing_requests": self.standing})
        elif "LOW_THINK_STATE_CLEANUP" in text:
            reply = json.dumps({"resolved_items": [], "remaining_active_watches": self.remaining,
                                "should_keep_watching": bool(self.remaining)})
        else:
            reply = json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""})
        return LLMCallResult(content=reply, elapsed_ms=1.0)


class _WS:
    async def send_text(self, _raw):
        pass


def _base(tmp_path, llm, keep):
    cfg = AppConfig(vad=VADConfig(backend="energy"),
                    agent=AgentConfig(dry_run=True, proactive_screen_watch=True, post_action_settle_ms=0,
                                      watch_post_action_cooldown_s=0.0))
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.keep_requests = keep
    return SkyDiveRuntime(cfg, llm=llm, asr=MockASR())


def _launch(tmp_path, llm, keep=True):
    """A fresh start of the app on the same folder."""
    base = _base(tmp_path, llm, keep)
    session = SkydiveAppSession(_WS(), base)
    session.latest_app_frame = _frame()  # never the real screen
    session._frame_ready.set()
    session.runtime.executor = base.executor
    return session


async def _ask(session, text):
    await session._start_task(text, source="text")
    await session.runtime._active_task
    if session._requests_task is not None and session.runtime.llm.gate is None:
        await session._requests_task


def _saved(tmp_path):
    return HistoryStore(tmp_path, session_id="desktop").load_standing_requests()


@pytest.mark.parametrize("action", ['caption "자막"\ndone "ok"\n', "click 10 10\ndone \"ok\"\n"])
def test_an_ongoing_request_carries_on_after_a_restart_until_the_user_ends_it(tmp_path, action):
    async def run():
        llm = _LLM(action)
        first = _launch(tmp_path, llm)
        turns = first.runtime.memory.stats()["kept_turns"]
        await _ask(first, SUBTITLES)
        assert llm.asked == 1 and _saved(tmp_path) == [SUBTITLES]
        assert "standing_requests" not in json.dumps(first.runtime.memory.messages(), ensure_ascii=False)
        assert first.runtime.memory.stats()["kept_turns"] > turns
        await first.runtime.aclose()
        assert _saved(tmp_path) == [SUBTITLES]  # quitting is not cancelling

        llm = _LLM()
        second = _launch(tmp_path, llm)
        assert second.runtime._active_watch_items == [SUBTITLES]
        await second.runtime.submit_screen_watch(_frame(200), change_ratio=0.5, wait=True)
        assert "Active pending watches/tasks" in llm.prompts[-1] and SUBTITLES in llm.prompts[-1]
        llm.standing = []
        await _ask(second, "자막 그만")  # an ordinary request also knows what is still in force
        assert "STANDING REQUESTS FROM BEFORE THIS LAUNCH" in llm.prompts[-1]
        assert _saved(tmp_path) == [] and second.runtime._active_watch_items == []
        assert _launch(tmp_path, _LLM()).runtime._active_watch_items == []

    asyncio.run(run())


def test_switched_off_it_asks_and_saves_nothing(tmp_path):
    async def run():
        llm = _LLM()
        session = _launch(tmp_path, llm, keep=False)
        await _ask(session, SUBTITLES)
        assert llm.asked == 0 and session._requests_task is None and _saved(tmp_path) == []

    asyncio.run(run())


@pytest.mark.parametrize("stop", ["user_stop", "user_esc", "nack:user"])
def test_stopping_forgets_the_requests_even_while_the_model_is_still_asked(tmp_path, stop):
    async def run():
        llm = _LLM()
        session = _launch(tmp_path, llm)
        await _ask(session, SUBTITLES)
        llm.gate = asyncio.Event()
        await _ask(session, "선택한 이유도 말해줘")
        pending = session._requests_task
        await asyncio.sleep(0)
        assert llm.asked == 2 and not pending.done()
        await session.runtime.stop_current(reason=stop)
        llm.gate.set()
        await asyncio.gather(pending, return_exceptions=True)
        assert pending.cancelled() and session.runtime._active_watch_items == [] and _saved(tmp_path) == []

    asyncio.run(run())


def test_fast_subtitles_neither_hold_up_nor_repeat_the_question(tmp_path):
    async def run():
        llm = _LLM()
        llm.gate = asyncio.Event()
        session = _launch(tmp_path, llm)
        await _ask(session, SUBTITLES)
        pending = session._requests_task
        for shade in (100, 200):
            await session.runtime.submit_screen_watch(_frame(shade), change_ratio=0.5, wait=True)
        assert session._requests_task is pending and not pending.done() and llm.asked == 1
        llm.gate.set()
        await pending
        assert _saved(tmp_path) == [SUBTITLES]
        await session.runtime.submit_screen_watch(_frame(50), change_ratio=0.5, wait=True)
        assert llm.asked == 1

        llm.action, llm.standing = 'click 10 10\ndone "closed"\n', []  # may have finished a one-time request
        await session.runtime.submit_screen_watch(_frame(150), change_ratio=0.5, wait=True)
        await session._requests_task
        assert llm.asked == 2 and _saved(tmp_path) == []

    asyncio.run(run())


@pytest.mark.parametrize("reply", ["{}", "sorry", '{"standing_requests": "x"}'])
def test_an_unusable_answer_keeps_the_previous_list(tmp_path, reply):
    async def run():
        llm = _LLM()
        session = _launch(tmp_path, llm)
        await _ask(session, SUBTITLES)
        llm.standing = reply
        await _ask(session, "지금 몇 시야")
        assert session.runtime._active_watch_items == _saved(tmp_path) == [SUBTITLES]

    asyncio.run(run())


def test_a_restored_one_time_alert_is_resolved_without_a_new_request(tmp_path):
    async def run():
        HistoryStore(tmp_path, session_id="desktop").save_standing_requests(["다운로드가 끝나면 알려줘"])
        llm = _LLM('say "다운로드가 끝났어요"\ndone "alerted"\n')
        session = _launch(tmp_path, llm)
        await session.runtime.submit_screen_watch(_frame(200), change_ratio=0.5, wait=True)
        assert session.runtime._active_watch_items == [] and _saved(tmp_path) == []
        assert llm.asked == 0  # the clean-up after the alert has already updated the list

    asyncio.run(run())


def test_watching_for_a_kept_request_slows_down_but_never_stops(tmp_path):
    async def run():
        HistoryStore(tmp_path, session_id="desktop").save_standing_requests([SUBTITLES])
        for keep, expected in ((True, 1), (False, 0)):
            session = _launch(tmp_path, _LLM(), keep=keep)
            session.live_on = session._awake = True
            session._consecutive_watch_noops = 50
            watched = []

            async def submit_screen_watch(frame, watched=watched, **_kw):
                watched.append(frame)

            session.runtime.submit_screen_watch = submit_screen_watch
            await session._maybe_trigger_screen_watch({"seq": 1, "change_ratio": 0.1}, frame_override=_frame())
            assert watched == []  # small changes stay ignored
            await session._maybe_trigger_screen_watch({"seq": 2, "change_ratio": 0.9}, frame_override=_frame())
            assert len(watched) == expected

    asyncio.run(run())


def test_the_switch_reaches_a_running_session(tmp_path):
    async def run():
        llm = _LLM()
        session = _launch(tmp_path, llm, keep=False)
        await _ask(session, SUBTITLES)
        session.runtime.cfg.context.keep_requests = True
        await session.notify_config_updated()
        await session._requests_task  # asked for before the switch, kept all the same
        assert _saved(tmp_path) == [SUBTITLES]
        await session.notify_config_updated()  # any other setting: nothing to do
        assert llm.asked == 1

    asyncio.run(run())


def test_the_saved_switch_does_not_wipe_the_list_at_startup_and_off_deletes_it(tmp_path):
    HistoryStore(tmp_path, session_id="desktop").save_standing_requests([SUBTITLES])
    with TestClient(create_app(runtime=_base(tmp_path, _LLM(), keep=False))) as client:
        # The client sends its saved settings first and only then opens the session
        assert client.post("/v1/config", json={"keep_requests": True}).json()["keep_requests"] is True
        assert client.post("/v1/config", json={"keep_requests": "no", "virtual_cursor": True}).json()["keep_requests"] is True
        assert _saved(tmp_path) == [SUBTITLES]
        with client.websocket_connect("/v1/session"):
            pass
        assert _saved(tmp_path) == [SUBTITLES]
        assert client.post("/v1/config", json={"keep_requests": False}).json()["keep_requests"] is False
        assert _saved(tmp_path) == []


def test_a_damaged_file_is_ignored(tmp_path):
    store = HistoryStore(tmp_path, session_id="desktop")
    for text in ("", "{", '{"a": 1}', "[1, null, \"  \"]"):
        store._requests_path.write_text(text, encoding="utf-8")
        assert store.load_standing_requests() == []
    store._requests_path.write_bytes(b"\xff\xfe\x00")
    assert store.load_standing_requests() == []
