"""What the AI has cost today, and the question once that reaches the limit. No request leaves this PC."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from starlette.testclient import TestClient

from skydive_agent.agent.manager import TaskManager
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.agent.team import AgentTeam, _Helper
from skydive_agent.api.server import create_app
from skydive_agent.api.task_crew import TaskCrew
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, LLMConfig, VADConfig
from skydive_agent.llm import spending
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.llm.providers import PRESETS
from skydive_agent.llm.realtime_bridge import RealtimeSessionBridge
from skydive_agent.llm.spending import Budget, LimitReached, cost, knows_price
from skydive_agent.types import ActionResult
from test_agent_team import _NoWeb, _Screen
from test_schedules import SPEAKS, _manager, answered, realtime
from test_windows_ui_redesign import _form_client, ui_components, ui_i18n

OPENAI, CLAUDE, GEMINI = "https://api.openai.com/v1", "https://api.anthropic.com/v1", "https://generativelanguage.googleapis.com/v1beta/openai"
ROUTER, HI = "https://openrouter.ai/api/v1", [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    monkeypatch.setenv("SKYDIVE_NOTES_DIR", str(tmp_path / "notes"))
    monkeypatch.setattr(spending, "_LIMITED", True)
    monkeypatch.setattr(spending, "_today", {"day": ""})
    monkeypatch.setattr(spending, "_held", {})
    monkeypatch.setattr(spending, "_last_cost", {})
    monkeypatch.setattr(spending, "texts", dict(spending.texts))


def _ai(url, model="gpt-4.1", **kw):
    return LLMConfig(dialect="openai", base_url=url, model=model, api_key_value="k", **kw)


def _spent():
    """As another program reads it."""
    spending._today["day"] = ""
    return round(spending._book()[0], 9)


@pytest.mark.parametrize("url, model, usage, usd", [
    (CLAUDE, "claude-opus-5-6", {"input_tokens": 1000, "cache_read_input_tokens": 10_000, "cache_creation_input_tokens": 2000,
                                 "output_tokens": 500, "server_tool_use": {"web_search_requests": 2}}, 0.026 + 0.02),
    (CLAUDE, "claude-haiku-5-5-20261101", {"input_tokens": 50_001, "cache_read_input_tokens": 50_000, "output_tokens": 100}, 0.02775050),
    (CLAUDE, "claude-haiku-5-5", {"input_tokens": 50_000, "cache_read_input_tokens": 50_000, "output_tokens": 100}, 0.00555),
    (OPENAI, "gpt-6-luna", {"prompt_tokens": 10_000, "completion_tokens": 100, "total_tokens": 10_100,
                            "prompt_tokens_details": {"cached_tokens": 8000, "cache_write_tokens": 1000}}, 0.000355),
    (OPENAI, "gpt-5.4", {"prompt_tokens": 1000, "completion_tokens": 0}, 0.0025),  # not the price of gpt-5.4-mini
    (GEMINI, "models/gemini-3.5-flash-lite", {"prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1510}, 0.001575),  # it has thought
    ("https://api.deepseek.com/v1", "deepseek-flash", {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 1000, "completion_tokens": 0}, 0.000006),
    (ROUTER, "any/model", {"prompt_tokens": 9, "cost": 0.25, "cost_details": {"upstream_inference_cost": 0.1}}, 0.25),
    (ROUTER, "any/model", {"cost": 0.01, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.1}}, 0.11),
    ("https://api.x.ai/v1", "grok", {"cost_in_usd_ticks": 158_500}, 0.00001585),
    ("wss://api.openai.com/v1/realtime", "gpt-realtime-2.1", {
        "input_token_details": {"text_tokens": 1000, "audio_tokens": 1000, "cached_tokens_details": {"text_tokens": 500}},
        "output_token_details": {"text_tokens": 100}}, 0.0366),
    (OPENAI, "gpt-next", {"prompt_tokens": 1000, "cost": 5}, 0),  # not known, and only some mean USD by that
    ("http://127.0.0.1:8000/v1", "gpt-4.1", {"prompt_tokens": 1000}, 0),
    (OPENAI, "gpt-4.1", {"prompt_tokens": "many", "completion_tokens": -5, "total_tokens": None, "prompt_tokens_details": [1]}, 0),
    (ROUTER, "any/model", {"cost": float("nan"), "is_byok": True}, 0),
])
def test_what_an_answer_costs(url, model, usage, usd):
    assert cost(_ai(url, model), usage) == pytest.approx(usd)


def test_which_prices_are_known():
    unknown = {p.label for p in PRESETS if p.model and not knows_price(LLMConfig(dialect=p.dialect, base_url=p.url, model=p.model))}
    assert unknown == {"OpenAI Realtime", "Gemini Live"}
    for url in ("claude-code://local", "http://localhost:1/v1", "http://192.168.0.7:1/v1", "http://my-pc:1/v1", "http://[::1]:1/v1", ROUTER):
        assert knows_price(_ai(url, "m")), url
    assert not knows_price(_ai("https://example.com/v1", "m")) and not knows_price(_ai("http://8.8.8.8/v1", "m"))
    assert not knows_price(_ai("http://localhost:1/v1", fast=_ai(OPENAI, "gpt-next")))


# ---------------------------------------------------------------- the file

def test_many_programs_and_threads_add_to_one_sum(tmp_path):
    code = """
from skydive_agent.llm import spending
for _ in range(25): spending._book(0.01)
while spending._today["unsaved"]: spending._today["at"] = -1e9; spending._book()
"""
    others = [subprocess.Popen([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}) for _ in range(3)]
    threads = [threading.Thread(target=lambda: [spending._book(0.01) for _ in range(25)]) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [p.wait(60) for p in others] == [0, 0, 0]
    while spending._today["unsaved"]:
        spending._today["at"] = -1e9
        spending._book()
    assert _spent() == pytest.approx(1.75)


def test_without_its_file_the_sum_lasts_as_long_as_the_program(tmp_path, capsys):
    path = tmp_path / "notes" / "spending.db"
    path.mkdir(parents=True)  # nothing can be written there
    spending._book(1.5)
    spending._book(allowed=9)
    assert spending._book(0.5) == (2.0, 9) and capsys.readouterr().out.count("[SPENDING]") == 1
    path.rmdir()
    path.write_bytes(b"damaged" * 1000)
    assert spending._book(0.5) == (2.5, 9)
    assert spending._book(0.5) == (3.0, 9) and _spent() == 3.0  # a new one has taken its place


def test_the_next_day_begins_at_zero(monkeypatch):
    spending._book(3.0, allowed=9)
    monkeypatch.setattr(spending.time, "strftime", lambda _f: "2099-01-01")
    assert spending._book() == (0.0, 0.0)


# ---------------------------------------------------------------- through the client

def _usage(tokens):
    return {"prompt_tokens": tokens, "completion_tokens": 0, "total_tokens": tokens}


class _Api:
    """api.openai.com as a script. Every answer has read half a million tokens: 1 USD with gpt-4.1."""

    def __init__(self, reply='say "네"\ndone "ok"', before=None):
        self.reply, self.before, self.bodies = reply, before, []

    async def __call__(self, request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        body = json.loads(request.content)
        self.bodies.append(body)
        if self.before and (answer := await self.before(body)):
            return answer
        if not body.get("stream"):
            plan = {"task_completed": True, "should_continue": False, "next_action_plan": ""}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(plan)}}], "usage": _usage(500_000)})
        events = [{"choices": [{"delta": {"content": self.reply + "\n"}}]}, {"choices": [], "usage": _usage(500_000)}]
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n")

    def client(self, cfg):
        return UnifiedDualModeLLM(cfg, http_client=httpx.AsyncClient(transport=httpx.MockTransport(self)))


async def _act(llm):
    return "".join([part async for part in llm.stream_fast_action(HI)])


def test_every_request_counts_once():
    async def run():
        async def refuse(body):
            if "temperature" in body:
                return httpx.Response(400, json={"error": {"message": "Unsupported: 'temperature'"}})

        api = _Api(before=refuse)
        llm = api.client(_ai(OPENAI, fast=_ai(OPENAI, "gpt-4o")))
        await _act(llm)  # by the acting model, whose `last_usage` the planner's client takes over
        assert _spent() == 1.25 and llm.last_usage == _usage(500_000)
        await llm.reflect_low_thinking(HI)
        assert _spent() == 2.25 and len(api.bodies) == 4  # each was refused once before
        await llm.prefill_cache(HI)
        assert _spent() == 2.25 + 1 + 1.25

        async def broken(_body):
            return httpx.Response(500, text="no")

        api.before = broken
        for call in (_act(llm), llm.reflect_low_thinking(HI)):
            with pytest.raises(RuntimeError):
                await call
        assert _spent() == 4.5 and not spending._held
        llm.budget = object()  # the limit is there for both models, and for whoever else works for this one
        assert llm.clients()[1].budget is llm.for_session("helper").budget is llm.budget

    asyncio.run(run())


def test_a_reply_that_is_cut_off_counts_like_the_last_one():
    async def run():
        async def slow(_body):
            await asyncio.sleep(60)

        api = _Api()
        llm = api.client(_ai(OPENAI))
        await _act(llm)
        api.before = slow
        for call in (_act(llm), llm.reflect_low_thinking(HI)):
            task = asyncio.create_task(call)
            while not spending._held:
                await asyncio.sleep(0.01)
            assert list(spending._held.values()) == [1.0]  # so the others know of it
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert _spent() == 3.0 and not spending._held

    asyncio.run(run())


# ---------------------------------------------------------------- the question

def _budget(*answers, limit=5.0):
    ask = AsyncMock(side_effect=answers)
    return Budget(SimpleNamespace(cfg=AppConfig(agent=AgentConfig(daily_limit_usd=limit)), ask_user=ask)), ask


def test_requests_at_the_same_time_ask_once():
    async def run():
        async def ask(question, detail):
            asked.append((question, detail))
            await asyncio.sleep(0.05)
            return answers.pop(0)

        asked, answers = [], [True, None]
        budget, _ = _budget()
        budget._runtime.ask_user = ask
        paid = _ai(OPENAI)
        assert await budget.check(paid) is False
        spending._book(5.02)
        assert await asyncio.gather(*(budget.check(paid) for _ in range(5))) == [True] * 5
        assert asked == [("The AI has cost about $5.02 today. Allow $5.00 more?", "Your daily limit is $5.00. You can change it in the settings.")]
        spending._book(4.9)
        spending._today["day"] = ""  # after a restart the yes still holds
        assert await budget.check(paid) is False
        spending._book(0.2)
        late = await asyncio.gather(*(budget.check(paid) for _ in range(5)), return_exceptions=True)
        assert [type(x) for x in late] == [LimitReached] * 5 and len(asked) == 2
        assert sorted(x.asked for x in late) == [False] * 4 + [True] and len(str(late[0])) < 180
        with pytest.raises(LimitReached):  # and not again, until the user wants something new
            await budget.check(paid)
        assert len(asked) == 2

        async def something_else(*_):  # said instead of a yes or no
            asked.append(budget.new_request())
            return False

        budget._runtime.ask_user = something_else
        for asks in (3, 4):
            budget.new_request()
            with pytest.raises(LimitReached) as over:
                await budget.check(paid)
            assert over.value.asked and len(asked) == asks
        with pytest.raises(LimitReached) as over:
            await budget.check(paid)
        assert over.value.asked and len(asked) == 5

    asyncio.run(run())


def test_the_limit_can_be_raised_instead_of_an_answer():
    async def run():
        async def raise_it(*_):
            budget._runtime.cfg.agent.daily_limit_usd = 20.0

        budget, _ = _budget()
        budget._runtime.ask_user = raise_it
        spending._book(6)
        assert await budget.check(_ai(OPENAI)) is True and spending._book() == (6.0, 0.0)

    asyncio.run(run())


def test_what_is_under_way_counts_too():
    async def run():
        budget, ask = _budget(None)
        spending._book(4.0)
        spending._last_cost["api.openai.com", "gpt-4.1"] = 0.6
        async with spending.Bill(_ai(OPENAI), budget), spending.Bill(_ai(OPENAI), budget):
            with pytest.raises(LimitReached):
                await budget.check(_ai(OPENAI))
        budget.new_request()
        assert await budget.check(_ai(OPENAI)) is False and ask.await_count == 1

    asyncio.run(run())


def test_nobody_is_asked_without_need(monkeypatch):
    async def run():
        spending._book(100)
        budget, ask = _budget()
        for free in ("claude-code://local", "http://127.0.0.1:11434/v1"):
            assert await budget.check(_ai(free)) is False
        assert await _budget(limit=0)[0].check(_ai(OPENAI)) is False
        with spending.without_asking(), pytest.raises(LimitReached) as over:
            await budget.check(_ai(OPENAI))
        assert not over.value.asked
        budget._runtime.ask_user = None  # an app that cannot ask
        with pytest.raises(LimitReached):
            await budget.check(_ai(OPENAI))
        monkeypatch.setattr(spending, "_LIMITED", False)  # not Windows
        assert await budget.check(_ai(OPENAI)) is False
        ask.assert_not_called()

    asyncio.run(run())


# ---------------------------------------------------------------- in a task

class _Nothing:
    async def execute(self, cmd, frame):
        return ActionResult(cmd)


def _runtime(tmp_path, api, *answers, **agent):
    cfg = AppConfig(llm=_ai(OPENAI), vad=VADConfig(backend="energy"),
                    agent=AgentConfig(dry_run=False, device_target="windows", post_action_settle_ms=0, auto_capture_screen=False, **agent))
    cfg.context.runs_dir = str(tmp_path / "runs")
    rt = SkyDiveRuntime(cfg, llm=api.client(cfg.llm), asr=MockASR(), executor=_Nothing())
    rt.ask_user = AsyncMock(side_effect=answers)
    rt.told = []
    rt.on_event(lambda ev: rt.told.append(ev.data["message"]) if ev.type == "error" else None)
    return rt


def test_a_no_ends_the_task_and_says_why(tmp_path):
    async def run():
        api = _Api()
        rt = _runtime(tmp_path, api, False, None, True)
        assert (await rt.submit_text("hi"))["status"] == "completed" and len(api.bodies) == 1 and not rt.told
        assert _spent() == 1.0  # though the task is over with `done`, before the end of the reply
        spending._book(5)
        await rt.submit_partial_speech("tell me about", wait=True)  # half a sentence is no reason to ask
        assert not rt.told and not rt.ask_user.await_count and len(api.bodies) == 1
        for told in (1, 2):  # a new request asks again
            result = await rt.submit_text("hi")
            assert result["status"] == "error" and "daily limit" in result["error"]
            assert len(rt.told) == rt.ask_user.await_count == told and rt.is_idle
        # What the user did not ask for just now does not ask again
        await rt.submit_text("a report", source="agents")
        rt.told.clear()
        await rt.submit_screen_watch(rt.update_frame(b"x", 10, 10), wait=True)
        assert not rt.told and rt.ask_user.await_count == 2 and len(api.bodies) == 1

        looks = []
        rt._capture_after_wait = AsyncMock(side_effect=lambda label: looks.append(label))
        assert (await rt.submit_text("hi"))["status"] == "completed" and len(api.bodies) == 2
        assert looks == ["after_question"] and rt.ask_user.await_count == 3  # the screen may have changed meanwhile

    asyncio.run(run())


def test_after_a_question_midway_the_ai_sees_the_screen_as_it_is_then(tmp_path):
    async def run():
        async def click_first(_body):
            api.reply = "click 5 5" if len(api.bodies) == 1 else 'done "ok"'

        api = _Api(before=click_first)
        rt = _runtime(tmp_path, api, True, daily_limit_usd=0.5)
        rt.update_frame(b"before", 10, 10)

        async def answer(*_):
            rt.update_frame(b"after", 10, 10)
            return True

        rt.ask_user = answer
        assert (await rt.submit_text("hi"))["status"] == "completed"
        assert [base64.b64encode(b"after").decode() in json.dumps(body) for body in api.bodies[:2]] == [False, True]

    asyncio.run(run())


def test_after_a_question_within_a_step_it_sees_the_screen_as_it_is_then_too(tmp_path):
    async def run():
        async def cut_off(_body):
            if len(api.bodies) == 1:  # all its room went into thinking, and that reaches the limit
                events = [{"choices": [{"delta": {"content": "Let me think"}}]}, {"choices": [{"delta": {}, "finish_reason": "length"}]},
                          {"choices": [], "usage": _usage(500_000)}]
                return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n")

        api = _Api(before=cut_off)
        rt = _runtime(tmp_path, api, daily_limit_usd=0.5)
        rt.update_frame(b"before", 10, 10)

        async def answer(*_):
            rt.update_frame(b"after", 10, 10)
            return True

        rt.ask_user = answer
        assert (await rt.submit_text("hi"))["status"] == "completed"
        assert [base64.b64encode(b"after").decode() in json.dumps(body["messages"][-1]) for body in api.bodies] == [False, True]

    asyncio.run(run())


@pytest.mark.parametrize("answer", [None, True])
def test_the_planner_asks_when_only_that_costs_something(tmp_path, answer):
    async def run():
        async def free_ones_click(body):
            api.reply = "click 5 5" if body["model"] == "local" else 'done "ok"'

        api = _Api(before=free_ones_click)
        rt = _runtime(tmp_path, api, answer)
        rt.cfg.llm.fast = _ai("http://127.0.0.1:1/v1", "local")
        rt.update_frame(b"x", 10, 10)
        spending._book(5)
        result = await rt.submit_text("hi")
        models = [body["model"] for body in api.bodies]
        assert models[0] == "local" and models.count("gpt-4.1") == (1 if answer else 0) and rt.ask_user.await_count == 1
        if answer:
            assert result["status"] == "completed" and not rt.told
        else:
            assert result["status"] == "error" and len(rt.told) == 1 and "daily limit" in rt.told[0]

    asyncio.run(run())


def test_a_watch_that_has_to_end_says_so_once(tmp_path):
    async def run():
        rt = _runtime(tmp_path, _Api(), None)
        spending._book(5)
        for _ in range(3):
            await rt.submit_screen_watch(rt.update_frame(b"x", 10, 10), wait=True)
        assert len(rt.told) == rt.ask_user.await_count == 1

    asyncio.run(run())


def test_a_helper_asks_through_the_one_it_works_for(tmp_path):
    async def run():
        api = _Api()
        rt = _runtime(tmp_path, api, None)
        helpers = [_Helper(rt, AgentTeam(_Screen(), _NoWeb(), rt, None), f"helper-{n}", None) for n in (1, 2)]
        assert all(h.ask_user is None and h.llm.budget is rt.budget is rt.llm.budget for h in helpers)
        spending._book(5)
        results = await asyncio.gather(*(h.work("look something up") for h in helpers))
        assert [r["status"] for r in results] == ["error"] * 2 and "daily limit" in results[0]["error"]
        assert rt.ask_user.await_count == 1 and not api.bodies

    asyncio.run(run())


def test_the_task_manager_tells_why_it_cannot_go_on(tmp_path):
    async def run():
        rt = _runtime(tmp_path, _Api(), None)
        spending._book(5)
        crew = Mock(tasks=lambda: [], picture=AsyncMock(return_value=None), manager_rests=AsyncMock(), user_is_speaking=lambda: False)
        crew.room.windows, crew.room.desk.areas = AsyncMock(return_value=[]), lambda: []
        crew.manager_failed = lambda why="": TaskCrew.manager_failed(crew, why)
        crew.session.emit = AsyncMock()
        manager = TaskManager(crew, rt, None)
        for sure in (True, False):  # the second may come from a television
            manager.hear("play a song", sure=sure)
            await manager._work
        (event,), data = crew.session.emit.await_args
        assert event == "error" and "daily limit" in data["message"] and crew.session.emit.await_count == rt.ask_user.await_count == 1

    asyncio.run(run())


def test_realtime_answers_count_and_ask_beside_the_connection():
    async def run():
        async def events():
            yield json.dumps({"type": "response.done", "response": {"usage": {"output_token_details": {"text_tokens": 250_000}}}})  # 6 USD

        said, asked = AsyncMock(), asyncio.Event()
        budget, _ = _budget()

        async def ask(*_):
            asked.set()

        budget._runtime.ask_user = ask
        cfg = _ai("wss://api.openai.com/v1/realtime", "gpt-realtime-2.1")
        names = ("coord_space_getter", "max_steps_getter", "latest_frame_getter", "fresh_frame_capturer", "action_executor", "label_setter",
                 "on_task_open", "on_task_close", "pcm24_to_16k")
        bridge = RealtimeSessionBridge(cfg_getter=lambda: cfg, event_emitter=said, budget=budget, **{n: AsyncMock() for n in names})
        bridge.ensure_connected = AsyncMock(return_value=False)
        await bridge._consume_openai_realtime(events())
        assert _spent() == 6.0
        assert await bridge.submit_text("play a song") is False and not asked.is_set()  # so the answer to the question can come in
        await bridge._asking
        assert asked.is_set() and "daily limit" in said.await_args.kwargs["message"]
        bridge.ensure_connected.assert_not_called()

    asyncio.run(run())


def test_every_request_spoken_to_a_realtime_model_may_ask_again(tmp_path, monkeypatch):
    monkeypatch.setattr(Budget, "_spent", lambda *_: (5.02, True))

    async def run():
        _, [app], _ = _manager(tmp_path)
        bridge, sent, hears = realtime(app)
        worker, stopped = asyncio.create_task(bridge._action_worker_loop()), asyncio.Event()

        async def ask(*_):
            if len(asked) == 2:
                await stopped.wait()
            asked.append(len(asked))
            return asked[-1] == 1

        app.runtime.ask_user, asked = ask, []
        for n, goes_on in enumerate((False, True)):
            sent.clear()
            await hears(SPEAKS, *answered("open notepad", "press f5"))
            assert len(asked) == n + 1 and ("response.create" in sent) is goes_on

        app.sent.clear()
        await hears(SPEAKS, *answered("open notepad", "press f5"))
        await bridge.cancel_current(reason="nack:user")  # Stop, which ends the question too
        stopped.set()
        await asyncio.sleep(0.02)
        assert len(asked) == 3 and not [data for kind, data in app.sent if kind == "error"]
        worker.cancel()

    asyncio.run(run())


# ---------------------------------------------------------------- in the user's language, and in the settings

def test_the_question_comes_in_the_users_language(tmp_path):
    for lang in ("en", "zh-CN", "ko"):
        words = ui_i18n.limit_texts(lang)
        assert words.keys() == spending.texts.keys() and all("{limit}" in x for x in words.values())
        assert "{spent}" in words["question"] and "{spent}" in words["stopped"]
    with TestClient(create_app(runtime=_runtime(tmp_path, _Api()))) as client:
        client.post("/v1/config", json={"limit_texts": {**ui_i18n.limit_texts("ko"), "detail": 5, "other": "x"}})
    assert spending._say("question", 5.021, 5) == "오늘 AI 비용이 약 $5.02입니다. $5.00 더 써도 될까요?"
    assert "daily limit" in spending.texts["detail"] and "other" not in spending.texts


def test_the_settings_warn_of_an_unknown_price():
    client = _form_client({"url": OPENAI, "model": "gpt-6-luna", "dialect": "openai"})
    before = client._price_unknown()
    client._form["model"].set("gpt-next")  # also while it is typed
    assert before is False and client._price_unknown() is True
    assert ui_components.knows_price is knows_price


def test_the_settings_warn_of_an_unknown_price_of_whoever_may_be_called():
    ai = lambda ident, model, dialect="openai", url=OPENAI: {"id": ident, "name": ident, "url": url, "model": model, "dialect": dialect}  # noqa: E731
    mode = lambda ident, fast, planner="", kind="normal": {  # noqa: E731
        "id": ident, "mode_name": ident, "agent_mode": kind, "fast_profile": fast, "planner_profile": planner, "use_for": "", "common_instructions": ""}

    def warns(*others, mine="known", **form):
        client = _form_client({
            "profiles": [ai("known", "gpt-6-luna"), ai("new", "gpt-next"), ai("empty", ""), ai("live", "gpt-realtime", "openai_realtime", "wss://api.openai.com/v1/realtime")],
            "modes": [mode("mine", mine), *others], "mode": "mine"}, **{"max_agents": "3", "max_tasks": "1"} | form)
        return client._price_unknown()

    assert not warns() and warns(mine="new", max_agents="0")
    assert warns(mode("other", "new")) and warns(mode("other", "known", "new"))
    assert not warns(mode("other", "new"), max_agents="0") and warns(mode("other", "new"), max_agents="", max_tasks="2")
    assert not warns(mode("other", "known", "new", "deep")) and not warns(mode("other", "empty", "new"))  # not used, or cannot be called
    assert not warns(mode("other", "new"), mine="live")  # it calls nobody
