"""Task routes: how a finished desktop task was done, kept in words as a hint for the next similar request."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from io import BytesIO

import pytest
from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime, _mended
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig
from skydive_agent.context import task_routes
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult, ScreenFrame

MB = 1024 * 1024
GOAL = "야간 모드 켜줘"
ROUTE = {"task": "야간 모드 켜기", "steps": "설정 > 디스플레이 > 야간 모드"}
LINE = "#1 야간 모드 켜기: 설정 > 디스플레이 > 야간 모드"
WORK = ['open_app "Settings"\n', "click 10 10\n", "click 90 90\n", 'done "ok"\n']
DONE = {"task_completed": True, "should_continue": False, "next_action_plan": ""}
GAVE_UP = {**DONE, "task_completed": False}
REPLAN = {"task_completed": False, "should_continue": True, "next_action_plan": "click 50 50"}


@pytest.fixture(autouse=True)
def routes_file(tmp_path, monkeypatch):
    path = tmp_path / "user" / "task_routes.jsonl"
    monkeypatch.setenv("SKYDIVE_TASK_ROUTES", str(path))
    return path


class _LLM:
    last_ttft_ms = 1.0

    def __init__(self, actions=WORK, verdicts=(DONE,), route=ROUTE):
        self.actions, self.verdicts, self.route = list(actions), list(verdicts), route
        self.last_usage, self.prompts, self.asked = {}, [], []

    async def stream_fast_action(self, messages):
        self.prompts.append("\n".join(str(m["content"]) for m in messages[1:]))
        action = self.actions.pop(0) if self.actions else 'done "ok"\n'
        if isinstance(action, Exception):
            raise action
        if action == "hang":
            await asyncio.sleep(60)
        yield action

    async def reflect_low_thinking(self, messages):
        text = str(messages[-1]["content"])
        if "Write down the way that worked" in text:
            self.asked.append(text)
            reply = self.route if isinstance(self.route, str) else json.dumps(self.route, ensure_ascii=False)
        else:
            reply = json.dumps(self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0])
        return LLMCallResult(content=reply, elapsed_ms=1.0)


def _runtime(tmp_path, llm, *, history=None, **agent):
    """A fresh start of the app."""
    agent = {"dry_run": True, "post_action_settle_ms": 0, "device_target": "windows", **agent}
    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(**agent))
    cfg.context.runs_dir = str(tmp_path / "runs")
    return SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), history=history)


async def _ask(rt, goal=GOAL):
    result = await rt.submit_text(goal, wait=True)
    await asyncio.gather(*rt._route_tasks)
    return result


def _saved():
    return list(task_routes.lines("windows").values())


def _use_route(tmp_path, *, actions=WORK, verdicts=(DONE,), route=ROUTE, **agent):
    """A new launch with one saved route, which the model says it follows."""
    task_routes.save("windows", **ROUTE, typed=[], max_bytes=MB)
    llm = _LLM(["# route 1\n" + actions[0] if isinstance(actions[0], str) else actions[0], *actions[1:]], verdicts, route)
    return _runtime(tmp_path, llm, **agent), llm


def test_a_finished_task_is_a_hint_after_a_restart_and_is_shown_once(tmp_path):
    async def run():
        first = _LLM()
        rt = _runtime(tmp_path, first)
        before = first.prompts
        assert (await _ask(rt))["status"] == "completed"
        assert not any("TASK ROUTES" in p for p in before)
        assert _saved() == [LINE] and GOAL in first.asked[0]
        assert "Write down the way" not in json.dumps(rt.memory.messages(), ensure_ascii=False)
        await rt.aclose()

        second = _LLM()
        rt = _runtime(tmp_path, second)
        await _ask(rt)
        await _ask(rt)
        assert LINE in second.prompts[0] and second.prompts[0].index(LINE) < second.prompts[0].index(f"): {GOAL}")
        assert second.prompts[-1].count("[TASK ROUTES]") == 1

        rt.memory.clear()  # e.g. a very long conversation that has lost it
        await _ask(rt)
        assert second.prompts[-1].count(LINE) == 1

    asyncio.run(run())


def test_following_a_route_costs_no_question_and_the_command_after_the_mark_runs(tmp_path):
    async def run():
        task_routes.save("windows", "앱 닫기", "창 > X", typed=[], max_bytes=MB)
        task_routes.save("windows", "소리 끄기", "설정 > 소리", typed=[], max_bytes=MB)
        rt, llm = _use_route(tmp_path)
        result = await _ask(rt)
        assert result["steps"][0]["actions"][0]["verb"] == "open_app"
        assert llm.asked == [] and rt._route_in_use is None
        assert [ln[:2] for ln in _saved()] == ["#2", "#3", "#1"]  # useful last, so dropped last

    asyncio.run(run())


def test_a_route_that_needed_replanning_is_corrected_in_place(tmp_path):
    async def run():
        better = {**ROUTE, "steps": "빠른 설정 > 야간 모드"}
        rt, llm = _use_route(tmp_path, actions=[*WORK, "click 50 50\n", 'done "ok"\n'], verdicts=(REPLAN, DONE), route=better)
        await _ask(rt)
        assert _saved() == ["#1 야간 모드 켜기: 빠른 설정 > 야간 모드"]
        await _ask(rt)
        assert llm.prompts[-1].rindex(_saved()[0]) > llm.prompts[-1].rindex(LINE)

    asyncio.run(run())


def test_a_route_is_kept_if_something_failed_but_nothing_was_found_that_helps(tmp_path):
    async def run():
        rt, llm = _use_route(tmp_path, route={**ROUTE, "steps": "worse"})
        before = _saved()

        async def execute(cmd, _shown):
            return ActionResult(command=cmd, ok=cmd.raw != "click 90 90", error="nothing has come there")

        rt.executor = CallbackExecutor(execute)
        await _ask(rt)
        assert not llm.asked and _saved() == before

    asyncio.run(run())


def test_who_writes_it_down_is_told_what_failed_and_what_was_done_until_it_worked(tmp_path):
    def did(raw, ok=True, **args):
        return {"raw": raw, "verb": raw.split()[0], "args": args, "ok": ok, "error": None}

    tried = did("click 300 300", ok=False, x=300, y=300)
    actions = [did("click 10 10", x=10, y=10), tried, did("click 40 40", x=40, y=40), tried, did("wait 500", ms=500),
               did("click 700 90", x=700, y=90), did("click 306 298", x=306, y=298), did("click 900 90", ok=False, x=900, y=90)]
    assert _mended(actions) == ["after `click 10 10`, `click 40 40`: `click 300 300` failed. Then `click 700 90`: the same worked"]

    async def run():
        rt, llm = _use_route(tmp_path, actions=["click 300 300\n", "click 700 90\n", "click 300 300\n", 'done "ok"\n'])
        tries = iter([False, True, True])

        async def execute(cmd, _shown):
            return ActionResult(command=cmd, ok=cmd.verb == "done" or next(tries), error=None)

        rt.executor = CallbackExecutor(execute)
        await _ask(rt)
        assert "Then `click 700 90`: the same worked" in llm.asked[0] and '{"difference": "...", "task"' in llm.asked[0]

    asyncio.run(run())


def test_a_route_that_only_loosely_fitted_is_not_overwritten_by_another_task(tmp_path):
    async def run():
        other = {"task": "밝기 낮추기", "steps": "설정 > 디스플레이 > 밝기"}
        rt, _llm = _use_route(tmp_path, actions=[*WORK, "click 50 50\n", 'done "ok"\n'], verdicts=(REPLAN, DONE), route=other)
        await _ask(rt, "화면 어둡게 해줘")
        assert _saved() == [LINE, "#2 밝기 낮추기: 설정 > 디스플레이 > 밝기"]

    asyncio.run(run())


def test_marking_a_route_that_does_not_exist_does_not_stop_learning(tmp_path):
    asyncio.run(_ask(_runtime(tmp_path, _LLM(["# route 0\n" + WORK[0], *WORK[1:]]))))
    assert _saved() == [LINE]


@pytest.mark.parametrize("agent, verdict, status", [({}, GAVE_UP, "paused"), ({"max_steps_per_task": 2}, REPLAN, "max_steps")])
def test_a_route_that_fails_is_dropped_and_the_model_is_told(tmp_path, agent, verdict, status):
    async def run():
        rt, llm = _use_route(tmp_path, verdicts=(verdict,), **agent)
        assert (await _ask(rt))["status"] == status
        assert _saved() == [] and llm.asked == []
        await _ask(rt)
        assert "#1 (dropped, do not follow it)" in llm.prompts[-1]

    asyncio.run(run())


@pytest.mark.parametrize("reason, kept", [
    ("user_esc", False), ("user_stop", False), ("nack:user", False),
    ("superseded_by_new_input", True), ("live_stop", True), ("shutdown", True),
])
def test_only_the_users_stop_drops_the_route_in_use(tmp_path, reason, kept):
    async def run():
        rt, _llm = _use_route(tmp_path, actions=[WORK[0], "hang"])
        await rt.submit_text(GOAL, wait=False)
        for _ in range(200):
            if rt._route_in_use:
                break
            await asyncio.sleep(0.01)
        assert rt._route_in_use == 1
        await rt.stop_current(reason=reason)
        assert _saved() == ([LINE] if kept else [])
        await rt.stop_current(reason="user_stop")  # nothing is running any more
        assert _saved() == ([LINE] if kept else [])

    asyncio.run(run())


def test_a_network_error_is_not_the_routes_fault(tmp_path):
    async def run():
        rt, _llm = _use_route(tmp_path, actions=[WORK[0], OSError("offline")])
        assert (await _ask(rt))["status"] == "error"
        assert _saved() == [LINE]

    asyncio.run(run())


@pytest.mark.parametrize("llm", [
    _LLM(actions=["click 10 10\n", "wait 1\n", 'done "ok"\n']),  # too short to gain anything
    _LLM(actions=['say "네"\ndone "ok"\n']),
    _LLM(verdicts=(GAVE_UP,)),
    _LLM(route={"task": "", "steps": ""}),
    _LLM(route={"task": None, "steps": ["설정"]}),
    _LLM(route="not json"),
    _LLM(route={"task": "정리", "steps": "run_bash del *"}),
    _LLM(route={"task": "정리", "steps": "가" * 601}),
])
def test_nothing_is_learned_from_these(tmp_path, llm):
    result = asyncio.run(_ask(_runtime(tmp_path, llm)))
    assert _saved() == [] and result["status"] in ("completed", "paused")


@pytest.mark.parametrize("least, clicks, learned", [(2, 2, True), (3, 2, False), (1, 1, True)])
def test_how_many_screen_actions_it_takes_is_a_setting(tmp_path, least, clicks, learned):
    rt = _runtime(tmp_path, _LLM([f"click {n}0 10\n" for n in range(1, clicks + 1)] + ['done "ok"\n']))
    assert rt.cfg.context.route_min_actions == 3
    rt.cfg.context.route_min_actions = least
    asyncio.run(_ask(rt))
    assert bool(_saved()) == learned


def test_a_small_context_window_is_not_filled_with_routes(tmp_path):
    async def run():
        for i in range(60):
            task_routes.save("windows", f"작업 {i}", "가" * 300, typed=[], max_bytes=MB)
        rt = _runtime(tmp_path, llm := _LLM())
        rt.memory.set_server_max_model_len(12288)
        await _ask(rt)
        assert "작업 59" in llm.prompts[0] and "작업 0:" not in llm.prompts[0]
        shown = sum(len(t.encode()) for t in rt.memory.tagged_texts("task_routes"))
        assert shown < rt.memory.input_budget * 3 // 4 + 1024 and len(_saved()) == 60 + 1

    asyncio.run(run())


def test_only_what_may_help_is_shown_however_much_is_saved(tmp_path, routes_file):
    async def run():
        task_routes.save("windows", **ROUTE, typed=[], max_bytes=MB)
        task_routes.save("windows", "Turn on dark mode", "Settings > Personalization > Colors > Dark", typed=[], max_bytes=MB)
        filler = "Please return the next model to the order list on the left"  # more letter pairs in common, but ordinary ones
        with routes_file.open("ab") as file:
            for i in range(400):
                steps = f"엑셀 > 삽입 > 표 {i}" if i % 2 else filler
                file.write(task_routes._row({"id": i + 3, "target": "windows", "task": f"표 만들기 {i}", "steps": steps}))
        rt = _runtime(tmp_path, llm := _LLM(['say "네"\ndone "ok"\n'] * 5))
        await _ask(rt)
        first = rt.memory.tagged_texts("task_routes")
        assert LINE in first[0] and "표 만들기 399" in first[0] and "Turn on dark mode" not in first[0]
        assert len(first[0].encode()) < 11 * 1024

        await _ask(rt, "please turn the dark mode on")  # only a few more, or a long conversation would fill up with them
        (_, second) = rt.memory.tagged_texts("task_routes")
        assert "#2 Turn on dark mode" in second and LINE not in second and len(second.encode()) < 3 * 1024

        task_routes.save("windows", **{**ROUTE, "steps": "빠른 설정"}, typed=[], max_bytes=MB)
        task_routes.drop(2)
        await _ask(rt, "표 만들기")  # what the model has seen is put right even when this request is about something else
        third = rt.memory.tagged_texts("task_routes")[-1]
        assert "#1 야간 모드 켜기: 빠른 설정" in third and "#2 (dropped" in third
        await _ask(rt, "표 만들기")
        assert len(rt.memory.tagged_texts("task_routes")) == 3 and len(llm.prompts) == 4

    asyncio.run(run())


def test_a_route_the_model_never_saw_is_not_dropped_when_it_writes_that_number(tmp_path):
    async def run():
        rt, _llm = _use_route(tmp_path, verdicts=(GAVE_UP,))
        for i in range(60):
            task_routes.save("windows", f"표 만들기 {i}", "엑셀 > 삽입 > " + "표" * 90, typed=[], max_bytes=MB)
        assert (await _ask(rt, "표 만들기"))["status"] == "paused"
        assert LINE not in rt.memory.tagged_texts("task_routes")[0] and LINE in _saved()

    asyncio.run(run())


def test_up_to_50_routes_are_all_shown_even_if_a_long_conversation_has_lost_some(tmp_path):
    async def run():
        for i in range(40):
            task_routes.save("windows", f"작업 {i}", "가" * 50, typed=[], max_bytes=MB)
        rt = _runtime(tmp_path, llm := _LLM())
        rt.memory.append_user(f"[TASK ROUTES]\n{_saved()[0]}", tag="task_routes")
        await _ask(rt)
        assert all(line in llm.prompts[0] for line in _saved()[:40])

    asyncio.run(run())


def test_the_settings_reach_every_session_within_limits(tmp_path):
    rt = _runtime(tmp_path, _LLM())
    with TestClient(create_app(rt.cfg, runtime=rt)) as client:
        client.get("/v1/context", headers={"X-Session-Id": "other"})
        got = client.post("/v1/config", json={"route_min_actions": 3, "route_max_mb": 5}).json()
        assert (got["route_min_actions"], got["route_max_mb"]) == (3, 5)
        got = client.post("/v1/config", json={"route_min_actions": 0, "route_max_mb": 10**6}).json()
        assert (got["route_min_actions"], got["route_max_mb"]) == (1, 20)
        got = client.post("/v1/config", json={"route_min_actions": "x", "route_max_mb": None}).json()
        assert (got["route_min_actions"], got["route_max_mb"]) == (1, 20)


def test_typed_text_never_reaches_the_file(tmp_path, routes_file):
    async def run():
        llm = _LLM(["click 10 10\n", 'type "Hunter2 pass"\n', "click 90 90\n", 'done "ok"\n'],
                   route={"task": "로그인 hunter2  PASS", "steps": "사이트 >\n Hunter2 pass 입력 > 로그인"})
        await _ask(_runtime(tmp_path, llm))

    asyncio.run(run())
    assert _saved() == ["#1 로그인 …: 사이트 > … 입력 > 로그인"]
    assert "hunter2" not in routes_file.read_text(encoding="utf-8").lower()


def test_text_whose_typing_failed_is_kept_out_too(tmp_path):
    async def run():
        llm = _LLM(['open_app "Settings"\n', 'type "hunter2"\n', "click 10 10\n", "click 90 90\n", 'done "ok"\n'],
                   route={"task": "로그인", "steps": "hunter2 붙여넣기 > 로그인"})
        rt = _runtime(tmp_path, llm)
        execute = rt.executor.execute

        async def failing(cmd, frame):
            return replace(await execute(cmd, frame), ok=cmd.verb != "type")

        rt.executor.execute = failing
        assert (await _ask(rt))["status"] == "completed"

    asyncio.run(run())
    assert _saved() == ["#1 로그인: … 붙여넣기 > 로그인"]


def test_what_people_said_meanwhile_is_not_part_of_the_question(tmp_path):
    async def run():
        rt = _runtime(tmp_path, llm := _LLM())
        answer = llm.stream_fast_action

        def overhearing(messages):
            if not llm.prompts:
                rt.hear("엄마 생일 선물은 비밀이야")
            return answer(messages)

        llm.stream_fast_action = overhearing
        await _ask(rt)
        assert "비밀" in llm.prompts[1] and "비밀" not in llm.asked[0] and GOAL in llm.asked[0]

    asyncio.run(run())


def test_a_task_is_learned_even_if_someone_spoke_during_the_final_check(tmp_path):
    async def run():
        rt = _runtime(tmp_path, llm := _LLM())
        check = llm.reflect_low_thinking

        async def interrupted(messages):
            rt.hear("여보세요?")  # False once the task is over
            return await check(messages)

        llm.reflect_low_thinking = interrupted
        assert (await _ask(rt))["status"] == "completed"
        assert len(llm.prompts) == 5 and _saved() == [LINE]

    asyncio.run(run())


def test_screen_watch_partial_speech_and_api_sessions_stay_out_of_it(tmp_path):
    async def run():
        buf = BytesIO()
        Image.new("RGB", (320, 200), (9, 40, 60)).save(buf, "JPEG")
        rt, llm = _use_route(tmp_path)
        await rt.submit_screen_watch(ScreenFrame(jpeg_bytes=buf.getvalue(), width=320, height=200, seq=1), change_ratio=0.5, wait=True)
        await rt.submit_partial_speech("야간 모드 좀", wait=True)
        api_llm = _LLM()
        api = _runtime(tmp_path, api_llm, history=HistoryStore(tmp_path / "runs", session_id="someone-else"))
        await _ask(api)
        assert llm.prompts and api_llm.prompts and not any("TASK ROUTES" in p for p in llm.prompts + api_llm.prompts)
        assert api_llm.asked == [] and _saved() == [LINE]

    asyncio.run(run())


def test_the_file_survives_damage_and_stays_small(routes_file):
    routes_file.parent.mkdir()
    good = json.dumps({"id": 7, "target": "windows", **ROUTE}, ensure_ascii=False).encode()
    for damaged in (b"{", b"[]", b'{"next_id": null}\n{"id": "x"}\n5\n\xff\xfe'):
        routes_file.write_bytes(damaged)
        assert _saved() == []
        routes_file.write_bytes(damaged + b"\n" + good + b'\n{"id": 8, "targ')  # one bad line costs only itself
        assert [ln[:2] for ln in _saved()] == ["#7"]
    routes_file.unlink()
    for i in range(100):
        assert task_routes.save("windows", f"작업 {i}", "설정", typed=[], max_bytes=2048)
    size, count = routes_file.stat().st_size, len(_saved())
    assert 1900 < size <= 2048 and _saved()[-1].startswith("#100 ") and _saved()[0].startswith(f"#{101 - count} ")
    task_routes.save("windows", "작업 95", "제어판", typed=[], max_bytes=2048)  # same task: replaced, not added
    assert _saved()[-1] == "#96 작업 95: 제어판" and len(_saved()) == count
    task_routes.drop(100)
    task_routes.save("windows", "새 작업", "설정", typed=[], max_bytes=2048)
    assert _saved()[-1].startswith("#101 ")  # a dropped number is never given to another route
    task_routes.save("windows", "더 작게", "설정", typed=[], max_bytes=1024)
    assert routes_file.stat().st_size <= 1024 and _saved()[-1].startswith("#102 ")
    assert task_routes.lines("android") == {}


def test_the_size_setting_is_in_megabytes(tmp_path, monkeypatch):
    limits, save = [], task_routes.save
    monkeypatch.setattr(task_routes, "save", lambda *a, max_bytes, **kw: limits.append(max_bytes) or save(*a, max_bytes=max_bytes, **kw))
    asyncio.run(_ask(_runtime(tmp_path, _LLM())))
    assert limits == [10 * MB] and _saved() == [LINE]


def test_a_wait_that_words_have_ended_does_not_count_as_what_helped():
    def did(raw, ok=True, error=None, **args):
        return {"raw": raw, "verb": raw.split()[0], "args": args, "ok": ok, "error": error}

    came = did("wait 3000 600 300", x=600, y=300, ms=3000)
    failed, ended = {**came, "ok": False}, {**came, "error": "ended early: something has been said, and nothing has come there yet"}
    press, other = did("press e", keys=["e"]), did("press f", keys=["f"])
    assert _mended([failed, press, ended]) == [] and len(_mended([failed, press, came])) == 1
    assert len(_mended([failed, press, ended, came])) == 1  # what it ended for was not what it waited for
    assert _mended([failed, press, failed, other, came]) == ["after `press e`: `wait 3000 600 300` failed. Then `press f`: the same worked"]


def test_what_an_order_types_is_not_written_down(tmp_path, routes_file):
    llm = _LLM(['when "code" type "s3cret"\nclick 10 10\n', "click 90 90\n", "click 40 40\n", 'done "ok"\n'],
               route={"task": "Sign in", "steps": "when asked, type s3cret"})
    asyncio.run(_ask(_runtime(tmp_path, llm), "sign in"))
    assert "Sign in" in routes_file.read_text("utf-8") and "s3cret" not in routes_file.read_text("utf-8")


def test_what_an_order_types_is_typed_text_too():
    from skydive_agent.agent.runtime import _typed_by

    assert _typed_by("when", {"words": "code", "do": 'type "s3cret"'}) == _typed_by("every", {"ms": 500, "do": 'type "s3cret"'}) == "s3cret"
    assert _typed_by("when", {"words": "code", "do": 'every 500 type "s3cret"'}) == "s3cret"
    assert _typed_by("when", {"do": "off"}) == _typed_by("press", {"keys": ["a"]}) == ""


def test_what_a_helper_has_learned_is_for_helpers(tmp_path):
    """On a screen of its own it is not signed in, for instance."""
    rt = _runtime(tmp_path, _LLM(WORK))
    mine, rt.job = rt._routes_of, "look something up"
    assert mine != rt._routes_of == "helper"
