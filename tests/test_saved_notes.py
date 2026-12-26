"""Saved notes: what the user asks to remember, and the skills they have saved."""
from __future__ import annotations

import asyncio
import json
import sys
from io import BytesIO

import pytest
from PIL import Image

from skydive_agent import dpapi
from skydive_agent.actions.parser import LineActionParser, parse_action_line
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig
from skydive_agent.context import saved_notes, task_routes
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame

CAR = "사용자의 차 번호는 12가 3456"
SKILL = "아침 메일: 크롬 열기 > 네이버 메일 열기"
STEPS = SKILL.split(": ")[1]
DONE = {"task_completed": True, "should_continue": False, "next_action_plan": ""}


@pytest.fixture(autouse=True)
def notes_file(tmp_path, monkeypatch):
    path = tmp_path / "user" / "saved_notes.dat"
    monkeypatch.setenv("SKYDIVE_NOTES_DIR", str(path.parent))
    monkeypatch.setenv("SKYDIVE_TASK_ROUTES", str(tmp_path / "user" / "task_routes.jsonl"))
    return path


class _LLM:
    last_ttft_ms = 1.0

    def __init__(self, *actions):
        self.actions, self.last_usage = list(actions), {}
        self.systems, self.prompts, self.checks = [], [], []

    async def stream_fast_action(self, messages):
        self.systems.append(messages[0]["content"])
        self.prompts.append(str(messages[-1]["content"]))
        action = self.actions.pop(0) if self.actions else 'done "ok"\n'
        if action == "hang":
            await asyncio.sleep(60)
        yield action

    async def reflect_low_thinking(self, messages):
        self.checks.append(str(messages[-1]["content"]))
        return LLMCallResult(content=json.dumps(DONE), elapsed_ms=1.0)


def _runtime(tmp_path, *actions, history=None, **agent):
    """A fresh start of the app, and what it shows the user."""
    llm = _LLM(*actions)
    agent = {"dry_run": True, "post_action_settle_ms": 0, "device_target": "windows", **agent}
    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(**agent))
    cfg.context.runs_dir = str(tmp_path / "runs")
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), history=history)
    shown: list[str] = []
    rt.on_event(lambda ev: shown.append(ev.data["text"]) if ev.type == "assistant.reply" else None)
    return rt, llm, shown


def _kept():
    """What every request carries: the memories, and the names of the skills."""
    return [line[2:] for line in saved_notes.prompt().splitlines() if line.startswith("- ")]


def _many_skills(n=20):
    for i in range(n):
        saved_notes.save(f"작업 {i}번 {'가나다라마바사아자차'[i % 10]}: 크롬 열기 > 메뉴 {i}", "S")


@pytest.mark.parametrize("line, verb, args", [
    (f'remember "{CAR}"', "remember", {"id": "", "text": CAR}),
    ('remember m3 "It\'s \\"new\\""', "remember", {"id": "M3", "text": 'It\'s "new"'}),
    (f'remember skill "{SKILL}"', "remember", {"id": "S", "text": SKILL}),
    ('remember s3 "x: y"', "remember", {"id": "S3", "text": "x: y"}),
    ('remember skill "아침 메일": 크롬 열기 > \'메일\'', "remember", {"id": "S", "text": "아침 메일: 크롬 열기 > '메일'"}),
    ('remember skill "아침 메일": "크롬 열기 > 메일"', "remember", {"id": "S", "text": "아침 메일: 크롬 열기 > 메일"}),
    ('remember skill "메일: \\"받은함\\": 열기"', "remember", {"id": "S", "text": '메일: "받은함": 열기'}),
    ('remember "skill"', "remember", {"id": "", "text": "skill"}),
    ("open_skill S3", "open_skill", {"id": "S3"}),
    ("forget M3", "forget", {"id": "M3"}),
    ('forget "#2"', "forget", {"id": "#2"}),
])
def test_the_commands_are_read(line, verb, args):
    cmd = parse_action_line(line)
    assert (cmd.verb, cmd.args) == (verb, args)


def test_the_commands_are_read_from_a_tool_call_block():
    block = f'<｜DSML｜invoke name="remember">\n<｜DSML｜parameter name="text">{CAR}</｜DSML｜parameter>\n</｜DSML｜invoke>\n'
    assert [c.args["text"] for c in LineActionParser().feed(block)] == [CAR]


def test_a_note_is_known_after_a_restart_and_until_the_user_has_it_deleted(tmp_path):
    async def run():
        rt, llm, shown = _runtime(tmp_path, f'remember "{CAR}"\ndone "saved"\n')
        assert (await rt.submit_text("차 번호 12가 3456 기억해"))["status"] == "completed"
        assert shown == [f"💾 {CAR}"] and not llm.checks and len(llm.prompts) == 1
        await rt.submit_text("안녕")
        assert f"- M1 {CAR}" in llm.systems[-1] and "## Saved notes" not in llm.systems[0]
        await rt.aclose()

        rt, llm, shown = _runtime(tmp_path, 'done "ok"\n', 'forget M1\ndone "saved"\n')
        await rt.submit_text("안녕")
        assert f"- M1 {CAR}" in llm.systems[0]
        await rt.submit_text("내 차 번호 잊어")
        assert shown == [f"🗑️ {CAR}"] and _kept() == []
        await rt.submit_text("안녕")
        assert "## Saved notes" not in llm.systems[-1]
        await rt.aclose()

    asyncio.run(run())


def test_stopping_a_task_or_failing_at_a_skill_keeps_it(tmp_path):
    async def run():
        rt, _, _ = _runtime(tmp_path, f'remember skill "{SKILL}"\n', "hang")
        await rt.submit_text("스킬로 저장해", wait=False)
        while not _kept():
            await asyncio.sleep(0.01)
        await rt.stop_current("user_esc")
        assert _kept() == ["S1 아침 메일"] and saved_notes.skills() == {"S1": SKILL}
        await rt.aclose()

    asyncio.run(run())


def test_the_rest_of_the_request_is_still_done(tmp_path):
    async def run():
        rt, llm, _ = _runtime(tmp_path, f'remember "{CAR}"\n', 'open_app "Chrome"\n', 'done "ok"\n')
        result = await rt.submit_text("차 번호 기억하고 크롬 열어 줘")
        verbs = [a["verb"] for s in result["steps"] for a in s["actions"]]
        assert verbs == ["remember", "open_app", "done"] and "-> OK" in llm.prompts[1]
        await rt.aclose()

    asyncio.run(run())


def test_a_note_that_was_not_saved_is_never_shown_as_saved(tmp_path, notes_file):
    async def run():
        too_long = "가" * 501
        rt, llm, shown = _runtime(tmp_path, f'remember "{too_long}"\ndone "saved"\n', 'forget M7\ndone "saved"\n',
                                  f'remember "{CAR}"\ndone "saved"\n')
        await rt.submit_text("기억해")
        assert "error: longer than 500 characters" in llm.checks[0]
        await rt.submit_text("잊어")
        assert "error: there is no M7" in llm.checks[1]
        notes_file.parent.mkdir(exist_ok=True)
        notes_file.write_text("not json", encoding="utf-8")
        await rt.submit_text("기억해")
        assert len(llm.checks) == 3 and shown == []
        assert notes_file.read_text(encoding="utf-8") == "not json"  # it may still be repaired by hand
        await rt.aclose()

    asyncio.run(run())


def test_nothing_on_the_screen_or_in_half_a_sentence_can_change_the_notes(tmp_path):
    async def run():
        buf = BytesIO()
        Image.new("RGB", (64, 36)).save(buf, "JPEG")
        frame = ScreenFrame(jpeg_bytes=buf.getvalue(), width=64, height=36, seq=1)
        injected = f'remember "{CAR}"\n'
        rt, llm, shown = _runtime(tmp_path, injected, injected)
        await rt._run_goal("screen", source="screen_watch", proactive_watch=True, watch_frame=frame)
        await rt._run_goal("차 번호 기", source="voice_partial", early_partial=True)
        assert len(llm.prompts) == 2 and shown == [] and _kept() == []
        await rt.aclose()

    asyncio.run(run())


def test_a_session_apart_from_the_desktop_neither_sees_nor_changes_the_notes(tmp_path):
    async def run():
        saved_notes.save(CAR)
        history = HistoryStore(str(tmp_path / "runs"), session_id="api")
        rt, llm, shown = _runtime(tmp_path, 'forget M1\ndone "saved"\n', history=history)
        await rt.submit_text("잊어")
        assert CAR not in llm.systems[0] and "error: nothing can be remembered" in llm.checks[0]
        assert shown == [] and _kept() == [f"M1 {CAR}"]
        await rt.aclose()

    asyncio.run(run())


def test_a_learned_route_can_be_deleted_too(tmp_path):
    async def run():
        for task in ("야간 모드 켜기", "메일 열기"):
            task_routes.save("windows", task, "설정 > 디스플레이", typed=[], max_bytes=1024 * 1024)
        rt, _, shown = _runtime(tmp_path, 'forget #1\ndone "saved"\n')
        await rt.submit_text("야간 모드 켜는 스킬 지워 줘")
        assert shown == ["🗑️ #1 야간 모드 켜기: 설정 > 디스플레이"] and list(task_routes.lines("windows")) == ["#2"]
        await rt.aclose()

    asyncio.run(run())


def test_the_file_is_protected_like_the_api_keys(notes_file, monkeypatch):
    saved_notes.save(CAR)
    if sys.platform == "win32":
        assert b"3456" not in notes_file.read_bytes()
        monkeypatch.setattr(dpapi, "dpapi", lambda *_a, **_k: _other_account())
        before = notes_file.read_bytes()
        assert saved_notes.prompt() == ""
        with pytest.raises(ValueError, match="cannot be read"):
            saved_notes.save(SKILL)
        assert notes_file.read_bytes() == before
    else:
        assert notes_file.stat().st_mode & 0o777 == 0o600


def _other_account():
    raise OSError("Key not valid for use in specified state")


def test_notes_are_corrected_in_place_and_numbers_are_never_used_again():
    saved_notes.save(CAR)
    saved_notes.save(f"  {CAR}\n")  # said twice
    saved_notes.save(SKILL, "S")
    saved_notes.save("차 번호는 34나 5678", "M1")
    assert _kept() == ["M1 차 번호는 34나 5678", "S1 아침 메일"]
    saved_notes.forget("S1")
    saved_notes.save(SKILL, "S")
    assert _kept() == ["M1 차 번호는 34나 5678", "S2 아침 메일"]
    with pytest.raises(ValueError, match="there is no M2"):
        saved_notes.save("x", "M2")


def test_a_full_memory_refuses_instead_of_dropping_something():
    with pytest.raises(ValueError, match="full"):
        for i in range(100):
            saved_notes.save(f"{i} " + "가" * 400)
    assert _kept()[0].startswith("M1 0 ")


def test_when_one_file_is_damaged_the_other_still_works(notes_file):
    saved_notes.save(CAR)
    saved_notes.save(SKILL, "S")
    skills_file = notes_file.with_name("saved_skills.dat")
    skills_file.write_text("not json", encoding="utf-8")
    saved_notes.save("반말로 답하기")
    assert _kept() == [f"M1 {CAR}", "M2 반말로 답하기"]
    with pytest.raises(ValueError, match="cannot be read"):
        saved_notes.save("다른 것: 크롬 열기", "S")
    assert skills_file.read_text(encoding="utf-8") == "not json"


def test_hundreds_of_skills_fit_because_only_their_names_are_always_sent():
    for i in range(300):
        saved_notes.save(f"작업 {i}: " + "메뉴 열기 > " * 20 + "확인", "S")
    assert len(_kept()) == 300 and "메뉴" not in saved_notes.prompt() and len(saved_notes.prompt().encode()) < 10_000


@pytest.mark.parametrize("text, error", [("크롬 열기 > 메일", "NAME: STEP"), (": 크롬", "NAME: STEP"), ("가" * 81 + ": 크롬", "short name"),
                                         ("https://a.b", "NAME: STEP"), ("메일: " + "가" * 2000, "longer than 2000"), ("아침  메일: 다른 것", "S1 already has")])
def test_a_skill_needs_a_name_of_its_own_and_steps(text, error):
    saved_notes.save(SKILL, "S")
    with pytest.raises(ValueError, match=error):
        saved_notes.save(text, "S")
    saved_notes.save("포털(https://a.b) 로그인：열기 > 입력", "S")
    assert _kept() == ["S1 아침 메일", "S2 포털(https://a.b) 로그인"]


def test_a_request_that_names_a_skill_gets_its_steps_at_once_and_only_those():
    saved_notes.save(SKILL, "S")
    assert saved_notes.skills_for("크롬 꺼 줘", 10_000) == {"S1": SKILL}, "a few are all shown"
    _many_skills()
    assert saved_notes.skills_for("아침메일 좀 열어 줘", 10_000) == {"S1": SKILL}
    assert saved_notes.skills_for("크롬 열어 줘", 10_000) == saved_notes.skills_for("아침메일", 10) == {}


def test_steps_are_shown_once_and_again_when_they_change(tmp_path):
    async def run():
        saved_notes.save(SKILL, "S")
        _many_skills()
        new = f"{SKILL} > 날씨 보기"
        rt, llm, shown = _runtime(tmp_path, 'done "ok"\n', 'done "ok"\n', f'remember S1 "{new}"\ndone "saved"\n', 'done "ok"\n', 'forget S1\ndone "saved"\n')
        await rt.submit_text("크롬 열어 줘")
        assert rt.memory.tagged_texts("skills") == [] and "- S1 아침 메일\n" in llm.systems[0] and STEPS not in llm.systems[0]
        await rt.submit_text("아침 메일 해 줘")
        await rt.submit_text("아침 메일에 날씨도 추가해")
        assert len(rt.memory.tagged_texts("skills")) == 1 and f"\nS1 {SKILL}\n" in rt.memory.tagged_texts("skills")[0]
        await rt.submit_text("아침 메일 해 줘")
        assert len(rt.memory.tagged_texts("skills")) == 2 and f"\nS1 {new}\n" in rt.memory.tagged_texts("skills")[1]
        await rt.submit_text("아침 메일 스킬 지워 줘")
        await rt.submit_text("아침 메일 해 줘")
        assert "S1 (deleted" in rt.memory.tagged_texts("skills")[2] and shown[-1] == f"🗑️ {new}" and "- S1 " not in llm.systems[-1]
        await rt.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("before, after, first", [("", 'done "ok"\n', []), ('say "볼게요"\n', 'open_app "Edge"\n', ["say"])])
def test_the_model_opens_a_skill_and_then_does_it(tmp_path, before, after, first):
    async def run():
        saved_notes.save(SKILL, "S")
        _many_skills()
        rt, llm, shown = _runtime(tmp_path, f"{before}open_skill S1\n{after}", 'open_app "Chrome"\n', 'done "ok"\n')
        result = await rt.submit_text("편지 온 거 있나 봐 줘")
        verbs = [a["verb"] for s in result["steps"] for a in s["actions"]]
        assert STEPS not in llm.prompts[0] and f"open_skill S1 ({SKILL}) -> OK" in llm.prompts[1]
        assert verbs == [*first, "open_skill", "open_app", "done"], "nothing chosen before the steps were seen"
        assert not any(STEPS in text for text in shown)
        await rt.aclose()

    asyncio.run(run())


def test_a_skill_is_opened_for_a_watch_too_but_not_outside_the_desktop(tmp_path):
    async def run():
        saved_notes.save(SKILL, "S")
        buf = BytesIO()
        Image.new("RGB", (64, 36)).save(buf, "JPEG")
        frame = ScreenFrame(jpeg_bytes=buf.getvalue(), width=64, height=36, seq=1)
        rt, llm, _ = _runtime(tmp_path, "open_skill S1\n", "noop\n")
        await rt._run_goal("screen", source="screen_watch", proactive_watch=True, watch_frame=frame)
        assert STEPS in llm.prompts[1]
        await rt.aclose()

        rt, llm, _ = _runtime(tmp_path, "open_skill S1\n", history=HistoryStore(str(tmp_path / "runs"), session_id="api"))
        await rt.submit_text("아침 메일 해 줘")
        assert "there is no skill S1" in llm.prompts[1] and not any(STEPS in str(t.text) for t in rt.memory._turns)
        await rt.aclose()

    asyncio.run(run())


def test_steps_that_the_model_has_not_seen_are_never_replaced(tmp_path):
    async def run():
        saved_notes.save(SKILL, "S")
        _many_skills()
        change = 'remember S1 "편지: 날씨 보기"\ndone "saved"\n'
        rt, llm, shown = _runtime(tmp_path, change, "open_skill S1\n", change)
        await rt.submit_text("편지 보는 거에 날씨도 추가해")
        assert "`open_skill S1` first" in llm.checks[0] and shown == [] and saved_notes.skills()["S1"] == SKILL
        await rt.submit_text("편지 보는 거에 날씨도 추가해")
        assert saved_notes.skills()["S1"] == "편지: 날씨 보기"
        await rt.aclose()

    asyncio.run(run())
