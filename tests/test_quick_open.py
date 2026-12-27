"""Quick opens: the user's own names for apps and sites, which the AI saves and corrects, and which open without it."""
from __future__ import annotations

import asyncio
import os
import sys
from io import BytesIO

import pytest
from PIL import Image
from test_saved_notes import _runtime

from skydive_agent.actions import windows_executor as win
from skydive_agent.actions.parser import LineActionParser, known_app, match_instant_partial_prep, match_quick_open, parse_action_line
from skydive_agent.agent import runtime
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.context import saved_notes
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame

KAKAO, POT = r"C:\Program Files (x86)\Kakao\KakaoTalk.exe", r"C:\Start Menu\PotPlayer 64 bit.lnk"
SITE = "https://www.naver.com/?a=1&b=2"


@pytest.fixture(autouse=True)
def notes_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYDIVE_NOTES_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("SKYDIVE_TASK_ROUTES", str(tmp_path / "user" / "task_routes.jsonl"))


@pytest.fixture(autouse=True)
def started(monkeypatch):
    """What Windows would have started."""
    calls: list[str] = []
    monkeypatch.setattr(os, "startfile", calls.append, raising=False)
    return calls


@pytest.fixture
def on_screen(monkeypatch):
    """What is at a point of the screen, by its x."""
    monkeypatch.setattr(runtime, "quick_open_target", lambda args, *_: {1: KAKAO, 2: POT}[args["x"]] if "x" in args else args["text"])


class _Executor:
    def __init__(self, broken=()):
        self.done, self.broken = [], broken

    async def execute(self, cmd, frame):
        self.done.append(cmd.raw)
        ok = str(cmd.args.get("text")) not in self.broken
        return ActionResult(command=cmd, ok=ok, error=None if ok else "file not found")


def _gui(rt):
    return [raw for raw in rt.executor.done if raw.startswith("open_")]


@pytest.mark.parametrize("line, args", [
    ('quick_open "카톡, 카카오톡" 812 440', {"names": ["카톡", "카카오톡"], "x": 812, "y": 440}),
    ("quick_open “카톡” “카카오톡 PC”", {"names": ["카톡"], "text": "카카오톡 PC"}),
    ("quick_open '네이버' https://naver.com", {"names": ["네이버"], "text": "https://naver.com"}),
])
def test_the_command_is_read(line, args):
    cmd = parse_action_line(line)
    assert (cmd.verb, cmd.args) == ("quick_open", args)


def test_the_command_is_read_from_a_tool_call_block():
    def block(**params):
        inner = "".join(f'<｜DSML｜parameter name="{k}">{v}</｜DSML｜parameter>\n' for k, v in params.items())
        return LineActionParser().feed(f'<｜DSML｜invoke name="quick_open">\n{inner}</｜DSML｜invoke>\n')[0].args

    assert block(name="카톡", x=1, y=2) == {"names": ["카톡"], "x": 1, "y": 2}
    assert block(name="네이버", text="https://naver.com") == {"names": ["네이버"], "text": "https://naver.com"}


@pytest.mark.parametrize("text, partial, whole", [
    ("카톡 열어줘", True, True),
    ("야, 카카오 톡 좀 열어 주실래요?", True, True),
    ("카톡 앱을 실행해 줘", True, True),
    ("카톡 열어줄 수 있어?", True, True),
    ("please open 카톡", True, True),
    ("카톡 열고 엄마한테 늦는다고 해줘", True, False),
    ("카톡 열어줘 그리고 계산기도", True, False),
    ("카톡 열어줘 하면 이거 열어주면 되는거야", False, False),
    ("카톡 열어줘 했는데 왜 팟플레이어를 열어?", False, False),
    ("이건 카톡이 아닌데? 이걸 왜 연거야?", False, False),
    ("카톡 설정 열어줘", False, False),
    ("카톡 열지 마", False, False),
])
def test_only_a_request_to_open_it_opens_it(text, partial, whole):
    saved_notes.save_quick_opens(["카톡", "카카오톡"], KAKAO)
    assert (match_quick_open(text, target="windows") is not None) is partial
    assert (match_quick_open(text, target="windows", whole=True) is not None) is whole
    assert match_quick_open(text, target="android") is None


def test_the_users_name_comes_before_the_built_in_one_and_is_a_whole_word():
    saved_notes.save_quick_opens(["크롬"], POT)
    saved_notes.save_quick_opens(["chat"], SITE)
    assert match_instant_partial_prep("크롬 열어줘", target="windows").raw == 'open_app "크롬"'
    assert match_instant_partial_prep("크롬 열어줘", target="android").raw == 'open_app "Google Chrome"'
    assert match_quick_open("open chat", target="windows").raw == f'open_url "{SITE}"'
    assert match_quick_open("open chatgpt", target="windows") is None


def test_what_the_ai_saves_opens_without_it_also_after_a_restart(tmp_path, on_screen):
    async def run():
        rt, llm, shown = _runtime(tmp_path, 'quick_open "카톡, 카카오톡" 1 5\ndone "saved"\n')
        rt.executor = _Executor()
        assert (await rt.submit_text("이 노란 메신저는 카카오톡인데 카톡이라 그래. 카톡 열어줘 하면 이거 열어"))["status"] == "completed"
        assert shown == ["⚡ 카톡, 카카오톡 → KakaoTalk"] and not _gui(rt) and not llm.checks
        await rt.aclose()

        rt, llm, _ = _runtime(tmp_path)
        rt.executor = _Executor()
        assert (await rt.submit_text("카톡 열어줘"))["status"] == "completed"
        assert _gui(rt) == ['open_app "카톡"'] and not llm.prompts and not llm.checks
        await rt.submit_text("안녕")
        assert "- 카톡, 카카오톡 -> KakaoTalk" in llm.systems[-1] and "Program Files" not in llm.systems[-1]
        await rt.aclose()

    asyncio.run(run())


def test_the_ai_corrects_a_wrong_one(tmp_path, on_screen):
    saved_notes.save_quick_opens(["카톡", "카카오톡"], POT)

    async def run():
        rt, llm, shown = _runtime(tmp_path, 'quick_open "카톡, 카카오톡" 1 5\nopen_app "카톡"\n', 'done "ok"\n', 'forget "카톡"\ndone "ok"\n')
        rt.executor = _Executor()
        await rt.submit_text("카톡 열어줘")
        await rt.submit_text("이건 카톡이 아닌데? 팟플레이어잖아. 이걸 왜 연거야?")
        assert "카톡 열어줘" in str(rt.memory.messages()) and "- 카톡, 카카오톡 -> PotPlayer 64 bit" in llm.systems[0]
        assert saved_notes.quick_opens() == {"카톡": KAKAO, "카카오톡": KAKAO}
        assert _gui(rt) == ['open_app "카톡"'] * 2
        await rt.submit_text("카톡은 이제 등록에서 빼줘")
        assert list(saved_notes.quick_opens()) == ["카카오톡"] and shown[-1] == "🗑️ 카톡 → KakaoTalk"
        await rt.aclose()

    asyncio.run(run())


def test_what_is_still_wrong_is_not_opened_again(tmp_path, monkeypatch):
    saved_notes.save_quick_opens(["카톡"], POT)

    def unknown(*_):
        raise ValueError("no such app")

    async def run():
        monkeypatch.setattr(runtime, "quick_open_target", unknown)
        rt, llm, _ = _runtime(tmp_path, 'quick_open "카톡" "KakaoTalk"\nopen_app "카톡"\n', 'done "ok"\n')
        rt.executor = _Executor()
        await rt.submit_text("이건 카톡이 아닌데?")
        assert not _gui(rt) and "no such app" in llm.prompts[1]
        await rt.aclose()

    asyncio.run(run())


def test_the_ai_goes_on_if_it_does_not_open(tmp_path):
    saved_notes.save_quick_opens(["카톡"], KAKAO)

    async def run():
        rt, llm, _ = _runtime(tmp_path, 'open_app "카카오톡"\n', 'done "ok"\n')
        rt.executor = _Executor(broken=["카톡"])
        await rt.submit_text("카톡 열어줘")
        assert _gui(rt) == ['open_app "카톡"', 'open_app "카카오톡"'] and "file not found" in llm.prompts[0]
        await rt.aclose()

    asyncio.run(run())


def test_a_request_with_more_in_it_goes_to_the_ai(tmp_path):
    saved_notes.save_quick_opens(["카톡"], KAKAO)

    async def run():
        rt, llm, _ = _runtime(tmp_path)
        rt.executor = _Executor()
        await rt.submit_text("카톡 열고 엄마한테 늦는다고 해줘")
        assert len(llm.prompts) == 1 and not _gui(rt)
        await rt.aclose()

    asyncio.run(run())


def test_spoken_it_opens_once(tmp_path):
    saved_notes.save_quick_opens(["카톡"], KAKAO)

    async def run():
        rt, llm, _ = _runtime(tmp_path)
        rt.executor = _Executor()
        assert (await rt.submit_partial_speech("카톡 열어줘"))["status"] == "early_acted"
        assert (await rt.submit_text("카톡 열어줘", source="voice"))["status"] == "completed"
        assert _gui(rt) == ['open_app "카톡"'] and not llm.prompts
        await rt.aclose()

    asyncio.run(run())


def test_the_ai_does_not_open_it_again_by_another_name(tmp_path):
    saved_notes.save_quick_opens(["카톡", "카카오톡"], KAKAO)

    async def run():
        rt, _, _ = _runtime(tmp_path, 'open_app "카카오톡"\n', 'done "ok"\n')
        rt.executor = _Executor()
        await rt.submit_partial_speech("카톡 열고")
        await rt.submit_text("카톡 열고 엄마한테 늦는다고 해줘", source="voice")
        assert _gui(rt) == ['open_app "카톡"']
        await rt.aclose()

    asyncio.run(run())
    assert known_app("카톡", target="windows") == known_app("KakaoTalk", target="windows") == "kakaotalk"


def test_nothing_on_the_screen_or_in_half_a_sentence_saves_one(tmp_path, on_screen):
    async def run():
        buf = BytesIO()
        Image.new("RGB", (64, 36)).save(buf, "JPEG")
        frame = ScreenFrame(jpeg_bytes=buf.getvalue(), width=64, height=36, seq=1)
        rt, llm, shown = _runtime(tmp_path, *['quick_open "카톡" 1 5\n'] * 2)
        await rt._run_goal("screen", source="screen_watch", proactive_watch=True, watch_frame=frame)
        await rt._run_goal("이건 카톡", source="voice_partial", early_partial=True)
        assert len(llm.prompts) == 2 and not saved_notes.quick_opens() and not shown
        await rt.aclose()

    asyncio.run(run())


def test_a_name_that_cannot_be_kept_is_refused():
    for names in ([], [""], ["?!"], ["가" * 41]):
        with pytest.raises(ValueError):
            saved_notes.save_quick_opens(names, KAKAO)
    saved_notes.save_quick_opens(["카 톡"], POT)
    saved_notes.save_quick_opens(["카톡"], KAKAO)
    assert saved_notes.quick_opens() == {"카톡": KAKAO}


def test_only_windows_is_told_of_it():
    assert "quick_open" in build_system_prompt("windows")
    for target in ("macos", "linux", "android"):
        assert "quick_open" not in build_system_prompt(target).lower() and "__QUICK" not in build_system_prompt(target)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_windows_starts_what_was_saved(started):
    saved_notes.save_quick_opens(["카톡"], KAKAO)
    saved_notes.save_quick_opens(["네이버"], SITE)
    executor = win.WindowsExecutor(app_open_wait_ms=0)
    for name in ("카톡", "네이버"):
        assert asyncio.run(executor.execute(ActionCommand("open_app", {"text": name}, ""), None)).ok
    assert started == [KAKAO, SITE]  # a plain `open_app` would refuse the `&`


@pytest.mark.parametrize("said, target", [
    ("PotPlayer 64 bit", "PotPlayer 64 bit.lnk"),
    ("KakaoTalk", "카카오톡.lnk"),
    ("naver.com", "https://naver.com"),
    (SITE, SITE),
    ("설정", "ms-settings:"),
    ("PotPlayer", None),  # it could be the one that uninstalls it
    (r"C:\Windows\notepad.exe", None),
    ("file:///C:/x", None),
    ("javascript:alert(1)", None),
])
def test_only_what_surely_opens_is_saved(tmp_path, monkeypatch, said, target):
    links = [tmp_path / "Uninstall PotPlayer.lnk", tmp_path / "PotPlayer 64 bit.lnk", tmp_path / "카카오톡.lnk"]
    links[2].write_bytes(b"L\0" + r"C:\Kakao\KakaoTalk.exe".encode("utf-16-le"))
    monkeypatch.setattr(win, "_windows_shortcuts", lambda: iter(links))
    if target is None:
        with pytest.raises(ValueError):
            win.quick_open_target({"text": said}, None, "pixel")
    else:
        assert win.quick_open_target({"text": said}, None, "pixel").endswith(target)


@pytest.mark.parametrize("target, shown", [
    (KAKAO, "KakaoTalk"), (POT, "PotPlayer 64 bit"), (SITE, SITE),
    (r"shell:AppsFolder\Microsoft.WindowsCalculator_8wekyb3d8bbwe!App", "Microsoft.WindowsCalculator"),
])
def test_a_target_is_shown_without_its_folder(target, shown):
    assert saved_notes.shown_target(target) == shown
