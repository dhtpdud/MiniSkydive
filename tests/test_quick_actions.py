"""Quick actions: a whole request that is one key, one scroll, one place for the window or one named button, done without the AI."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_keep_requests import _frame
from test_quick_open import _Executor
from test_saved_notes import _runtime
from test_task_crew import MINE, OMOK, TRAVEL, _playing, _World
from test_wake_word import _say, _scripted_session, _until

from skydive_agent.actions import quick_actions, risky, uia
from skydive_agent.actions import windows_executor as win
from skydive_agent.actions.parser import known_app, match_instant_partial_prep, match_quick_open, parse_action_line
from skydive_agent.actions.quick_actions import Wish, act, aim, aim_at, match_quick_action, pressed_names, taught_action
from skydive_agent.agent import controls
from skydive_agent.agent_screen.worker import Window
from skydive_agent.api.skydive_session import SkydiveAppSession, translate_command_to_skydive
from skydive_agent.context import saved_notes
from skydive_agent.types import ActionCommand, ActionResult

DOWN, UP, SOFTER, LOUDER = "scroll 480", "scroll -480", "press " + "+".join(["volume_down"] * 5), "press " + "+".join(["volume_up"] * 5)


@pytest.fixture(autouse=True)
def notes_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYDIVE_NOTES_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("SKYDIVE_TASK_ROUTES", str(tmp_path / "user" / "task_routes.jsonl"))


class _Desk:
    """One window of `program` at the left half of the screen, and what was done to it."""

    def __init__(self):
        self.program_name, self.at_pointer, self.covered, self.done, self.stuck = "chrome.exe", (5000, 5000), [], [], False
        self.open = [Window(7, 70, 0, (0, 0, 800, 600), False, False, False)]
        self.is_maximized, self.fixed, self.least = False, False, 0  # the least width it takes

    windows = lambda self: self.open  # noqa: E731
    program = lambda self, pid: self.program_name  # noqa: E731
    pointer = lambda self: self.at_pointer  # noqa: E731

    def at(self, x, y):
        return 7 if x < 800 and y < 600 and (x, y) not in self.covered else 99

    def front(self, handle):
        if self.stuck:
            raise RuntimeError("your window could not be brought to the front")
        self.done.append(("front", handle))

    def show(self, handle, how):
        self.done.append((how, handle))
        return not self.stuck

    maximized = lambda self, handle: self.is_maximized  # noqa: E731
    resizes = lambda self, handle: not self.fixed  # noqa: E731

    def place(self, handle, rect):
        self.front(handle)
        left, top, right, bottom = rect
        self.done.append(there := (left, top, max(right, left + self.least), bottom))
        return there

    def put_back(self, handle, rect, maximized):
        self.done.append(("back", rect, maximized))


@pytest.fixture
def desk(monkeypatch):
    desk = _Desk()
    monkeypatch.setattr(quick_actions, "_desk", lambda: desk)
    monkeypatch.setattr(quick_actions, "users_window", lambda: desk.open[0] if desk.open else None)
    monkeypatch.setattr(win, "windows_monitor_at", lambda *_: SimpleNamespace(bounds=(0, 0, 1920, 1080), work=(0, 0, 1920, 1040)))
    monkeypatch.setattr(risky, "_class", lambda _: "ConsoleWindowClass" if desk.program_name == "bash.exe" else "")
    return desk


@pytest.mark.parametrize("do, texts", [
    (DOWN, "아래로 좀 내려 줘|스크롤 내려 주세요.|아래로|음, 밑으로 내려줄래?|화면좀내려줘요|한 번 더 아래로|더 아래로|scroll down please|Can you scroll down?|向下滚动|请往下翻"),
    ("scroll 180", "조금만 아래로|아래로 살짝 내려 줘|scroll down a little bit|往下滚动一点"),
    ("scroll 1200", "밑으로 쭉 내려줘|아래로 많이 내려 주세요|아래로 아래로 아래로"),
    (UP, "위로|위로 좀 올려 줘|스크롤 올려|위로 스크롤해 줘|scroll up|scroll back up|请向上滚动"),
    ("press ctrl+home", "맨 위로|제일 위로 올려 줘|scroll to the top|滚动到顶部"),
    ("press ctrl+end", "맨 아래로 내려 줘|끝까지 내려 줘|go to the bottom of the page|到最下面"),
    ("press ctrl+tab", "다음 탭으로 가 줘|다음 탭|옆 탭으로 넘어가 줘|next tab|切换到下一个标签页"),
    ("press ctrl+shift+tab", "이전 탭|왼쪽 탭으로 가 줘|go to the previous tab|上一个标签"),
    ("press ctrl+t", "새 탭|새 탭 하나 열어 주세요|새 탭 하나만 열어 줘|open a new tab|打开新标签页|新建标签页|开个新标签"),
    ("press ctrl+w", "탭 닫아 줘|이 탭 좀 닫아줘|close this tab|关闭标签页"),
    ("press ctrl+shift+t", "방금 닫은 탭 다시 열어 줘|reopen the last closed tab"),
    ("press alt+left", "뒤로|뒤로 가 줘|이전 페이지로 가 줘|go back|后退"),
    ("press alt+right", "앞으로 가 줘|go forward|前进"),
    ("press f5", "새로고침|새로 고침 좀 해 주세요|이 페이지 새로고침해줘|refresh the page|刷新一下"),
    (SOFTER, "소리 좀 줄여 줘|볼륨 낮춰줘|소리를 작게 해 주세요|turn the volume down|volume down|音量调小"),
    (LOUDER, "소리 키워|볼륨 좀 올려 줘|소리 좀 더 크게 해 줘|turn up the volume|把声音调大"),
    ("press volume_down+volume_down", "소리 조금만 줄여 줘|声音小一点|小声点|小点声|把声音关小一点"),
    ("press volume_up+volume_up", "大点声|大声点儿|声音大点"),
    ("press volume_mute", "음소거|음소거해 줘|소리 꺼 줘|mute|静音"),
    ("press play_pause", "일시정지|노래 멈춰 줘|영상 잠깐 멈춰 줘|재생|다시 재생해 줘|pause the video|resume|暂停|继续播放"),
    ("press media_next", "다음 곡|다음 노래 틀어 줘|skip this song|下一首|换一首"),
    ("press media_prev", "이전 곡|previous track|上一首歌"),
    ("press win+d", "바탕화면 보여 줘|창 다 내려 줘|show desktop|显示桌面"),
    ("minimize", "창 최소화해 줘|이 창 내려 줘|minimize the window|最小化窗口"),
    ("maximize", "창 최대화|화면 최대화해 줘|maximize|最大化"),
    ("left half", "이 창 왼쪽 반에 붙여 줘|창 왼쪽 반으로|왼쪽 절반에 놓아 줘|창 왼쪽에 붙여 줘|snap left|move the window to the left half of the screen|把窗口放到左半边"),
    ("right half", "이 창 오른쪽 반에 붙여 줘|창을 오른쪽으로 붙여 줘|화면 오른쪽 반으로 좀 옮겨 줘|snap this window to the right|put it on the right half|窗口右半屏"),
    ("press ctrl+c", "복사|복사해 줘|선택한 거 복사해 줘|copy|复制"),
    ("press ctrl+v", "붙여넣기|붙여 넣어 줘|paste|粘贴"),
    ("press ctrl+a", "전체 선택|모두 선택해 줘|select all|全选"),
    ("press ctrl+=", "확대|화면 확대해 줘|글씨 좀 키워 줘|zoom in|放大"),
    ("press ctrl+-", "축소해 줘|zoom out|缩小"),
    ("press ctrl+0", "확대 원래대로|reset zoom|恢复默认大小"),
])
def test_what_needs_no_ai(do, texts):
    for text in texts.split("|"):
        wish = match_quick_action(text, target="windows")
        assert wish is not None and wish.do == do, text
        # Every key is one the executor knows, and comes out of the wire as it went in
        cmd = ActionCommand("press", {"keys": wish.keys}, wish.do)
        assert None not in wish.vks and (not wish.keys or parse_action_line(translate_command_to_skydive(cmd, None)[0]).args == cmd.args)
        assert all(match_quick_action(text, target=other) is None for other in ("android", "macos", "linux"))


@pytest.mark.parametrize("texts", [
    "아래로 스크롤해서 환불 규정 찾아 줘|새 탭에서 유튜브 열어 줘|소리 줄이는 방법 알려 줘|볼륨 30으로 맞춰 줘|복사한 거 메일로 보내 줘",
    "위로해 줘|위로 좀 해 줘|위로가 필요해|앞으로|앞으로 어떻게 해|다음|더|닫아 줘|내려 줘|올려 줘|소리|탭|스크롤|아",
    "스크롤 내리지 마|아래로 내리고 두 번째 글 열어 줘|아래로 내리면 뭐가 있어|맨 위 글 읽어 줘|다음 페이지로 가 줘|이전 메일 보여 줘|위로 문자 보내 줘",
    "멈춰|그만|정지|취소해 줘|되돌려 줘|실행 취소|삭제해 줘|보내 줘|엔터 눌러 줘|창 닫아 줘|탭 다 닫아 줘|크롬 닫아 줘|컴퓨터 꺼 줘|화면 꺼 줘",
    "이거 복사해 줘|이 파일 복사해서 바탕화면에 붙여넣어 줘|유튜브 탭으로 가 줘|세 번째 탭|크롬에서 새 탭 열어 줘|바탕화면에 있는 파일 열어 줘|창 크기 줄여 줘",
    "아이유 노래 틀어 줘|노래 틀어 줘|영상 재생해 줘|소리 켜 줘|음소거 해제해 줘|소리가 왜 안 나와|새로고침이 뭐야|화면 확대해서 보여 줘",
    "scroll down and find the refund policy|open youtube in a new tab|how do I turn the volume down|set the volume to 30|email what I copied",
    "play some jazz|play music|next|back up my files|copy this file to the desktop|close|close all tabs|stop|delete|send|undo|don't scroll down|turn it off",
    "向下滚动找到退款规定|在新标签页打开油管|把音量调到30|取消静音|停止|播放周杰伦的歌|把复制的内容发给妈妈|下一个|关闭|删除",
    "아래로 내리지 마|스크롤 그만 내려|아래로 내려서 가격 알려줘|위로가 되네|나 좀 위로해 줘|탭 닫지 마|새 탭 열지 말고 여기서 검색해 줘|이전 탭에 있던 글 요약해 줘",
    "뒤로 물러나|뒤로 미뤄 줘|앞으로 잘 부탁해|앞으로는 존댓말로 해|앞으로도 그렇게 해 줘|음소거 풀어줘|음소거 꺼줘|소리 안 나|소리 내서 읽어 줘|노래 추천해 줘|음악 꺼 줘",
    "이 노래 제목이 뭐야|다음 곡이 뭐야|재생 목록 보여 줘|재생 속도 줄여 줘|복사가 안 돼|복사한 내용 붙여넣기 해서 보내 줘|전체 선택해서 복사해 줘|확대해석하지 마|새로고침하지 마",
    "Don't refresh|Don't go back|Go back to what you were doing|Go back to the first tab|Copy that link|Play it again|Play the next episode|Pause for a second|Turn it down",
    "Go down to the comments|Scroll down to the comments and read them|Scroll back up to the price|Close tab three|Mute my microphone|Mute him|Unmute|Turn up the brightness",
    "Go forward with the plan|Zoom meeting|Select all the red ones|Refresh my memory|Go back home|Back up|Sounds good",
    "不要刷新|别关闭标签页|返回桌面文件夹|复制链接|播放列表|继续播放上次的视频|下一步|下一个视频|声音怎么没有了|暂停更新|最大化利润|放大招|向下兼容|前进方向|大声朗读|小声说话",
    "换一首歌词|开个新文件|关小|点大声|把灯关小一点|高点|几点了|换一个",
    "왼쪽 반|왼쪽으로|왼쪽으로 옮겨 줘|이 창 왼쪽으로 옮겨 줘|오른쪽에 붙여 줘|오른쪽 모니터로 옮겨 줘|이 창 왼쪽 모니터에 붙여 줘|크롬 왼쪽 반에 붙여 줘|오른쪽 반만 확대해 줘",
    "창 두 개 반반으로 놓아 줘|반으로 줄여 줘|사진 왼쪽 반에 글씨 넣어 줘|move left|turn right|the left half of the text|left|左边|로그인 눌러 줘|click Sign in",
    "", "  ...  ", "아래로 " * 40,
])
def test_everything_else_goes_to_the_ai(texts):
    assert [t for t in texts.split("|") if match_quick_action(t, target="windows")] == []


@pytest.mark.parametrize("said, kept", [
    ("press ctrl+tab", "press ctrl+tab"), ("hotkey Ctrl + Tab", "press ctrl+tab"), ("press f5", "press f5"), ("press ctrl++", "press ctrl+="),
    ("press PageDown", "press pagedown"), ("press win+shift+s", "press win+shift+s"), ("press alt+tab", "press alt+tab"),
    ("press media_next", "press media_next"), ("press ctrl+w", "press ctrl+w"), ("scroll 600", "scroll 600"), ("scroll 640 360 0 -300", "scroll -300"),
    ("KakaoTalk", ""), ("https://naver.com", ""), ("Pressing", ""),
    *((f"press {keys}", None) for keys in (
        "enter", "return", "ctrl+enter", "delete", "del", "shift+delete", "backspace", "bksp", "esc", "alt+f4", "ctrl+f4", "ctrl+q", "ctrl+x",
        "ctrl+z", "ctrl+y", "ctrl+d", "ctrl+shift+w", "alt+s", "a", "7", "shift+a", "space", "tab", ".", "nosuchkey", "f5 f5", "ctrl+")),
    ("scroll 0", None), ("scroll 99999", None), ("scroll down", None),
])
def test_only_keys_that_send_remove_and_end_nothing_get_a_name(said, kept):
    if kept is None:
        with pytest.raises(ValueError):
            taught_action(said)
    else:
        assert taught_action(said) == kept


def test_the_ai_saves_a_key_and_from_then_on_it_needs_no_ai(tmp_path, desk):
    async def run():
        rt, llm, shown = _runtime(
            tmp_path, 'quick_open "다음 장, 다음 슬라이드" press pagedown\ndone "saved"\n', 'quick_open "보내기" press enter\ndone "ok"\n', 'done "no"\n')
        rt.executor = _Executor()
        await rt.submit_text("다음 장 하면 페이지 다운 눌러")
        assert shown == ["⚡ 다음 장, 다음 슬라이드 → press pagedown"]
        await rt.submit_text("보내기 하면 엔터 눌러")
        assert "no name for a key that sends" in llm.prompts[2] and list(saved_notes.quick_opens()) == ["다음 장", "다음 슬라이드"]
        await rt.aclose()

        rt, llm, shown = _runtime(tmp_path, 'done "ok"\n', 'forget "다음 장"\ndone "ok"\n')
        rt.executor, rt.cfg.agent.dry_run = _Executor(), False
        for text in ("다음 장", "다음 슬라이드로 좀 가 줘", "다음 슬라이드 버튼 눌러 주세요"):
            assert (await rt.submit_text(text))["status"] == "completed"
        assert rt.executor.done == ["press pagedown"] * 3 and desk.done == [("front", 7)] * 3 and not llm.prompts and not llm.checks
        rt.cfg.agent.dry_run = True
        await rt.submit_text("다음 장에는 뭐가 있어?")
        assert "- 다음 장, 다음 슬라이드 -> press pagedown" in llm.systems[0]
        assert "다음 슬라이드로 좀 가 줘" in str(rt.memory.messages())  # and what it has done for that
        await rt.submit_text("다음 장은 잊어 줘")
        assert shown == ["🗑️ 다음 장 → press pagedown"] and match_quick_action("다음 장", target="windows") is None
        await rt.aclose()

    asyncio.run(run())


def test_the_users_own_name_comes_first_and_opens_nothing(monkeypatch):
    started: list[str] = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)
    saved_notes.save_quick_opens(["다음 탭", "크롬"], "press ctrl+pagedown")
    saved_notes.save_quick_opens(["더"], "scroll 300")
    assert match_quick_action("다음 탭으로 가 줘", target="windows") == Wish("press ctrl+pagedown")
    assert match_quick_action("다음 탭으로 가 줘", target="windows", taught=False).do == "press ctrl+tab"
    assert match_quick_action("더", target="windows").do == "scroll 300" and match_quick_action("해 줘", target="windows") is None
    assert match_quick_open("다음 탭 열어 줘", target="windows") is None
    assert match_instant_partial_prep("크롬 열어 줘", target="windows").raw == 'open_app "Google Chrome"'
    assert known_app("다음 탭", target="windows") == saved_notes.shown_target("press ctrl+pagedown") == "press ctrl+pagedown"
    if sys.platform == "win32":
        monkeypatch.setattr(win.shutil, "which", lambda _: None)
        monkeypatch.setattr(win, "_windows_shortcuts", lambda: iter(()))
        asyncio.run(win.WindowsExecutor(app_open_wait_ms=0).execute(ActionCommand("open_app", {"text": "다음 탭"}, ""), None))
        assert not any("press" in str(what) for what in started)


def test_every_name_that_the_app_shows_as_saved_works():
    from skydive_agent.context.saved_notes import save_quick_opens

    does = lambda text: (wish := match_quick_action(text, target="windows")) and wish.do  # noqa: E731
    for name in ("다시", "빨리", "지금", "now", "봐", "줘", "한 번 더"):  # words that make other requests only politer
        save_quick_opens([name], "press ctrl+l")
        assert does(name) == does(f"{name}!") == "press ctrl+l", name
    save_quick_opens(["더 아래로"], "scroll 1000")
    assert (does("더 아래로"), does("더 아래로 가 줘"), does("아래로"), does("좀 아래로"), does("아래로 조금만")) == ("scroll 1000", "scroll 1000", DOWN, DOWN, "scroll 180")
    save_quick_opens(["아래로"], "scroll 700")
    assert (does("더 아래로 가 줘"), does("아래로"), does("좀 더 아래로"), does("좀 아래로 가 줘")) == ("scroll 1000", "scroll 700", "scroll 700", "scroll 700")


def test_it_goes_to_the_window_the_user_works_in(desk):
    def at(space="pixel"):
        cmd, frame = (quick := aim(Wish(DOWN), space)).cmd, quick.frame
        assert parse_action_line(cmd.raw).args == cmd.args and frame.bounds == (0, 0, 1920, 1080)
        return win.map_windows_coords(cmd.args["x"], cmd.args["y"], frame=frame, primary_bounds=(0, 0, 9, 9), coord_space=space)

    def near(a, b):
        return all(abs(x - y) <= 2 for x, y in zip(a, b))

    assert near(at(), (400, 300)) and near(at("normalized"), (400, 300))  # the pointer is somewhere else, over MiniSkydive's bar for example
    desk.at_pointer = (700, 80)
    assert near(at(), (700, 80))
    desk.at_pointer, desk.covered = (5000, 5000), [(400, 300)]  # by a window of somebody else
    assert near(at(), (200, 150))
    assert aim(Wish("press ctrl+tab", "tabs"), "pixel").window == 7

    desk.open.append(Window(8, 70, 0, (0, 0, 900, 700), False, False, False))
    desk.open[0] = Window(7, 70, 8, (0, 0, 800, 600), True, False, False)  # a dialog of the other
    assert aim(Wish("minimize"), "pixel").window == 8 and aim(Wish("minimize"), "pixel").cmd.raw == "press win+down"

    desk.open.clear()  # the bare desktop
    assert aim(Wish(DOWN), "pixel") is None and aim(Wish("press f5"), "pixel") is None
    assert aim(Wish("press win+e"), "pixel").window == 0 and aim(Wish(SOFTER), "pixel").window == 0


@pytest.mark.parametrize("program, for_the_ai", [
    ("chrome.exe", set()), ("explorer.exe", {"확대", "닫은 탭 열어 줘"}), ("winword.exe", {"확대", "새 탭", "새로고침", "닫은 탭 열어 줘"}),
    ("windowsterminal.exe", {"확대", "새 탭", "새로고침", "닫은 탭 열어 줘", "복사해 줘"}),  # Ctrl+C would stop what runs there
    ("bash.exe", {"확대", "새 탭", "새로고침", "닫은 탭 열어 줘", "복사해 줘"}),  # in a classic console of its own
])
def test_a_key_that_may_mean_something_else_there_is_left_to_the_ai(desk, program, for_the_ai):
    desk.program_name = program
    texts = ["확대", "새 탭", "새로고침", "닫은 탭 열어 줘", "복사해 줘", "아래로", "맨 위로", "소리 키워"]
    assert {t for t in texts if aim(match_quick_action(t, target="windows"), "pixel") is None} == for_the_ai


def test_the_window_is_in_front_before_the_key(desk):
    async def run():
        async def execute(cmd, frame):
            desk.done.append(cmd.raw)
            return ActionResult(cmd)

        async def do(text, **how):
            desk.done.clear()
            res = await act(aim(match_quick_action(text, target="windows"), "pixel"), execute, **how)
            return res.ok, desk.done[:]

        assert await do("새로고침") == (True, [("front", 7), "press f5"])
        assert await do("소리 줄여 줘") == (True, ["standby", SOFTER]) and await do("음소거") == (True, ["press volume_mute"])
        assert await do("창 최소화") == (True, [("minimize", 7)])
        assert (await do("아래로"))[1][0].startswith("scroll ") and await do("새로고침", dry_run=True) == (True, ["press f5"])
        desk.stuck = True
        assert await do("새로고침") == (False, []) and await do("창 최대화") == (False, [("maximize", 7)])

    asyncio.run(run())


def test_a_window_goes_to_one_half_of_its_monitor(desk, monkeypatch):
    async def run():
        async def do(text):
            desk.done.clear()
            res = await act(aim(match_quick_action(text, target="windows"), "pixel"), None)
            return res, desk.done[:]

        left, right = "이 창 왼쪽 반에 붙여 줘", "이 창 오른쪽 반에 붙여 줘"
        res, done = await do(left)
        assert res.ok and res.command.raw == "press win+left" and done == [("front", 7), (0, 0, 960, 1040)]
        assert (await do(left))[1] == done and (await do(right))[1][-1] == (960, 0, 1920, 1040)  # not back to where it was, as the keys do
        monkeypatch.setattr(win, "windows_monitor_at", lambda x, y: SimpleNamespace(bounds=(-2560, -300, 2560, 1440), work=(-2560, -300, 0, 1100)))
        assert (await do(right))[1][-1] == (-1280, -300, 0, 1100)

        desk.least, desk.is_maximized = 1500, True
        res, done = await do(left)
        assert not res.ok and "that small" in res.error and done[-1] == ("back", (0, 0, 800, 600), True)
        desk.stuck = True
        assert not (await do(left))[0].ok
        desk.fixed = True
        assert aim(Wish("left half"), "pixel") is None
        desk.open = [Window(7, 70, 8, (0, 0, 300, 200), True, False, False), Window(8, 70, 0, (0, 0, 900, 700), False, False, False)]
        desk.fixed = False
        assert aim(Wish("left half"), "pixel").cmd.args["window"] == 8  # not the dialog of it

    asyncio.run(run())


@pytest.mark.parametrize("name, texts", [
    ("로그인", "로그인 눌러 줘|로그인 버튼 좀 눌러 줘.|로그인을 클릭해 주세요|음, 로그인 버튼 눌러줄래?|로그인 클릭"),
    ("회원가입", "회원 가입 눌러 줘|회원가입 버튼 클릭해 줘"), ("다시시도", "다시 시도 눌러 줘"), ("더보기", "더 보기 한 번 눌러 줘"),
    ("홈", "홈 눌러 줘"), ("home", "click Home"), ("signin", 'click Sign in|please click on the "Sign in" button|Can you press sign in please?'),
    ("登录", "点击登录|请点一下登录按钮"),
    ("", "엔터 눌러 줘|엔터를 눌러 줘|엔터 버튼 좀 눌러 줘|탭을 눌러 줘|스페이스바를 눌러 줘|5를 눌러 줘|press the enter button|탭 키 눌러 줘|press enter|press home|press 5|5 눌러 줘|로그인 누르지 마|로그인 눌러도 돼?|로그인해 줘|눌러 줘|클릭|아래로|창 닫아 줘|" + "아" * 70 + " 눌러 줘"),
])
def test_which_words_name_a_button(name, texts):
    for text in texts.split("|"):
        names = pressed_names(text, target="windows")
        assert name in names if name else not names, text
        assert "유튜브" not in pressed_names("유튜브 탭 눌러 줘", target="windows")  # a link on the page may have that name
        assert not pressed_names(text, target="android")


class _Page:
    """The controls of the user's window, for `aim_at`."""

    def __init__(self, *names):
        self.controls = [uia.Control(str(n), "button", name, (100, 40 * n + 10, 80, 30), window=7) for n, name in enumerate(names)]
        self.moves, self.whole, self.covered, self.asleep = 0, True, False, 0

    def typed(self, window, **_):
        self.asleep -= 1  # a browser tells of its page only a little after it was first asked
        return [uia.Control("page", "text", "a page", (0, 0, 9, 9), window=window)] if self.asleep < 0 else []

    def read(self, window, **_):
        return self.controls[:] if self.whole else uia.Part(self.controls)

    def now(self, control, **_):
        if self.covered:
            return None
        here = next((c for c in self.controls if c.id == control.id), None)
        return here and replace(here, bounds=(here.bounds[0], here.bounds[1] + self.moves, *here.bounds[2:]))

    def at(self, x, y, **_):
        return next((c for c in self.controls if c.bounds[1] <= y < c.bounds[1] + 30), None)


@pytest.fixture
def page(desk, monkeypatch):
    def show(*names):
        page = _Page(*names)
        eyes = SimpleNamespace(read=page.read, now=page.now, at=page.at, typed=page.typed)
        monkeypatch.setattr(risky, "_class", lambda _: "Chrome_WidgetWin_1")
        monkeypatch.setattr(quick_actions, "_PAGE_S", 0.2)
        monkeypatch.setattr(controls, "uia", eyes)
        for name, what in vars(eyes).items():
            monkeypatch.setattr(uia, name, what)
        return page

    return show


def test_a_button_is_only_pressed_if_no_other_one_can_be_meant(page):
    def clicks(text, space="pixel"):
        quick = aim_at(pressed_names(text, target="windows"), space)
        return quick and (quick.cmd.raw, win.map_windows_coords(
            quick.cmd.args["x"], quick.cmd.args["y"], frame=quick.frame, primary_bounds=(0, 0, 9, 9), coord_space=space))

    page("도움말", "로그인", "저장(S)", "+1", "다시 시도", "시도")
    for space in ("pixel", "normalized"):
        raw, (x, y) = clicks("로그인 버튼 눌러 줘", space)
        assert raw == 'click "로그인"' and abs(x - 140) <= 2 and abs(y - 65) <= 2
    assert clicks("로그 눌러 줘") is None and clicks("1 클릭해 줘") is None and clicks("다시 시도 눌러 줘") is None  # never one that is only like it
    assert clicks("저장 눌러 줘") is None  # it may overwrite something

    for name in ("보내기", "결제하기", "삭제", "게시", "확인", "OK", "동의", "닫기", "주문 취소", "나가기", "오른쪽"):  # the AI looks what is asked there
        page("도움말", name)
        assert clicks(f"{name} 클릭해 줘") is None, name
    shown = page("Sign in")
    shown.asleep = 2
    assert clicks("click sign in")
    shown.asleep = 99
    assert clicks("click sign in") is None
    shown = page("취소", "로그인", "로그인")
    assert clicks("로그인 눌러 줘") is None and clicks("취소 눌러 줘")
    shown.controls[2] = replace(shown.controls[2], enabled=False)  # that may be the one they mean
    assert clicks("로그인 눌러 줘") is None
    shown.controls[2] = replace(shown.controls[2], enabled=True, kind="field", name="검색")
    assert clicks("로그인 눌러 줘") and clicks("검색 눌러 줘") is None
    shown.moves = 5
    assert clicks("로그인 눌러 줘") is None
    shown.moves, shown.covered = 0, True
    assert clicks("로그인 눌러 줘") is None
    shown.covered, shown.whole = False, False  # not all of the window is known
    assert clicks("로그인 눌러 줘") is None


def test_a_button_on_a_monitor_to_the_left(page, monkeypatch):
    monkeypatch.setattr(win, "windows_monitor_at", lambda *_: SimpleNamespace(bounds=(-2560, -300, 2560, 1440)))
    shown = page("로그인")
    shown.controls[0] = replace(shown.controls[0], bounds=(-2000, -200, 80, 30))
    monkeypatch.setattr(uia, "at", lambda *_, **__: shown.controls[0])
    quick = aim_at({"로그인"}, "normalized")
    x, y = win.map_windows_coords(quick.cmd.args["x"], quick.cmd.args["y"], frame=quick.frame, primary_bounds=(0, 0, 9, 9), coord_space="normalized")
    assert abs(x + 1960) <= 2 and abs(y + 185) <= 2


def test_a_button_is_pressed_once_and_the_rest_is_for_the_ai(tmp_path, page):
    async def run():
        session, llm = _scripted_session(tmp_path, '<gate>\ndone "ok"')
        session.runtime.cfg.agent.dry_run = session.runtime.cfg.voice.auto_standby = False
        lines = _hands(session)

        async def say(text, wait=True):
            await _say(session, text)
            if wait:
                await _until(lambda: session._active_task_id is None)

        page("로그인", "다음")
        for text in ("로그인 눌러", "줘", "다음 눌러 줘", "다음 눌러 줘"):  # "줘" is only the end of the first, but they want "다음" twice
            await say(text)
        assert [line.split()[0] for line in lines] == ["click"] * 3 and lines[0] != lines[1] == lines[2] and not llm.prompts
        assert 'click "다음"' in str(session.runtime.memory.messages())

        await say("설정 눌러 줘", wait=False)  # there is none
        await _until(lambda: llm.prompts)
        await say("줘", wait=False)
        assert len(lines) == 3 and len(llm.prompts) == 1 and not await session._act_beside("로그인 눌러 줘")  # the AI is at work in that window
        llm.gate.set()
        await _until(lambda: session._active_task_id is None)
        assert len(lines) == 3
        session.runtime.cfg.agent.read_controls = False
        assert await session.runtime.press_by_name("로그인 눌러 줘") is None
        await session.runtime.aclose()

    asyncio.run(run())


def test_the_ai_does_it_if_it_fails_or_an_early_step_has_begun_or_the_user_did_not_ask(tmp_path, desk):
    async def run():
        rt, llm, _ = _runtime(tmp_path, "scroll 5 5 0 300\n", 'done "ok"\n', 'done "ok"\n', 'done "ok"\n')
        rt.executor = _Executor()
        await rt.submit_partial_speech("스크롤을 아래로 조금", wait=True)
        await rt.submit_text("스크롤을 아래로 조금 내려 줘", source="voice")  # it has scrolled for it already
        assert rt.executor.done == ["scroll 5 5 0 300", 'done "ok"'] and len(llm.prompts) == 2
        await rt.submit_text("스크롤 내려", source="task manager")
        assert len(llm.prompts) == 3
        await rt.submit_text("스크롤 내려", source="voice")
        assert len(llm.prompts) == 3 and rt.executor.done[-1].endswith(" 0 480")
        desk.stuck, rt.cfg.agent.dry_run = True, False
        await rt.submit_text("새로고침")
        assert "could not be brought to the front" in llm.prompts[3]
        await rt.aclose()

    asyncio.run(run())


def _hands(session):
    """What reaches the client of the app."""
    lines = []

    async def request_cmd(_id, item, **_):
        lines.append(item["line"])
        return {"ok": True}

    session.request_cmd = request_cmd
    return lines


def test_said_several_times_each_one_counts(tmp_path, desk):
    async def run():
        session, llm = _scripted_session(tmp_path, 'done "ok"', '<gate>\ndone "ok"', 'done "ok"')
        session.runtime.cfg.agent.early_action_on_partial = True
        lines = _hands(session)

        async def say(text):
            await _say(session, text)
            await _until(lambda: session._active_task_id is None)

        for text in ("아래로", "아래로", "한 번 더", "뒤로", "가 줘", "새 탭"):  # each right after the one before
            await say(text)
        assert [line.split()[-1] for line in lines] == ["480", "480", "480", "alt+left", "ctrl+t"] and not llm.prompts
        session.runtime.cfg.agent.early_action_on_partial = False
        await say("에서 유튜브 열어 줘")
        assert "새 탭 에서 유튜브 열어 줘" in str(llm.prompts[0]) and "press ctrl+t" in str(session.runtime.memory.messages())
        await _say(session, "네이버 지도 열어서 맛집 찾고")
        await _say(session, "아래로 내려 줘")  # the rest of what the AI is at work on
        llm.gate.set()
        await _until(lambda: session._active_task_id is None)
        assert "맛집 찾고 아래로 내려 줘" in str(llm.prompts[-1]) and len(lines) == 5
        await session.runtime.aclose()

    asyncio.run(run())


def test_the_end_of_a_request_is_only_left_out_if_it_changes_nothing(tmp_path, desk):
    async def run():
        session, llm = _scripted_session(tmp_path)
        lines = _hands(session)
        for *parts, keys in (("확대", "원래대로", "ctrl+= ctrl+0"), ("아래로", "쭉 내려 줘", "480 1200"), ("scroll down", "a lot", "480 1200"),
                             ("go back", "to the top", "alt+left ctrl+home"), ("뒤로", "가 줘", "alt+left"), ("확대", "해 줘", "ctrl+="),
                             ("아래로", "조금만", "480"), ("scroll down", "a bit", "480")):  # it has gone further already
            lines.clear()
            session._voice_goal = ""
            for text in parts:
                await _say(session, text)
                await _until(lambda: session._active_task_id is None)
            assert " ".join(line.split()[-1] for line in lines) == keys, parts
        assert not llm.prompts
        await session.runtime.aclose()

    asyncio.run(run())


def test_an_early_step_on_the_first_words_is_no_running_task(tmp_path, desk):
    async def run():
        session, llm = _scripted_session(tmp_path, *['<gate>\nscroll 5 5 0 300'] * 4)
        session.runtime.cfg.agent.early_action_on_partial = True
        session.runtime.cfg.voice.auto_standby = False
        lines = _hands(session)
        for first, whole in (("소리 조금만", "소리 조금만 줄여 줘"), *[("스크롤 좀", "스크롤 좀 내려 줘")] * 2):
            before = len(llm.prompts)
            await session.runtime.submit_partial_speech(first)
            await _until(lambda: len(llm.prompts) > before)  # speech recognition has heard no more than that yet, and the model thinks
            await _say(session, whole)
            await _until(lambda: session._active_task_id is None)
        assert [line.split()[-1] for line in lines] == ["volume_down+volume_down", "480", "480"] and len(llm.prompts) == 3
        await session.runtime.aclose()

    asyncio.run(run())


def test_what_it_only_overhears_presses_no_keys_beside_the_tasks(tmp_path, desk, monkeypatch):
    async def run():
        session, _ = _scripted_session(tmp_path)
        lines = _hands(session)
        monkeypatch.setattr(type(session.crew), "takes_requests", True)
        session.crew.room = SimpleNamespace(turn=lambda _: contextlib.nullcontext(), owner=lambda _: None)
        assert not await session._act_beside("탭 닫아 줘", sure=False) and not await session._act_beside("창 최소화", sure=False)
        assert await session._act_beside("아래로", sure=False) and await session._act_beside("탭 닫아 줘")
        assert [line.split()[-1] for line in lines] == ["480", "ctrl+w"]
        await session.runtime.aclose()

    asyncio.run(run())


def test_the_volume_changes_while_the_ai_goes_on_working(tmp_path, desk):
    async def run():
        session, llm = _scripted_session(tmp_path, '<gate>\ndone "ok"', 'done "ok"', wake=False)
        lines = _hands(session)

        async def typed(text):
            await session.handle_json(json.dumps({"type": "input.text.append", "data": {"text": text}}))

        await typed("뉴스 정리해 줘")
        await _until(lambda: llm.prompts)
        await typed("소리 좀 줄여 줘")
        await _until(lambda: not session._asr_tasks)
        await _say(session, "소리 좀 줄여 줘")
        assert lines == [SOFTER] * 2 and session._active_task_id == "1" and len(llm.prompts) == 1 and not session.runtime._heard_speech
        llm.gate.set()
        await _until(lambda: session._active_task_id is None)
        assert [u["state"] for u in session.ws.of("task.updated")] == ["active", "done"]
        await typed("아까보다 조금만 더")
        await _until(lambda: len(llm.prompts) == 2 and session._active_task_id is None)
        assert f'"소리 좀 줄여 줘". That was done at once, with `{SOFTER}`' in str(session.runtime.memory.messages())
        await session.runtime.aclose()

    asyncio.run(run())


def _connected(session, answer):
    """The session with a client at the other end of `run`. `answer` gets each command, and `client` sends an event."""
    inbox = asyncio.Queue()

    def client(kind, **data):
        inbox.put_nowait({"type": "websocket.receive", "text": json.dumps({"type": kind, "data": data})})

    async def send_text(raw):
        session.ws.sent.append(event := json.loads(raw))
        if event["type"] == "computer.commands":
            answer(event["data"]["cmds"][0])

    async def accept():
        pass

    session.ws.send_text, session.ws.accept, session.ws.receive = send_text, accept, inbox.get
    session.latest_app_frame = _frame()  # so commands go to the client
    return client, inbox


@pytest.mark.parametrize("stop", [False, True])
def test_a_wish_typed_beside_a_task_does_not_hold_up_the_connection_it_is_acknowledged_over(tmp_path, desk, monkeypatch, stop):
    monkeypatch.setattr(SkydiveAppSession, "_capture_local_target", lambda *_, **__: _frame())  # never the real screen

    async def run():
        session, llm = _scripted_session(tmp_path, '<gate>\ndone "ok"', wake=False)
        lines = []

        def answer(cmd):
            lines.append(cmd["line"])
            if not stop:
                client("computer.command.results", results=[{"cmd_id": cmd["cmd_id"], "ok": True}])

        client, inbox = _connected(session, answer)
        connection = asyncio.create_task(session.run())
        client("session.create", mode="drive")
        client("input.text.append", text="뉴스 정리해 줘")
        await _until(lambda: llm.prompts)
        client("input.text.append", text="소리 좀 줄여 줘")
        await _until(lambda: lines)
        if stop:
            client("computer.input.nack", scope="user")
            await _until(lambda: session.ws.of("computer.commands.cancel") and session._active_task_id is None)
        else:
            await _until(lambda: not session._pending and not session._asr_tasks)
            assert session._active_task_id == "1"
            llm.gate.set()
            await _until(lambda: session._active_task_id is None)
        assert lines == [SOFTER, 'done "ok"'][:1 if stop else 2] and len(llm.prompts) == 1
        assert [u["state"] for u in session.ws.of("task.updated")] == ["active", "stopped" if stop else "done"]
        inbox.put_nowait({"type": "websocket.disconnect"})
        await asyncio.wait_for(connection, 5)

    asyncio.run(run())


def test_what_is_typed_while_an_early_step_acts_does_not_wait_for_its_acknowledgement(tmp_path, desk):
    async def run():
        session, _ = _scripted_session(tmp_path, "scroll 5 5 0 300", 'done "ok"', wake=False)
        session.runtime.cfg.agent.early_action_on_partial = True
        lines = []
        _connected(session, lambda cmd: lines.append(cmd["line"]))
        await session.runtime.submit_partial_speech("거기서 스크롤을 좀")
        await _until(lambda: lines)
        async with asyncio.timeout(0.4):
            await session.handle_json(json.dumps({"type": "input.text.append", "data": {"text": "뉴스 정리해 줘"}}))
        assert session._active_task_id and session.ws.of("computer.commands.cancel")
        await session.runtime.aclose()

    asyncio.run(run())


def test_beside_several_tasks_it_is_done_in_the_users_window_and_never_in_that_of_a_task(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        front = MINE
        world.desk.pointer = lambda: (0, 0)
        monkeypatch.setattr(quick_actions, "_desk", lambda: world.desk)
        monkeypatch.setattr(quick_actions, "users_window", lambda: next(x for x in world.desk.windows() if world.desk.titles[x.handle] == front))
        lines, carry_out = [], world._carry_out

        async def carried_out(item):
            lines.append((item["line"], world.desk.titles[world.desk.foreground()]))
            await carry_out(item)

        monkeypatch.setattr(world, "_carry_out", carried_out)
        asked, cards = len(world.managers), world.cards()
        await world.say("새로고침")  # its program is the browser of this desktop
        await world.say("맨 아래로")
        await world.say("소리 키워")
        await world.until(lambda: not world._asr_tasks)
        done = [at for line, at in lines if line == "press ctrl+end"]
        assert done == [MINE] and LOUDER in [line for line, _ in lines] and world.cards() == cards
        await world.until(lambda: len(world.managers) > asked)  # "browser.exe" is none of the known ones, so that is for the manager
        await world.until(lambda: not world.crew.deciding)
        assert "press ctrl+end" in str(world.crew.manager.memory.messages()) and 'press ctrl+end' in "".join(world.crew._news)
        front, asked = OMOK, len(world.managers)
        await world.say("맨 위로")
        await world.until(lambda: len(world.managers) > asked)
        assert "press ctrl+home" not in [line for line, _ in lines] and world.cards()[TRAVEL] == "active"
        await world.close()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_the_volume_changes_although_an_administrators_window_is_in_front(monkeypatch):
    sent, posted = [], []
    monkeypatch.setattr(win, "check_windows_uipi_target", lambda *_: (False, "Windows UIPI blocked"))
    monkeypatch.setattr(win, "_get_uipi_dlls", lambda: (None, None, SimpleNamespace(
        FindWindowW=lambda *_: 5, PostMessageW=lambda window, msg, _w, what: posted.append((msg, what.value >> 16)) or 1), None, False))
    hands = win.WindowsExecutor()
    monkeypatch.setattr(hands, "_send_inputs", sent.append)
    assert asyncio.run(hands.execute(parse_action_line("press volume_down+volume_down"), None)).ok
    assert posted == [(0x0319, 9)] * 2 and not sent
    monkeypatch.setattr(win, "check_windows_uipi_target", lambda *_: (True, None))
    assert asyncio.run(hands.execute(parse_action_line("press volume_down+volume_down"), None)).ok
    pressed = [event.u.ki for events in sent for event in events]
    assert [(key.wVk, bool(key.dwFlags & 2)) for key in pressed][:2] == [(0xAE, False)] * 2 and len(posted) == 2
    monkeypatch.setattr(win, "check_windows_uipi_target", lambda *_: (False, "Windows UIPI blocked"))
    sent.clear()
    refused = asyncio.run(hands.execute(parse_action_line("press f5"), None))
    assert not refused.ok and "UIPI" in refused.error and not sent
