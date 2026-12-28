"""Undo: "되돌려" takes back what the last request has done, at once if a key or closing a window does it, else by the AI."""
from __future__ import annotations

import asyncio
import json
import sys

import pytest
from test_keep_requests import _frame
from test_quick_actions import LOUDER, SOFTER, _connected
from test_task_crew import OMOK, SNAKE, _browser_is, _playing, _Users, _World
from test_wake_word import _say, _scripted_session, _until

from skydive_agent.actions import quick_actions, risky, uia
from skydive_agent.actions import windows_executor as win
from skydive_agent.agent_screen.shared import Alone
from skydive_agent.api import undo
from skydive_agent.api.skydive_session import _STOP_PHRASE_RE, SkydiveAppSession, _SkydiveWireExecutor
from skydive_agent.api.undo import match_undo
from skydive_agent.context import saved_notes
from skydive_agent.types import ActionResult

only_windows = pytest.mark.skipif(sys.platform != "win32", reason="undo is for Windows")
PROGRAMS = {1: "browser.exe", 3: "editor.exe", 5: "notepad.exe", 9: "winword.exe", 20: "explorer.exe", 21: "cmd.exe"}


@pytest.mark.parametrize("texts, meant", [
    ("되돌려|되돌려 줘.|되 돌려 줘|돼돌려 줘|되돌려 놔 줘|방금 거 취소해 줘|방금 꺼 취소해줘|방금 한 거 좀 취소해 주세요.|방금 거 되돌려 줘|원래대로 해 줘"
     "|원래 대로 돌려놔 줘|실행 취소|실행 취소해 줘|아니 방금 거 취소해 줘|아 되돌려 줘|한 번 더 되돌려 줘|다시 되돌려 줘|마지막 작업 취소해 줘|되돌려 줄 수 있어?", True),
    ("undo that|Undo.|Can you undo that, please?|undo what you just did|undo the last action|take that back|cancel what you just did", True),
    ("撤销|撤销一下|帮我撤销刚才的操作|取消刚才的操作|恢复原状", True),
    ("취소해 줘|취소|그만|되돌리기 버튼 눌러 줘|환불 취소해 줘|주문 취소해 줘|방금 주문 취소해 줘|방금 보낸 거 취소해 줘|사진 되돌려 줘|방금 거|확대 원래대로|뒤로|아까 거 취소해 줘", False),
    ("cancel|cancel that|cancel my order|stop|click undo|undo button|undo send|取消|取消订单|撤销订单", False),
])
def test_which_words_ask_for_it(texts, meant):
    assert [t for t in texts.split("|") if match_undo(t, target="windows") is not meant] == []
    assert not any(match_undo(t, target=other) for t in texts.split("|") for other in ("android", "macos", "linux"))
    assert all(_STOP_PHRASE_RE.fullmatch(t) for t in ("취소해 줘", "취소해줘.", "멈춰 줘", "취소해 주세요", "cancel that"))
    assert not any(_STOP_PHRASE_RE.fullmatch(t) for t in ("방금 거 취소해 줘", "취소 버튼 눌러 줘", "undo that", "撤销"))


class _Desktop(_Users):
    """Every window has one field that knows ctrl+z, and a browser its tabs. It is the hands and Windows' own eyes, too."""

    def __init__(self):
        super().__init__()
        self.done, self.names, self.text, self.past, self.tabs, self.hidden = [], [], {}, {}, {}, set()
        self.late, self.calls, self.silent, self.swallows, self.id = 0.0, "", False, 0, "field"
        self.users = self.new("the user's letter", pid=3)

    program = lambda self, pid: PROGRAMS[pid]  # noqa: E731
    pointer = lambda self: (50, 50)  # noqa: E731

    def everything(self):
        return {x.handle for x in self.open} | self.hidden

    def new(self, title, rect=(0, 0, 400, 300), pid=1, front=True):
        before, handle = self.foreground(), super().new(title, rect, pid)
        self.text[handle], self.past[handle], self.tabs[handle] = "", [], 1
        self.names.append(title)
        if not front:
            self.front(before)
        return handle

    def types(self, text, handle=None):
        handle = handle or self.foreground()
        self.past[handle].append(self.text[handle])
        self.text[handle] += text

    def titled(self, title):
        return next((x.handle for x in self.open if title.lower() in self.titles[x.handle].lower()), 0)

    async def execute(self, cmd, frame):
        self.done.append(cmd.raw)
        front = self.foreground()
        if cmd.verb == "open_app":
            name = self.calls or cmd.args["text"]
            if self.titled(name):
                self.front(self.titled(name))
            elif self.late:
                asyncio.get_running_loop().call_later(self.late, lambda: self.new(name, pid=5))
            else:
                self.new(name, pid=5)
        elif cmd.verb == "open_url":
            browser = next((x.handle for x in self.open if x.pid == 1), 0) or self.new("", pid=1)
            self.tabs[browser] += self.titles[browser] != ""
            self.titles[browser] = cmd.args["text"]
            self.front(browser)
        elif cmd.verb == "type":
            self.types(cmd.args["text"])
        elif cmd.raw == "press ctrl+z" and self.past[front]:
            self.again = self.text[front]
            for _ in range(1 + self.swallows):
                self.text[front] = self.past[front].pop()
        elif cmd.raw == "press ctrl+y":
            self.text[front] = self.again
        return ActionResult(cmd)

    def field(self, handle):
        return uia.Control(f"{self.id} {handle}", "field", "", (0, 150, 100, 20), value=self.text[handle], window=handle)

    def read(self, window, **_):
        page = [uia.Control(f"bar {window}", "field", "주소창 및 검색창", (0, 10, 100, 20), value="example.com", window=window),
                *(uia.Control(f"tab {n}", "tab", "", (0, 0, 9, 9), window=window) for n in range(self.tabs[window]))]
        close = uia.Control(f"close {window}", "button", "닫기", (390, 0, 9, 9), window=window)
        return [close, *(page if any(x.handle == window and x.pid == 1 for x in self.open) else []), *([] if self.silent else [self.field(window)])]


@pytest.fixture
def desk(monkeypatch, tmp_path):
    monkeypatch.setenv("SKYDIVE_NOTES_DIR", str(tmp_path / "user"))
    desk = _Desktop()
    _browser_is(monkeypatch, desk)
    monkeypatch.setattr(_SkydiveWireExecutor, "_local_executor", lambda self: desk)
    monkeypatch.setattr(_SkydiveWireExecutor, "_desk", lambda self: desk)
    monkeypatch.setattr(quick_actions, "_desk", lambda: desk)
    monkeypatch.setattr(quick_actions, "users_window", lambda: next(iter(desk.open), None))
    monkeypatch.setattr("skydive_agent.api.skydive_session.Alone", Alone)
    monkeypatch.setattr(undo, "uia", uia)
    monkeypatch.setattr(uia, "front_window", desk.foreground)
    monkeypatch.setattr(uia, "focused", lambda **_: desk.field(desk.foreground()))
    monkeypatch.setattr(uia, "read", desk.read)
    monkeypatch.setattr(undo, "_SETTLED_S", 0.01)
    monkeypatch.setattr(undo, "_CLOSING_S", 0.2)
    monkeypatch.setattr(undo, "_ANSWERS_S", 0.1)
    return desk


def _app(tmp_path, *replies):
    session, llm = _scripted_session(tmp_path, *replies, wake=False)
    session.mode, session.runtime.cfg.voice.auto_standby = "drive", False

    async def ask(text, *, wait=True):
        await session.handle_json(json.dumps({"type": "input.text.append", "data": {"text": text}}))
        await asyncio.gather(*session._asr_tasks)
        if wait:
            await _until(lambda: session._active_task_id is None)
            await asyncio.sleep(0.03)

    return session, llm, ask


def _said(session):
    return [d["text"] for d in session.ws.of("say")]


@only_windows
def test_what_was_typed_goes_and_the_rest_of_the_field_stays(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "hello "\ntype "world"\ndone "ok"', 'done "ok"')
        desk.types("Dear Kim, ")
        await ask("안녕이라고 써 줘")
        assert desk.text[desk.users] == "Dear Kim, hello world"
        session.typed[desk.users] = "not sent yet, hello world"  # what `risky` keeps, so that the next click in a chat does not pass for sending
        await ask("되돌려")
        assert desk.text[desk.users] == "Dear Kim, " and desk.done[-2:] == ["press ctrl+z"] * 2 and len(llm.prompts) == 1
        assert _said(session) == ["입력한 글을 지웠어요."] and session.typed == {desk.users: "not sent yet, "} and session.status_label == "Listening"
        await ask("이제 뭐 했어?")
        assert "undo (안녕이라고 써 줘): I took back the typed text." in str(session.runtime.memory.messages())
        await session.runtime.aclose()

    asyncio.run(run())


def _went_on(desk):
    desk.types(" and more")


def _elsewhere(desk):
    desk.id = "another field"


def _swallows(desk):
    desk.swallows = 1


@only_windows
@pytest.mark.parametrize("since, keys", [(_went_on, 0), (_elsewhere, 0), (_swallows, 2)])
def test_what_the_user_has_done_since_stays(tmp_path, desk, since, keys):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "hello"\ndone "ok"', 'say "무엇을요?"\ndone "asked"', 'done "ok"')
        desk.types("mine ")
        await ask("안녕이라고 써 줘")
        since(desk)
        before = desk.text[desk.users]
        await ask("undo that")
        assert desk.text[desk.users] == before and len([k for k in desk.done if "ctrl" in k]) == keys  # the second one is ctrl+y
        asked = str(llm.prompts[1])
        assert 'type "hello"' in asked and "안녕이라고 써 줘" in asked and "User request" not in asked.split("undo that")[1]
        assert session.ws.of("task.updated")[-1]["title"] == "undo that"
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_only_the_window_that_it_has_opened_itself_is_closed(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, *['open_app "notepad"\ndone "ok"', 'done "undo"'] * 6)
        await ask("메모장 열어서 준비해 줘")
        notepad = desk.titled("notepad")
        await ask("되돌려")
        assert not desk.titled("notepad") and desk.titled("letter") and len(llm.prompts) == 1 and _said(session)[-1] == "열었던 창을 닫았어요."
        llm.replies.pop(0)

        async def stays(why):
            """Whatever it finds, the AI is told and nothing is closed."""
            await ask("메모장 열어서 준비해 줘")
            if callable(why):
                why = why()
            await ask("되돌려")
            assert desk.titled("notepad") and why in str(llm.prompts[-1]) and 'open_app "notepad"' in str(llm.prompts[-1])
            desk.close(desk.titled("notepad"))

        def written():
            desk.types("a poem", desk.titled("notepad"))
            return "in a new window"

        def another():
            desk.titles[desk.titled("notepad")] = "poem.txt - notepad"
            next(d for d in session.undo._requests[-1].did).title = "notepad"  # as it was once it had loaded
            return "in a new window"

        def untold():
            desk.silent = True  # its window has a field, and Windows does not know of it
            return "in a new window"

        await stays(written)
        await stays(another)
        await stays(untold)
        desk.silent = False
        desk.new("notepad", pid=5, front=False)
        await stays("open before")
        desk.hidden = set(range(100, 1000))  # it only sat in the notification area
        await stays("open before")
        assert notepad and not llm.replies
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_a_question_whether_to_save_is_left_to_the_user(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'open_app "notepad"\ndone "ok"')
        await ask("메모장 열어서 준비해 줘")
        desk.asks[desk.titled("notepad")] = "저장할까요?"
        await ask("되돌려 줘")
        assert desk.asked == ["저장할까요?"] and "저장할지 묻고 있다면 직접" in _said(session)[-1] and len(llm.prompts) == 1
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_a_slow_program_is_closed_once_it_is_there(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path)
        desk.late, desk.calls = 2.6, "Untitled - notepad"  # more than a step waits for it
        session.runtime._keeps_routes = True
        saved_notes.save_quick_opens(["메모"], "notepad")
        await ask("메모 열어 줘")
        assert not desk.titled("notepad")
        await ask("되돌려")
        assert not desk.titled("notepad") and _said(session)[-1] == "열었던 창을 닫았어요."
        assert desk.names == ["the user's letter", "Untitled - notepad"]
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_step_by_step_backwards_and_no_key_goes_to_another_window(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'open_app "notepad"', 'type "hello"\ndone "ok"', 'type "hello"\nopen_app "notepad"', 'done "ok"')
        other = desk.new("another letter of theirs", pid=3)
        desk.types("mine")
        await ask("메모장 열어서 인사 써 줘")
        assert desk.text[desk.titled("notepad")] == "hello"
        await ask("되돌려")
        assert _said(session)[-1] == "입력한 글을 지웠어요. 열었던 창을 닫았어요." and not desk.titled("notepad")
        await ask("인사 쓰고 메모장 열어서 준비해 줘")
        close = desk.close

        def closed(handle):
            close(handle)
            desk.front(desk.users)  # Windows chooses which one is in front now

        desk.close = closed
        await ask("되돌려")
        assert _said(session)[-1] == "열었던 창을 닫았어요. 입력한 글을 지웠어요." and not desk.titled("notepad")
        assert desk.text[other] == "mine" and desk.text[desk.users] == "" and len(llm.prompts) == 4
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_a_page_goes_with_its_window_but_not_with_the_users_tabs(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, *['open_url "https://a.example"\ndone "ok"', 'done "undo"'] * 3)
        await ask("그 페이지 열어서 보여 줘")
        await ask("되돌려")
        assert not desk.titled("a.example") and len(llm.prompts) == 1
        llm.replies.pop(0)
        await ask("그 페이지 열어서 보여 줘")
        desk.tabs[desk.titled("a.example")] = 2  # the browser has brought back those of the last time
        await ask("되돌려")
        assert desk.titled("a.example") and "in a new window" in str(llm.prompts[-1])
        await ask("그 페이지 열어서 보여 줘")  # another tab in it
        await ask("되돌려")
        assert desk.titled("a.example") and "at most a tab of it is new" in str(llm.prompts[-1])
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_said_again_it_is_about_the_request_before_and_never_about_an_undo(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'click 5 5\ndone "ok"', 'press ctrl+z\n<gate>\ndone "undone"', 'type "later"\ndone "ok"')
        await ask("소리 좀 줄여 줘")
        await ask("아래로")
        await ask("그 버튼 눌러 봐 줘")
        await ask("되돌려", wait=False)  # by the AI, whose ctrl+z is not taken back itself
        await _until(lambda: desk.done[-1] == "press ctrl+z")
        await ask("되돌려", wait=False)  # nor does it begin anew if they are impatient
        assert session._active_task_id and len(llm.prompts) == 2
        llm.gate.set()
        await _until(lambda: session._active_task_id is None)
        assert "click 5 5" in str(llm.prompts[-1]) and "volume" not in str(llm.prompts[-1])
        await ask("되돌려")
        x, y, _, dy = desk.done[-1].split()[1:]
        assert dy == "-480" and f"scroll {x} {y} 0 480" in desk.done
        await ask("하나 더 되돌려 줘")
        assert desk.done[-1] == LOUDER and _said(session)[-2:] == ["스크롤을 되돌렸어요.", "소리를 되돌렸어요."]
        before = desk.done[:]
        await ask("되돌려")
        assert _said(session)[-1] == "더 되돌릴 것이 없어요." and desk.done == before and len(llm.prompts) == 2
        await ask("나중에라고 써 줘")
        await ask("되돌려")
        assert desk.text[desk.users] == "" and len(llm.prompts) == 3
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_with_nothing_of_its_own_it_presses_ctrl_z_where_that_loses_nothing(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'done "ok"', 'done "ok"')
        desk.types("mine")
        await ask("撤销")
        assert desk.done == ["press ctrl+z"] and desk.text[desk.users] == "" and _said(session) == ["已按下 Ctrl+Z。"] and not llm.prompts
        for n, pid in enumerate((20, 21), 1):  # files would move, and a terminal stops its program
            desk.new("x", pid=pid)
            await ask("undo that")
            assert len(llm.prompts) == n and "Nothing that was done for them is known" in str(llm.prompts[-1])
        assert len(desk.done) == 3 and desk.done[0] == "press ctrl+z" and "press" not in str(desk.done[1:])
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
@pytest.mark.parametrize("does, noted", [
    ('remember "차는 3층"', 'remember "차는 3층"'), ("press enter", "press enter"), ('type "hi\\n"', "type"), ("press ctrl+w", "press ctrl+w")])
def test_what_no_key_takes_back_is_never_passed_over(tmp_path, desk, does, noted):
    """Not the request before it is undone instead, without a word."""
    async def run():
        session, llm, ask = _app(tmp_path, 'type "first"\ndone "ok"', f'{does}\ndone "ok"', 'say "그건 안 돼요"\ndone "ok"')
        session.runtime._keeps_routes = True
        await ask("처음이라고 써 줘")
        await ask("그다음 것도 해 줘")
        await ask("되돌려")
        assert desk.text[desk.users].startswith("first") and noted in str(llm.prompts[-1]) and "처음이라고" not in str(llm.prompts[-1])
        assert "do not try to, tell the user plainly" in str(llm.prompts[-1])
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_what_is_drawn_is_cleared_and_what_was_sent_or_run_is_named(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "first"\ndone "ok"', 'caption "here"\ndone "ok"', *['done "ok"'] * 3)
        await ask("처음이라고 써 줘")
        await ask("어디인지 보여 줘")
        await ask("되돌려")
        assert _said(session)[-1] == "화면에 그린 것을 지웠어요." and desk.text[desk.users] == "first" and len(llm.prompts) == 2

        def event(kind, **data):
            return type("Event", (), {"type": kind, "data": data})

        session._active_task_id = "1"
        session._tasks["1"] = {"title": "그 일"}
        did = session.undo
        did.heard(event("bash.result", command="move a b", exit_code=0, blocked=False, timed_out=False))
        did.heard(event("bash.result", command="del c", exit_code=-1, blocked=False, timed_out=False))  # refused by the user
        did.heard(event("reflection.json", decision={"next_action_plan": "run_agents\n- sort the photos"}))
        cmd = undo.ActionCommand("press", {"keys": ["enter"]}, "press enter")
        did.began(cmd, None, None, "")
        did.ended(cmd, True)
        did.final(cmd, "send")
        session._active_task_id = None
        await ask("되돌려")
        asked = str(llm.prompts[-1])
        assert "run_bash move a b" in asked and "del c" not in asked and "sort the photos" in asked and "press enter (this did send something" in asked
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_while_it_works_it_stops_and_takes_back_what_it_did_so_far(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "first"\ndone "ok"', 'type "second"\n<gate>', "<gate>", "<gate>", 'done "ok"')
        await ask("처음이라고 써 줘")
        await ask("그다음이라고 쓰고 기다려 줘", wait=False)
        await _until(lambda: desk.text[desk.users] == "firstsecond")
        await asyncio.sleep(0.05)
        await ask("되돌려")
        assert desk.text[desk.users] == "first" and session.runtime.is_idle and session.ws.of("task.updated")[-1]["state"] == "stopped"
        await ask("뉴스 정리해 줘", wait=False)
        await _until(lambda: len(llm.prompts) == 3)
        await ask("되돌려")  # it has done nothing yet: not what came before it
        assert desk.text[desk.users] == "first" and _said(session)[-1] == "멈췄어요. 아직 해 놓은 일은 없었어요." and session.runtime.is_idle
        await ask("뉴스 정리해 줘", wait=False)
        await _until(lambda: len(llm.prompts) == 4)
        await ask("소리 좀 줄여 줘", wait=False)
        assert desk.done[-1] == SOFTER
        await ask("되돌려", wait=False)  # what was asked last, and the task goes on
        assert desk.done[-1] == LOUDER and session._active_task_id and not session.runtime.is_idle
        session.runtime.cfg.voice.wake_enabled = True
        assert not await session.undo.asked("되돌려", sure=False)  # perhaps not meant for it: who is at work hears it
        llm.gate.set()
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_what_was_cut_off_is_for_the_ai(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "half"', 'done "ok"')
        real, halfway = desk.execute, asyncio.Event()

        async def execute(cmd, frame):
            await real(cmd, frame)
            halfway.set()
            desk.execute = real
            await asyncio.sleep(60)

        desk.execute = execute
        await ask("반이라고 써 줘", wait=False)
        await halfway.wait()
        await ask("되돌려")
        assert "it was cut off" in str(llm.prompts[-1]) and desk.done == ['type "half"', 'done "ok"'][:len(desk.done)]
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_by_voice_what_opened_while_they_spoke_belongs_to_the_request(tmp_path, desk):
    async def run():
        session, llm, _ = _app(tmp_path, 'done "ok"')
        session.runtime.cfg.agent.early_action_on_partial = True

        async def say(text):
            session._voice_ended_at -= 3.0  # else it goes on with the sentence before
            await _say(session, text)
            await _until(lambda: session._active_task_id is None)

        await say("소리 줄여 줘")
        await say("메모장 열어 줘")
        assert desk.titled("notepad") and [r.text for r in session.undo._requests] == ["소리 줄여 줘", "메모장 열어 줘"]
        asked = len(llm.prompts)
        await _say(session, "되돌려 줘")  # at once after it, and still a request of its own
        assert not desk.titled("notepad") and len(llm.prompts) == asked and _said(session)[-1] == "열었던 창을 닫았어요."
        await say("되돌려 줘")
        assert desk.done[-1] == LOUDER and len(llm.prompts) == asked
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_a_scheduled_run_and_a_name_the_user_has_taught(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "report"\ndone "ok"')
        await session.run_scheduled("보고서 써 줘")
        await _until(lambda: session._active_task_id is None)
        await asyncio.sleep(0.03)
        await ask("되돌려")
        assert desk.text[desk.users] == "" and "undo (⏰ 보고서 써 줘)" in "".join(session.crew._news)
        session.runtime._keeps_routes = True
        saved_notes.save_quick_opens(["되돌려"], "press pageup")
        await ask("되돌려")
        assert desk.done[-1] == "press pageup"
        await session.runtime.aclose()

    asyncio.run(run())


class _Undoing(_World):
    async def act(self, llm, text, messages):
        if "take the click back" in text:
            yield 'caption "taken back"'
            yield "wait 5"
        else:
            async for line in super().act(llm, text, messages):
                yield line


@only_windows
def test_with_several_tasks_the_manager_decides_and_is_told_what_was_done(tmp_path, monkeypatch):
    async def run():
        world = _Undoing(tmp_path, monkeypatch)
        await _playing(world)
        assert any("open" in str(d) for r in world.undo._requests if r.key == undo._MANAGER for d in r.did)
        world.answers["되돌려"] = [[{"op": "start", "title": "정리", "job": "take the click back"}], [{"op": "say", "text": "무엇을요?"}]]
        asked, cards = len(world.managers), world.cards()
        await world.say("되돌려")
        await world.until(lambda: "taken back" in str([d for k, d in world.sent if k == "ink.draw"]))
        told = world.managers[asked][2]
        assert "What was done last was for this request (task " in told and "- click " in told and world.cards() == cards | {"정리": "active"}
        assert world.desk.rect(OMOK) and world.desk.rect(SNAKE)  # nothing is closed under a task that is at work
        await world.until(lambda: not world.crew.deciding)
        asked = len(world.managers)
        await world.say("되돌려")
        await world.until(lambda: "무엇을요?" in world.said())
        told = world.managers[asked][2].split("Tasks, the newest last")[0]
        assert "What was done last was for this request" in told and "정리" not in told and "taken back\"" not in told  # not about the undo itself
        await world.close()

    asyncio.run(run())


@only_windows
def test_what_is_asked_next_waits_for_it_but_a_stop_gets_through(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "first"\ndone "ok"', 'type "next"\ndone "ok"', 'open_app "notepad"', 'done "ok"')
        undoing = {"type": "input.text.append", "data": {"text": "되돌려"}}
        await ask("처음이라고 써 줘")
        await session.handle_json(json.dumps(undoing))
        assert session._asr_tasks  # it does not hold up what the app sends
        await ask("다음이라고 써 줘")
        assert desk.text[desk.users] == "next" and _said(session) == ["입력한 글을 지웠어요."]
        await ask("메모장 열어서 준비해 줘")
        desk.asks[desk.titled("notepad")] = "저장할까요?"  # so that it takes a while
        await session.handle_json(json.dumps(undoing))
        await _until(lambda: desk.asked)
        await session.handle_json(json.dumps({"type": "computer.input.nack", "data": {"scope": "user"}}))
        await asyncio.sleep(0.3)
        assert not session._asr_tasks and "저장할지" not in _said(session)[-1] and len(llm.prompts) == 4
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_what_is_asked_next_does_not_hold_up_the_connection_that_the_undo_is_acknowledged_over(tmp_path, desk, monkeypatch):
    monkeypatch.setattr(SkydiveAppSession, "_capture_local_target", lambda *_, **__: _frame())  # never the real screen

    async def run():
        session, llm = _scripted_session(tmp_path, 'done "ok"', wake=False)
        lines = []

        def answer(cmd):
            lines.append(cmd["line"])
            if cmd["line"] == LOUDER:  # the user is faster than the acknowledgement of the undo
                client("input.text.append", text="뉴스 정리해 줘")
            client("computer.command.results", results=[{"cmd_id": cmd["cmd_id"], "ok": True}])

        client, inbox = _connected(session, answer)
        connection = asyncio.create_task(session.run())
        client("session.create", mode="drive")
        client("input.text.append", text="소리 좀 줄여 줘")
        await _until(lambda: lines and session._active_task_id is None)
        client("input.text.append", text="되돌려")
        await _until(lambda: llm.prompts and session._active_task_id is None)
        assert lines[:2] == [SOFTER, LOUDER] and _said(session) == ["소리를 되돌렸어요."]
        inbox.put_nowait({"type": "websocket.disconnect"})
        await asyncio.wait_for(connection, 5)

    asyncio.run(run())


@only_windows
def test_the_list_for_the_ai_does_not_pass_for_a_wish_to_send(tmp_path, monkeypatch, desk):
    """Who names an AI in their request is not asked before a prompt is sent to it. Here it is the earlier request that does."""
    async def run():
        goals = []
        monkeypatch.setattr(SkydiveAppSession, "asks_first", True)
        monkeypatch.setattr(risky, "look", lambda *_, goal, **__: goals.append(goal))
        monkeypatch.setattr(risky, "note", lambda *_: None)
        session, llm, ask = _app(tmp_path, *['press enter\ndone "ok"'] * 2)
        await ask("ChatGPT에 물어봐 줘")
        await ask("되돌려")
        assert "ChatGPT" in str(llm.prompts[1]) and [g.strip() for g in goals] == ["ChatGPT에 물어봐 줘", "되돌려"]
        await session.runtime.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("mode, target", [("dry-run", "windows"), ("drive", "macos")])
def test_elsewhere_nothing_is_noted_and_the_words_go_to_the_ai(tmp_path, monkeypatch, mode, target):
    session, _ = _scripted_session(tmp_path, wake=False)
    session.mode, session._resolved_target = mode, lambda: target
    monkeypatch.setattr(win, "resolve_windows_vk", None)  # there may be no such keys
    session.undo.began(undo.ActionCommand("press", {"keys": ["enter"]}, "press enter"), None, None, "")
    session.undo.also("remember x")
    assert not session.undo._requests and not session.undo.meant("되돌려")


def test_its_own_measure_of_the_volume_is_the_same_both_ways():
    assert {win.resolve_windows_vk(name) for name in undo._BACK.values()} == undo._BACK.keys()
