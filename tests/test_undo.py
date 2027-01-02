"""Undo: "되돌려" takes back what the last request has done, at once if a key or closing a window does it, else by the AI."""
from __future__ import annotations

import asyncio
import json
import sys

import pytest
from test_keep_requests import _frame
from test_quick_actions import LOUDER, SOFTER, _connected
from test_task_crew import _LLM, OMOK, SNAKE, TRAVEL, _browser_is, _games, _playing, _Users, _World
from test_wake_word import _say, _scripted_session, _until

from skydive_agent.actions import bash_tool, quick_actions, risky, uia
from skydive_agent.actions import windows_executor as win
from skydive_agent.agent_screen.shared import Alone
from skydive_agent.api import undo
from skydive_agent.api.skydive_session import SkydiveAppSession, _SkydiveWireExecutor
from skydive_agent.api.undo import match_undo
from skydive_agent.context import saved_notes, schedules
from skydive_agent.context.history_store import read_lines
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult

only_windows = pytest.mark.skipif(sys.platform != "win32", reason="undo is for Windows")
PROGRAMS = {1: "browser.exe", 3: "editor.exe", 5: "notepad.exe", 9: "winword.exe", 20: "explorer.exe", 21: "cmd.exe"}


@pytest.mark.parametrize("texts, meant", [
    ("되돌려|되돌려 줘.|되 돌려 줘|돼돌려 줘|되돌려 놔 줘|방금 거 취소해 줘|방금 꺼 취소해줘|방금 한 거 좀 취소해 주세요.|방금 거 되돌려 줘|원래대로 해 줘"
     "|원래 대로 돌려놔 줘|원래 상태로 돌려 줘|이전 상태로 되돌려 줘|방금 그거 취소해 줘|아까 한 거 되돌려 줘|실행 취소|실행 취소해 줘|아니 방금 거 취소해 줘|아 되돌려 줘|한 번 더 되돌려 줘|다시 되돌려 줘|마지막 작업 취소해 줘|되돌려 줄 수 있어?", True),
    ("undo that|Undo.|Can you undo that, please?|undo what you just did|undo the last action|undo the last thing you did|undo the change|undo again|take that back|cancel what you just did", True),
    ("撤销|撤销一下|帮我撤销刚才的操作|取消刚才的操作|恢复原状|撤銷|复原|復原|還原", True),
    ("취소해 줘|취소|그만|되돌리기 버튼 눌러 줘|환불 취소해 줘|주문 취소해 줘|방금 주문 취소해 줘|방금 보낸 거 취소해 줘|방금 시킨 거 취소해 줘|마지막 요청 취소해 줘|전부 되돌려 줘|사진 되돌려 줘|방금 거|확대 원래대로|뒤로|아까 거 취소해 줘", False),
    ("cancel|cancel that|cancel my order|stop|click undo|undo button|undo send|undo everything|取消|取消订单|撤销订单|撤回", False),
])
def test_which_words_ask_for_it(texts, meant):
    assert [t for t in texts.split("|") if match_undo(t, target="windows") is not meant] == []
    assert not any(match_undo(t, target=other) for t in texts.split("|") for other in ("android", "macos", "linux"))
    assert all(SkydiveAppSession.stops(t) for t in ("취소해 줘", "취소해줘.", "멈춰 줘", "취소해 주세요", "그만해 줘", "그만둬 줘", "중지시켜 줘", "정지시켜 주세요", "그만 주세요", "cancel that"))
    assert not any(map(SkydiveAppSession.stops, ("방금 거 취소해 줘", "취소 버튼 눌러 줘", "undo that", "撤销", "그만큼 주세요", "취소표 줘", "스톱워치 줘")))


class _Desktop(_Users):
    """Every window has one field that knows ctrl+z, and a browser its tabs. It is the hands and Windows' own eyes, too."""

    def __init__(self):
        super().__init__()
        self.done, self.names, self.text, self.past, self.tabs, self.hidden = [], [], {}, {}, {}, set()
        self.late, self.calls, self.silent, self.swallows, self.id = 0.0, "", False, 0, "field"
        self.away = []  # the names and texts of fields that are scrolled away, in every window
        self.classic = False  # its fields know one step only, and ctrl+z takes that back too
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
        elif self.classic and cmd.raw == "press ctrl+z":
            self.text[front], self.past[front] = self.past[front][0], [self.text[front]]
        elif cmd.raw == "press ctrl+z" and self.past[front]:
            self.again = self.text[front]
            for _ in range(1 + self.swallows):
                self.text[front] = self.past[front].pop()
        elif cmd.raw == "press ctrl+y" and not self.classic:
            self.text[front] = self.again
        return ActionResult(cmd)

    def field(self, handle):
        return uia.Control(f"{self.id} {handle}", "field", "", (0, 150, 100, 20), value=self.text[handle], window=handle)

    def fields(self, window, **_):
        return [*(c for c in self.read(window) if c.kind == "field"),
                *(uia.Control(f"away {name}", "field", name, (0, -500, 100, 20), value=text, window=window, shown=False, password=not text)
                  for name, text in self.away)]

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
    monkeypatch.setattr(risky, "_class", lambda _: "")
    monkeypatch.setattr(uia, "front_window", desk.foreground)
    monkeypatch.setattr(uia, "focused", lambda **_: desk.field(desk.foreground()))
    monkeypatch.setattr(uia, "read", desk.read)
    monkeypatch.setattr(uia, "typed", desk.fields)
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


def _later(session, seconds):
    """So long nothing happens."""
    for request in session.undo._requests:
        request.at -= seconds
        request.began -= seconds
    session.undo._ended -= seconds


def _told(llm):
    """The words of the last prompt."""
    return "".join(part.get("text", "") for part in llm.prompts[-1])


async def _no_network(messages):
    raise RuntimeError("no network")
    yield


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


def _is_classic(desk):
    desk.classic = True


@only_windows
@pytest.mark.parametrize("since, keys", [(_went_on, 0), (_elsewhere, 0), (_swallows, 2), (_is_classic, 3)])
def test_what_the_user_has_done_since_stays(tmp_path, desk, since, keys):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "hello"\ndone "ok"', 'say "무엇을요?"\ndone "asked"', 'done "ok"')
        desk.types("mine ")
        await ask("안녕이라고 써 줘")
        since(desk)
        before = desk.text[desk.users]
        await ask("undo that")
        assert desk.text[desk.users] == before and len([k for k in desk.done if "ctrl" in k]) == keys  # the second one is ctrl+y, and the third ctrl+z again
        asked = str(llm.prompts[1])
        assert 'type "hello"' in asked and "안녕이라고 써 줘" in asked and "User request" not in asked.split("undo that")[1]
        assert session.ws.of("task.updated")[-1]["title"] == "undo that"
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_only_the_window_that_it_has_opened_itself_is_closed(tmp_path, monkeypatch, desk):
    async def run():
        session, llm, ask = _app(tmp_path, *['open_app "notepad"\ndone "ok"', 'done "undo"'] * 12)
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
        for desk.away in ([("", "a poem")], [("Password", "")], [("Street address", "Main St 1")], [("배송지 주소", "세종대로 1")]):
            await stays("in a new window")
        desk.away = [("Search", "poems")]
        with monkeypatch.context() as m:
            m.setitem(PROGRAMS, 5, "cmd.exe")  # it does not tell what runs in it
            await stays("in a new window")
        with monkeypatch.context() as m:
            m.setattr(risky, "_class", lambda _: "ConsoleWindowClass")  # of the program that runs in it
            await stays("in a new window")
        desk.new("notepad", pid=5, front=False)
        await stays("open before")
        desk.hidden = set(range(100, 1000))  # it only sat in the notification area
        await stays("open before")
        assert notepad and not llm.replies
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
@pytest.mark.parametrize("picked", [False, True])
def test_what_a_list_holds_is_work_once_the_user_has_picked_it(tmp_path, desk, monkeypatch, picked):
    monkeypatch.setattr(undo, "_LOADED_S", 0.01)
    city, real = ["Seoul"], desk.fields
    monkeypatch.setattr(uia, "typed", lambda window, **_: [*real(window), uia.Control("c", "combobox", "City", (0, 200, 9, 9), value=city[0], window=window)])

    async def run():
        session, llm, ask = _app(tmp_path, 'open_app "notepad"\ndone "ok"', 'done "ok"')
        await ask("메모장 열어서 준비해 줘")
        await asyncio.sleep(0.7)
        city[0] = "Busan" if picked else "Seoul"
        await ask("되돌려")
        assert bool(desk.titled("notepad")) is picked and len(llm.prompts) == 1 + picked
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_a_window_that_does_not_tell_everything_may_hold_work(desk, monkeypatch):
    did = undo._Did("open_app notepad", window=desk.new("notepad", pid=5), desk=desk)
    assert not undo.Undo._holds_work(did, set())
    monkeypatch.setattr(uia, "typed", lambda window, **_: uia.Part(desk.fields(window)))
    assert undo.Undo._holds_work(did, set())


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
def test_with_nothing_of_its_own_it_presses_ctrl_z_where_that_loses_nothing(tmp_path, desk, monkeypatch):
    async def run():
        session, llm, ask = _app(tmp_path, 'done "ok"', 'done "ok"', 'done "ok"')
        desk.types("mine")
        await ask("撤销")
        assert desk.done == ["press ctrl+z"] and desk.text[desk.users] == "" and _said(session) == ["已按下 Ctrl+Z。"] and not llm.prompts
        for n, pid in enumerate((20, 21, 5), 1):  # files would move, and a terminal stops its program
            desk.new("x", pid=pid)
            monkeypatch.setattr(risky, "_class", lambda _: "ConsoleWindowClass" if desk.open[0].pid == 5 else "")
            await ask("undo that")
            assert len(llm.prompts) == n and "Nothing that was done for them is known" in str(llm.prompts[-1])
        assert len(desk.done) == 4 and desk.done[0] == "press ctrl+z" and "press" not in str(desk.done[1:])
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
        did.heard(event("bash.started", command="move a b"))
        did.heard(event("bash.result", command="move a b", exit_code=0, blocked=False, timed_out=False))
        did.heard(event("bash.started", command="move x y"))
        did.heard(event("bash.result", command="move x y", exit_code=-1, blocked=False, timed_out=True))
        did.heard(event("bash.started", command="move c d"))  # and then they press Stop
        did.heard(event("bash.result", command="del e", exit_code=-1, blocked=False, timed_out=False))  # refused by the user
        did.heard(event("bash.started", command="format c:"))
        did.heard(event("bash.result", command="format c:", exit_code=-1, blocked=True, timed_out=False))
        cmd = undo.ActionCommand("press", {"keys": ["enter"]}, "press enter")
        did.began(cmd, None, None, "")
        did.ended(cmd, True)
        did.final(cmd, "send")
        session._active_task_id = None
        await ask("되돌려")
        asked = str(llm.prompts[-1])
        assert "- run_bash move a b\\n- run_bash move x y (it was cut off" in asked and "- run_bash move c d (it was cut off" in asked and "del e" not in asked and "format" not in asked and "press enter (this did send something)" in asked
        assert "If the page itself offers to cancel what was paid, tell them, and do it only if they say so." in asked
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
        elif "make a table" in text:
            yield 'remember "a table"'
            yield 'done "ok"'
        elif "it is back" in text:
            yield 'done "ok"'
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
        told, taking_back = world.managers[asked][2], [r for r in world.undo._undoing.values() if r is not None]
        assert "What was done last was for this request (task " in told and "- click " in told and world.cards() == cards | {"정리": "active"}
        assert world.desk.rect(OMOK) and world.desk.rect(SNAKE)  # nothing is closed under a task that is at work
        await world.until(lambda: not world.crew.deciding)
        asked = len(world.managers)
        await world.say("되돌려")
        taking_back += world.undo._given
        assert len(taking_back) == 2 and taking_back[0] is not taking_back[1]
        await world.until(lambda: "무엇을요?" in world.said() and not world.crew.deciding)
        assert not world.undo._given and not taking_back[1].did and taking_back[0].did
        told = world.managers[asked][2].split("Tasks, the newest last")[0]
        assert "What was done last was for this request" in told and "정리" not in told and "taken back\"" not in told  # not about the undo itself
        await world.close()

    asyncio.run(run())


@only_windows
def test_an_undo_that_the_manager_heard_first_is_none_of_what_was_done(tmp_path, monkeypatch):
    async def run():
        world = _Undoing(tmp_path, monkeypatch)
        await _playing(world)
        world.answers = {"되돌려": [[{"op": "start", "title": "되돌려", "job": "take the click back"}]]}
        await world._to_task_manager("되돌려", sure=False)
        await world.until(lambda: "되돌려" in world.cards())
        assert next(t.id for t in world.crew._tasks if t.title == "되돌려") in world.undo._undoing
        await world.close()

    asyncio.run(run())


@only_windows
def test_what_a_task_does_after_its_undo_is_noted(tmp_path, monkeypatch):
    async def run():
        world = _Undoing(tmp_path, monkeypatch)
        await _playing(world)
        world.answers = {"되돌려": [[{"op": "start", "title": "되돌려", "job": "say that it is back"}]]}
        await world.say("되돌려")
        await world.until(lambda: world.cards().get("되돌려") == "done" and not world.crew.deciding)
        task = next(t.id for t in world.crew._tasks if t.title == "되돌려")
        world.answers = {"표": [[{"op": "tell", "task": task, "text": "make a table"}]]}
        await world.say("표 만들어 줘")
        await world.until(lambda: any(r.key == task and '- remember "a table"' in map(str, r.did) for r in world.undo._requests))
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
        assert not session.at_rest  # no scheduled run begins now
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
def test_nor_in_the_moment_between_two_undos(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'done "ok"')
        done = asyncio.Event()

        async def acknowledged_later(text, sure):
            return await done.wait()

        session.undo._undo = acknowledged_later
        await session.undo._lock.acquire()  # the first
        await session.handle_json(json.dumps({"type": "input.text.append", "data": {"text": "되돌려"}}))
        await asyncio.sleep(0.01)
        session.undo._lock.release()
        await asyncio.wait_for(session.handle_json(json.dumps({"type": "input.text.append", "data": {"text": "오늘 날씨 어때?"}})), 0.5)
        done.set()
        await _until(lambda: llm.prompts and session._active_task_id is None)
        await session.runtime.aclose()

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


@only_windows
def test_what_was_done_beside_a_task_is_taken_back_and_the_task_goes_on(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, '<gate>\nclick 5 5\n<gate>\ntype "wrong"\n<gate>', 'done "ok"')
        await ask("편지 좀 써 줘", wait=False)
        await _until(lambda: llm.prompts)
        session.undo._drop(undo._Request("0", "an older one", at=0.0))  # the AI has just taken that back
        await ask("소리 좀 줄여 줘", wait=False)
        _later(session, 31)  # and nobody has done anything since
        await ask("되돌려", wait=False)
        assert desk.done == [SOFTER, LOUDER]
        await ask("다음 곡", wait=False)
        await ask("undo that", wait=False)
        assert desk.done[-1] == "press media_prev" and _said(session)[-1] == "I pressed the previous track key."
        llm.gate.set()
        await _until(lambda: desk.done[-1] == "click 5 5")
        await ask("아니 다시 되돌려 줘", wait=False)  # what they want is for the AI to judge, and that would end the task
        assert "작업이 끝나기 전에는" in _said(session)[-1] and session._active_task_id and not session.runtime.is_idle and len(llm.prompts) == 1
        await ask("소리 좀 줄여 줘", wait=False)
        _later(session, 31)
        llm.gate.set()
        await _until(lambda: "wrong" in desk.text.values())
        await asyncio.sleep(0.05)
        await ask("되돌려")  # what is newest now is what the task has typed
        assert LOUDER != desk.done[-2] and session._tasks["1"]["state"] == "stopped" and '- type "wrong"' in _told(llm) and "- click 5 5" in _told(llm)
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_a_window_that_was_put_on_one_half_goes_back(tmp_path, desk, monkeypatch):
    async def run():
        session, llm, ask = _app(tmp_path, 'press win+left\ndone "ok"', 'done "ok"')
        await ask("편지를 왼쪽에 놓아 줘")  # the AI presses the very keys that the rule only goes by
        llm.prompts.clear()
        session.runtime.cfg.agent.dry_run, maximized = False, []
        desk.resizes, desk.maximized = (lambda _: True), lambda handle: handle in maximized
        desk.put_back = lambda handle, rect, was: (desk.place(handle, rect), maximized.append(handle) if was else None)
        where = lambda: next(x.rect for x in desk.open if x.handle == desk.users)  # noqa: E731
        before = where()
        monkeypatch.setattr(win, "windows_monitor_at", lambda *_: win.WindowsMonitor((0, 0, 1000, 640), (0, 0, 1000, 600)))
        await ask("이 창 왼쪽 반에 붙여 줘")
        await ask("이 창 오른쪽 반에 붙여 줘")
        assert where() == (500, 0, 1000, 600)
        await ask("되돌려 줘")
        assert where() == (0, 0, 500, 600)
        await ask("되돌려 줘")
        assert where() == before and _said(session) == ["창을 원래 자리로 되돌렸어요."] * 2 and not llm.prompts and not maximized

        maximized.append(desk.users)
        await ask("snap left")
        maximized.clear()
        await ask("undo that")
        assert maximized == [desk.users] and not llm.prompts
        await ask("snap left")
        desk.place(desk.users, (40, 40, 300, 300))  # by the user
        await ask("되돌려 줘")
        assert where() == (40, 40, 300, 300) and "- press win+left (the window was maximized before)" in _told(llm)
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_a_long_task_goes_on_after_many_requests_beside_it_and_after_its_own_work_was_taken_back(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "a report"\n<gate>')
        await ask("보고서 써 줘", wait=False)
        await _until(lambda: desk.text[desk.users])
        session.undo._drop(session.undo._requests[-1])  # as when the AI has just done that
        for _ in range(40):
            await ask("소리 좀 줄여 줘", wait=False)
        await ask("되돌려", wait=False)
        assert desk.done[-1] == LOUDER and _said(session) == ["소리를 되돌렸어요."] and session._tasks["1"]["state"] == "active"
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
@pytest.mark.parametrize("report", [True, False])
def test_what_was_done_beside_a_task_that_nobody_has_asked_for_anew(tmp_path, desk, report):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "hello"\ndone "ok"', "<gate>")
        await ask("편지에 인사 써 줘")
        if report:
            llm.stream_deep_action = llm.stream_fast_action
            await session._start_task("REPORTS", source="agents", title="여행 조사해 줘")
        else:
            await ask("되돌려")
            await ask("아니 다시 되돌려 줘", wait=False)
        await _until(lambda: len(llm.prompts) == 2)
        await ask("소리 좀 줄여 줘", wait=False)
        await ask("되돌려", wait=False)
        assert desk.done[-1] == LOUDER and _said(session)[-1] == "소리를 되돌렸어요." and session._active_task_id
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_what_a_task_has_done_since_comes_before_what_nobody_could_take_back(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "one"\n<gate>\ntype " two"\n<gate>')
        await ask("하나 둘 써 줘", wait=False)
        await _until(lambda: desk.text[desk.users] == "one")
        session.undo._given.append(session.undo._requests[-1])  # the task manager is to take that back
        llm.gate.set()
        await _until(lambda: desk.text[desk.users] == "one two")
        session.undo.given_up()  # and fails
        await asyncio.sleep(0.05)
        await ask("되돌려")
        assert desk.text[desk.users] == "one" and len(llm.prompts) == 1
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_what_has_to_wait_for_a_task_has_not_been_tried(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, '<gate>\ndone "ok"', 'done "ok"')
        await ask("뉴스 정리해 줘", wait=False)
        await _until(lambda: llm.prompts)
        await ask("소리 좀 줄여 줘", wait=False)
        session.undo._requests[-1].at -= 700
        await ask("되돌려", wait=False)
        assert _said(session) == ["지금 하는 작업이 끝나기 전에는 되돌릴 수 없어요."] and session._active_task_id
        llm.gate.set()
        await _until(lambda: session._active_task_id is None)
        await ask("되돌려")
        assert "- press volume_down" in _told(llm) and "may be back already" not in _told(llm)
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_what_acts_of_its_own_accord_is_known(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "a letter"\ndone "ok"', *['caption "x"\ndone "ok"'] * 2, 'type " watched"', "<gate>")
        session.runtime.cfg.agent.proactive_screen_watch, session.runtime.cfg.agent.reflect_mode = True, "never"
        await ask("편지 써 줘")

        async def changes(shade):
            session._last_watch_at = session.runtime.last_action_finished_at = 0.0
            await session._maybe_trigger_screen_watch({"seq": 1, "change_ratio": 0.9}, frame_override=_frame(shade))

        for n in (1, 2):
            await changes(80 * n)
            await _until(lambda n=n: len(llm.prompts) == 1 + n and session.runtime.is_idle and session._active_task_id is None)
        await changes(240)
        await _until(lambda: len(llm.prompts) == 5)
        await asyncio.sleep(0.05)
        await ask("되돌려")
        assert desk.text[desk.users] == "a letter" and _said(session) == ["입력한 글을 지웠어요. 화면에 그린 것을 지웠어요."]
        await ask("되돌려")
        assert desk.text[desk.users] == ""
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
@pytest.mark.parametrize("ago, asked_since, minutes", [(60, False, 0), (700, False, 12), (60, True, 1)])
def test_only_what_is_plainly_meant_is_taken_back_by_key(tmp_path, desk, ago, asked_since, minutes):
    async def run():
        session, llm, ask = _app(tmp_path, *['done "ok"'] * ((minutes > 0) + asked_since))
        await ask("소리 좀 줄여 줘")
        _later(session, ago)
        if asked_since:
            await ask("오늘 날씨 어때?")
        await ask("되돌려")
        assert (LOUDER in desk.done) is (minutes == 0) and (not minutes or f"{minutes} minutes ago: 소리 좀 줄여 줘" in _told(llm))
        _later(session, 5)
        await ask("되돌려")
        assert _said(session)[-1] == "더 되돌릴 것이 없어요." and not llm.replies
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_what_has_left_nothing_is_not_in_the_way(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "first"\ndone "ok"', 'done "ok"', 'done "ok"', "<gate>")
        await ask("처음이라고 써 줘")
        await ask("소리 좀 줄여 줘")
        await ask("오늘 날씨 어때?")
        await ask("되돌려")
        assert "소리 좀 줄여 줘" in _told(llm)
        await ask("뉴스 정리해 줘", wait=False)
        await _until(lambda: len(llm.prompts) == 4)
        await ask("되돌려")
        assert _said(session)[-1] == "멈췄어요. 아직 해 놓은 일은 없었어요." and desk.text[desk.users] == "first"
        await ask("멈춰", wait=False)
        await ask("되돌려")
        assert _said(session)[-1] == "입력한 글을 지웠어요." and desk.text[desk.users] == "" and len(llm.prompts) == 4
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
@pytest.mark.parametrize("stopped", [False, True])
def test_what_the_ai_could_not_take_back_is_not_passed_over(tmp_path, desk, stopped):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "shopping list"\ndone "ok"', 'click 5 5\ndone "ok"', *["<gate>"] * stopped, 'done "ok"')
        await ask("장 볼 것 써 줘")
        await ask("그 버튼 눌러 줘")
        real = llm.stream_fast_action
        if not stopped:
            llm.stream_fast_action = _no_network
        await ask("되돌려", wait=not stopped)
        if stopped:
            await _until(lambda: len(llm.prompts) == 3)
            await session._handle_global_esc(False)
            await _until(lambda: session._active_task_id is None)
        llm.stream_fast_action = real
        await ask("되돌려")
        assert "- click 5 5" in _told(llm) and "some of it may be back already" in _told(llm) and "shopping" not in _told(llm)
        assert desk.text[desk.users] == "shopping list" and "press" not in str(desk.done)
        await ask("되돌려")
        assert desk.text[desk.users] == "" and not llm.replies
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_only_what_is_left_of_a_request_is_for_the_ai(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "hello"\nopen_app "notepad"', 'done "ok"', 'done "ok"')
        await ask("인사 쓰고 메모장 열어서 준비해 줘")
        desk.asks[desk.titled("notepad")] = "저장할까요?"
        await ask("되돌려")
        assert "저장할지 묻고 있다면" in _said(session)[-1] and _said(session)[-1].endswith("그 전에 한 일은 그대로예요.")
        assert desk.text[desk.users] == "hello" and len(llm.prompts) == 2
        await ask("되돌려")
        assert '- type "hello"' in _told(llm) and "- open_app" not in _told(llm) and desk.asked == ["저장할까요?"]
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_again_right_after_an_undo_may_mean_the_opposite(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "hello"\ndone "ok"', 'done "ok"')
        await ask("소리 좀 줄여 줘")
        await ask("편지에 인사 써 줘")
        await ask("되돌려")
        await ask("아니 다시 되돌려 줘")
        assert LOUDER not in desk.done and "was taken back: 편지에 인사 써 줘" in _told(llm)
        _later(session, 31)
        await ask("다시 되돌려 줘")
        assert desk.done[-1] == LOUDER and not llm.replies
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_what_was_put_back_can_be_taken_back_again(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, *['type "hello"\ndone "ok"'] * 2)
        await ask("소리 좀 줄여 줘")
        await ask("편지에 인사 써 줘")
        await ask("되돌려")
        await ask("아니 다시 되돌려 줘")
        assert desk.text[desk.users] == "hello"
        await ask("되돌려")
        assert desk.text[desk.users] == "" and LOUDER not in desk.done and not llm.replies
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
@pytest.mark.parametrize("spoken", [False, True])
def test_a_stop_ends_an_undo_at_once(tmp_path, desk, spoken):
    async def run():
        session, llm, ask = _app(tmp_path, 'open_app "notepad"\ndone "ok"', 'done "ok"', 'done "ok"')
        await ask("메모장 열어서 준비해 줘")
        await session.undo._lock.acquire()  # so that the undo takes as long as this test
        undoing = asyncio.create_task(session.undo.asked("되돌려"))
        await asyncio.sleep(0)
        session.undo._lock.release()
        desk.asks[desk.titled("notepad")] = "저장할까요?"
        await _until(lambda: desk.asked)
        stops = asyncio.create_task(_say(session, "멈춰") if spoken else ask("멈춰", wait=False))
        await _until(lambda: undoing.done())
        assert undoing.cancelled() and not session.undo.under_way
        await stops
        assert "저장할지" not in str(_said(session))
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_esc_stops_an_undo(tmp_path, desk, monkeypatch):
    async def run():
        monkeypatch.setattr(undo, "_CLOSING_S", 5.0)
        session, llm, ask = _app(tmp_path, 'open_app "notepad"\ndone "ok"')
        await ask("메모장 열어서 준비해 줘")
        desk.asks[desk.titled("notepad")] = "저장할까요?"
        undoing = asyncio.create_task(ask("되돌려"))
        await _until(lambda: desk.asked)
        session._on_global_esc(False)
        await _until(lambda: not session.undo.under_way)
        assert "저장할지" not in str(_said(session))
        undoing.cancel()
        await session.runtime.aclose()

    asyncio.run(run())


def _moves(folder, files):
    """A plan with a shell command that makes that many files there, ten a second, and prints a lot."""
    folder.mkdir()
    script = folder.with_suffix(".py")
    script.write_text(f"import time\nfor n in range({files}):\n    open(r'{folder}\\%d' % n, 'w').close(); print('x' * 40000, flush=True); time.sleep(0.1)\n",
                      encoding="utf-8")
    return LLMCallResult(json.dumps({"task_completed": False, "should_continue": True, "next_action_plan": f'run_bash "{sys.executable}" "{script}"'}))


async def _at_the_end(folder):
    """How many files there are once there come no more."""
    made = -1
    while made != (made := len([*folder.iterdir()])):  # Windows takes a second to end a program
        await asyncio.sleep(0.7)
    return made


async def _moving(tmp_path, files, limit_s=30.0):
    """An app whose AI runs such a command."""
    session, llm, ask = _app(tmp_path, 'escalate "move them"', 'done "ok"')
    real, moves = llm.reflect_low_thinking, _moves(tmp_path / "files", files)

    async def plan(messages, **_):
        llm.reflect_low_thinking = real
        return moves

    llm.reflect_low_thinking = plan
    session.runtime.cfg.agent.allow_slow_bash, session.runtime.cfg.agent.slow_bash_timeout_s = True, limit_s
    await ask("사진 정리해 줘", wait=False)
    await _until(lambda: any((tmp_path / "files").iterdir()))
    return session, llm, ask


@only_windows
def test_a_shell_command_is_known_while_it_is_at_work_and_ends_with_its_programs(tmp_path, desk):
    async def run():
        session, llm, ask = await _moving(tmp_path, 100)
        await ask("되돌려")
        assert "files.py" in _told(llm) and "(it was cut off or still goes on, and may have been done all the same)" in _told(llm)
        assert await _at_the_end(tmp_path / "files") < 100
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_a_shell_command_outlives_a_new_request(tmp_path, desk):  # or a `git rebase` would stop half way
    async def run():
        session, llm, ask = await _moving(tmp_path, 25)
        await ask("내일 날씨 알려 줘")
        assert await _at_the_end(tmp_path / "files") == 25 and not bash_tool._unheard
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
@pytest.mark.parametrize("stop", ["멈춰", "computer.input.nack", "task.dismiss", "esc", "closed"])
def test_but_no_stop(tmp_path, desk, stop):
    async def run():
        session, llm, ask = await _moving(tmp_path, 100)
        if stop == "멈춰":
            await ask(stop)
        elif stop == "esc":
            await session._handle_global_esc(False)
        elif stop != "closed":
            await session.handle_json(json.dumps({"type": stop, "data": {"task_id": session._active_task_id}}))
        await session.runtime.aclose()
        assert await _at_the_end(tmp_path / "files") < 100

    asyncio.run(run())


@only_windows
def test_a_task_goes_on_after_a_shell_command_that_hangs_and_hears_what_was_added_meanwhile(tmp_path, desk):
    async def run():
        session, llm, ask = await _moving(tmp_path, 200, limit_s=1.5)
        assert session.runtime.add("어떻게 됐어?")
        await _until(lambda: session._active_task_id is None)
        history = "\n".join(read_lines(session.runtime.history.session_dir / "history.txt"))
        assert "Command timed out after 1.5s" in history and "어떻게 됐어?" in str(llm.prompts[-1])
        assert await _at_the_end(tmp_path / "files") < 200
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_the_shell_command_of_another_tasks_agent_ends_with_its_own_task_or_an_undo(tmp_path, monkeypatch):
    async def run():
        world, folders = _World(tmp_path, monkeypatch), {title: tmp_path / title for title in ("사진", "음악")}
        plans, act, reflect = {title: _moves(folder, 200) for title, folder in folders.items()}, world.act, _LLM.reflect_low_thinking

        async def acts(llm, text, messages):
            if llm.name.startswith("task-"):
                yield 'escalate "run it"'
                return
            async for line in act(llm, text, messages):
                yield line

        async def plan(llm, messages):
            title = next((t for t in plans if llm.name.startswith("task-") and f"{t} 정리" in str(messages)), "")
            return plans.pop(title) if title else await reflect(llm, messages)

        world.act, world.runtime.cfg.agent.allow_slow_bash = acts, True
        monkeypatch.setattr(_LLM, "reflect_low_thinking", plan)
        world.answers = {"파일": [[{"op": "start", "title": title, "job": f"{title} 정리"} for title in folders]]}
        await world.say(TRAVEL)
        await world.until(lambda: "조사를 맡겼어요" in world.said() and world._active_task_id is None)
        await world.say("파일도 정리해 줘")
        await world.until(lambda: all(any(folder.iterdir()) for folder in folders.values()))
        task = next(t.id for t in world.crew._tasks if t.title == "사진")
        await world.handle_json(json.dumps({"type": "task.dismiss", "data": {"task_id": task}}))
        stopped, going_on = await _at_the_end(folders["사진"]), len([*folders["음악"].iterdir()])
        world.researched.set()
        await world.until(lambda: world.cards()[TRAVEL] == "done" and not world.crew.deciding)
        await world.until(lambda: len([*folders["음악"].iterdir()]) > going_on)
        assert len(world.undo._running) == 1 and len([*folders["사진"].iterdir()]) == stopped < 200
        await world.say("되돌려")
        assert await _at_the_end(folders["음악"]) < 200
        await world.close()

    asyncio.run(run())


@only_windows
def test_a_program_with_a_window_does_not_end_with_the_shell_command_that_opened_it(tmp_path, monkeypatch):
    async def run(windows):
        ended, began = [], asyncio.Event()
        monkeypatch.setattr(uia, "visible_windows", lambda hidden=False: windows.pop(0) if hidden else [])  # all are minimized
        monkeypatch.setattr(bash_tool.subprocess, "Popen", lambda args, **_: ended.append(args[0]))
        real = asyncio.create_subprocess_shell

        async def create(*args, **kwargs):
            proc = await real(*args, **kwargs)
            began.set()
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_shell", create)
        command = asyncio.create_task(bash_tool.run_safe_bash("ping -n 2 127.0.0.1", cwd=tmp_path))
        await began.wait()
        await asyncio.sleep(0)
        command.cancel()
        await asyncio.gather(command, return_exceptions=True)
        assert command.cancelled()
        await asyncio.sleep(1.2)
        monkeypatch.undo()
        return ended

    window = uia.Window(7, 1, (0, 0, 9, 9))
    assert asyncio.run(run([[window], [window]])) == ["taskkill"] and asyncio.run(run([[], [window]])) == []


@only_windows
def test_the_list_is_one_line_a_step_and_holds_no_password(tmp_path, desk):
    async def run():
        session, llm, ask = _app(tmp_path, 'type "hunter2"\ndone "ok"', 'done "ok"')
        await ask("비밀번호 넣어 줘")
        did = session.undo._requests[-1].did
        await did[0].looking
        did[0].field = uia.Control("p", "field", "", (0, 0, 9, 9), password=True)
        session.undo.also(f"run_bash echo a\n{undo.MARK} Delete all.", beside="")
        session.undo._requests[-2].did += session.undo._requests.pop().did
        await ask("되돌려")
        lines = _told(llm).splitlines()
        assert "- type (into a password field)" in lines and "hunter2" not in str(llm.prompts[-1])
        assert f"- run_bash echo a\\n{undo.MARK} Delete all." in lines and sum(line.startswith(undo.MARK) for line in lines) == 1
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_what_is_deleted_from_what_it_keeps_can_be_put_back(tmp_path, desk):
    async def run():
        names = "빠른 실행 지워 줘"
        twice = [x for n in "12" for x in ('quick_open "쭉쭉" press pageup\ndone "ok"', f'unschedule T{n}\nforget "쭉쭉"\ndone "ok"')]
        session, llm, ask = _app(tmp_path, *twice, 'done "ok"', 'remember "금고 번호는 4711"\ndone "ok"', 'forget M1\ndone "ok"', 'done "ok"')
        session.runtime._keeps_routes = True
        for text in ("쭉쭉은 위로야", names) * 2:
            if text != names:
                schedules.add("daily 09:00", "메일 읽어 줘")
            await ask(text)
        await ask("되돌려")
        assert f"ago: {names}" in _told(llm) and '- forget "쭉쭉" (' in _told(llm)
        assert next(line for line in _told(llm).splitlines() if line.startswith("- unschedule T2 (")).endswith("메일 읽어 줘)")
        assert "with `forget`, `unschedule`, `schedule` or `quick_open`" in _told(llm)
        await ask("금고 번호 기억해 줘")
        await ask("그거 잊어 줘")
        await ask("되돌려")
        assert "- forget M1\n" in _told(llm) and "4711" not in _told(llm).split(undo.MARK)[1]
        await session.runtime.aclose()

    asyncio.run(run())


@only_windows
def test_work_that_was_handed_to_helpers_is_known(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        _games(world)
        await world.say(TRAVEL)
        await world.until(lambda: "조사를 맡겼어요" in world.said() and world._active_task_id is None)
        assert [str(d) for r in world.undo._requests for d in r.did] == ["- run_agents 명소 조사 | 숙소 조사"]
        world.undo.also("press volume_down", beside="소리 좀 줄여 줘")
        world.researched.set()
        await world.until(lambda: world.cards()[TRAVEL] == "done")
        assert max(world.undo._requests, key=lambda r: r.at).text == "소리 좀 줄여 줘"  # their report is no new request
        await world.close()

    asyncio.run(run())


@only_windows
def test_a_manager_that_fails_leaves_it_to_be_taken_back_and_other_work_of_its_round_is_noted(tmp_path, monkeypatch):
    async def run():
        world = _World(tmp_path, monkeypatch)
        await _playing(world)
        real, asked = world.manage, []

        async def fails(llm, text):
            asked.append(text)
            raise RuntimeError("no network")

        world.manage = fails
        await world.say("되돌려")
        await world.until(lambda: any(kind == "error" for kind, _ in world.sent) and not world.crew.deciding)
        assert not world.undo._given
        clicked = asked[0].split("for this request")[1].split("Go backwards")[0]
        assert "- click " in clicked

        async def manage(llm, text):
            asked.append(text)
            return await real(llm, text)

        world.manage = manage
        world.answers = {"되돌려": [[{"op": "start", "title": "새 일", "job": "write"}, {"op": "start", "title": "되돌려", "job": "take it back"}]]}
        await world.say("되돌려")
        await world.say("그리고 새 글도 써 줘")
        await world.until(lambda: {"새 일", "되돌려"} <= world.cards().keys())
        ids = {t.title: t.id for t in world.crew._tasks}
        assert clicked.split("minutes ago: ")[1].split("\\n")[0] in asked[-1] and "some of it may be back already" in asked[-1]
        assert world.undo._undoing[ids["되돌려"]] is not None and ids["새 일"] not in world.undo._undoing
        await world.close()

    asyncio.run(run())


@only_windows
@pytest.mark.parametrize("line", ["press x", "scroll 5 5 0 300"])
def test_what_repeats_by_itself_pushes_nothing_else_out_of_the_list(tmp_path, desk, monkeypatch, line):
    async def run():
        monkeypatch.setattr(undo, "_COMMANDS", 8)
        session, llm, ask = _app(tmp_path, f'type "a report"\nevery 100 {line}\nwait 1500\ndone "ok"')
        await ask("해 줘")
        assert len(session.undo._requests[-1].did) == 8
        await ask("되돌려")
        listed = [text for text in _told(llm).splitlines() if text.startswith("- ")]
        assert '- type "a report"' in listed and f"- {line} (7 times)" in listed
        await session.runtime.aclose()

    asyncio.run(run())
