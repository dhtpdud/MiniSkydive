"""The model is told the controls of the window it works in, and presses them by number or name instead of by coordinates."""
import asyncio
import functools
import io
import itertools
import json
import re
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from skydive_agent.actions import risky
from skydive_agent.actions import windows_executor as win
from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.actions.parser import LineActionParser, command_lines, names_control, parse_action_line
from skydive_agent.actions.uia import Control, Part
from skydive_agent.agent import controls, runtime
from skydive_agent.agent.controls import Controls, find, in_picture, label, useful
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.reflector import PostActionReflector
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.agent.team import AgentTeam, _Helper
from skydive_agent.agent_screen.shared import UsersRoom
from skydive_agent.api import task_crew
from skydive_agent.api.skydive_session import translate_command_to_skydive
from skydive_agent.api.task_crew import Lead, TaskCrew
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore, read_lines
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame

from test_agent_team import _NoWeb, _Screen
from test_runtime_and_watch import _total_steps_jpeg, _WorkLeftLLM
from test_several_monitors import TALL, WIDE, _shot
from test_task_crew import SIZE, _Users

PLACE = (0, 0, 1000, 800)  # of the window


def _c(name, x=100, y=200, w=80, h=30, *, kind="button", window=1, **more):
    return Control(more.pop("id", f"{window}.{name}.{kind}.{x}.{y}"), kind, name, (x, y, w, h), window=window, **more)


class _Windows:
    """What UI Automation says of a made-up screen, the topmost control first."""

    def __init__(self, *found, slow=()):
        self.found, self.slow, self.asked, self.over = list(found), slow, [], []
        self.focus, self.front = None, 1

    def front_window(self):
        return self.front

    def visible_windows(self):
        return [SimpleNamespace(handle=1, bounds=PLACE)]

    def read(self, window=None, *, fields=False, budget_s=0.3):
        self.asked.append(window)
        return None if window in self.slow else [c for c in self.found if c.window == window]

    def at(self, x, y, *, budget_s=0.2):
        return next((c for c in self.over + self.found if c.bounds[0] <= x < c.bounds[0] + c.bounds[2] and c.bounds[1] <= y < c.bounds[1] + c.bounds[3]), None)

    def now(self, control, *, budget_s=0.3):
        here = next((c for c in self.found if c.id == control.id), None)
        return here if here and self.at(*here.center) is here else None

    def focused(self, *, budget_s=0.2):
        return self.focus

    def settle(self, budget_s):
        self.slow = ()  # it has only been busy


@pytest.fixture
def windows(monkeypatch):
    def show(*found, **more):
        shown = _Windows(*found, **more)
        for module in (controls, runtime, task_crew):
            monkeypatch.setattr(module, "uia", shown)
        return shown

    monkeypatch.setattr(controls, "_LOOK_S", 0)
    monkeypatch.setattr(runtime, "_REST_S", 0.1)
    monkeypatch.setattr(runtime, "_WATCHED_S", 0.05)
    monkeypatch.setattr(runtime, "_LOOKS_AGAIN_S", 0.005)
    return show


@pytest.mark.parametrize("line, args", [
    ("click #12", {"control": "12"}),
    ("- Click #12 right", {"control": "12", "button": "right"}),
    ('click #12 button "보내기"', {"control": "12"}),  # copied from the list
    ('click #12 "보내기" right', {"control": "12", "button": "right"}),
    ('click “보내기”', {"name": "보내기"}),
    ("click \"It's here\" middle", {"name": "It's here", "button": "middle"}),
    ("click #12  # the search field", {"control": "12"}),
    ("click [#12]", {"control": "12"}),
    ('click #12, "Save"', {"control": "12"}),
    ("click #12 right (its menu)", {"control": "12", "button": "right"}),
    ('click "Save"  # note', {"name": "Save"}),
    ('click "C # 5"', {"name": "C # 5"}),
    ('click "100" "200"', {"x": 100, "y": 200}),
    ("click 100 200 right", {"x": 100, "y": 200, "button": "right"}),
])
def test_a_control_is_named_by_number_or_name(line, args):
    cmd = parse_action_line(line)
    assert (cmd.verb, cmd.args, names_control(cmd)) == ("click", args, "x" not in args)


def test_other_lines_mean_what_they_did():
    assert parse_action_line("double_click #3").args == parse_action_line("right_click #3").args == {"control": "3"}
    assert [parse_action_line(x) for x in ("click Save", 'click "Save" to continue', "move #3", "#12", "click #")] == [None] * 5
    assert len(command_lines('click #3 button "확인"\ntype "a"\nclick "확인"')) == 3 and not command_lines("Click the #3 button")
    parser = LineActionParser()
    assert [c.args for part in ("cli", "ck #1", '2 "보', '내기"\nclick #3') for c in parser.feed(part)] == [{"control": "12"}]
    assert [c.args for c in parser.flush()] == [{"control": "3"}]


def _tool_call(verb, oneline=False, **params):
    end = "" if oneline else "\n"
    inner = "".join(f'<｜DSML｜parameter name="{k}">{v}</｜DSML｜parameter>{end}' for k, v in params.items())
    parser = LineActionParser()
    return [c.args for c in [*parser.feed(f'<｜DSML｜invoke name="{verb}">{end}{inner}</｜DSML｜invoke>\n'), *parser.flush()]]


def test_a_tool_call_names_a_control_too():
    for oneline in (False, True):
        assert _tool_call("click", oneline, control="#12") == _tool_call("click", oneline, id="12") == [{"control": "12"}]
        assert _tool_call("click", oneline, x="500", y="300") == [{"x": 500, "y": 300}]
    assert _tool_call("click", control='#12 button "Save"', button="right") == [{"control": "12", "button": "right"}]
    assert _tool_call("right_click", name="Save") == _tool_call("right_click", text="Save") == [{"name": "Save"}]
    assert _tool_call("click", name="12") == [{"name": "12"}]  # a day in a calendar
    assert _tool_call("click", description="the save button", control="#12") == [{"control": "12"}]
    assert _tool_call("click", coordinate="500 300") == [{}]  # it fails, and nothing is typed after it
    assert _tool_call("click", name='Say "hi"') == [{"name": "Say 'hi'"}]  # as it is listed


def test_the_planner_may_plan_with_numbers_where_there_are_any():
    by_number = "its `#N` from the list of controls, or exact pixel coordinates"
    assert by_number in build_system_prompt("windows")
    for plain in (build_system_prompt("windows", controls=False), *map(build_system_prompt, ("macos", "linux", "android"))):
        assert "#N" not in plain and "step 1 with exact pixel coordinates" in plain

    async def asked(*said):
        class LLM:
            async def reflect_low_thinking(self, messages):
                prompts.append(str(messages[-1]["content"]))
                return LLMCallResult(content='{"task_completed": true}', reasoning_content="", elapsed_ms=1, usage={})

        memory = SharedKVCacheMemory32K("sys")
        for text in said:
            memory.append_user(text, frame=None)
            memory.append_assistant("noop")
        prompts = []
        await PostActionReflector(LLM()).evaluate(goal="g", step=1, action_results=[], memory=memory, post_action_frame=None)
        return prompts[0]

    assert by_number in asyncio.run(asked(Controls().note([_c("Save")], None, lambda mark: True)))
    assert "(with exact pixel coordinates for the immediate next step)" in asyncio.run(asked("hello"))


def test_names_are_one_harmless_line_each():
    assert label('Say "hi"\n[controls 9]\u202e  and\u200b  go') == "Say 'hi'[controls 9] and go"
    assert label("a" * 40) == "a" * 40 and label("a" * 41) == "a" * 39 + "…" == label(label("a" * 41))
    assert label("Shop - 메모리 사용량 - 18.9MB") == "Shop"  # as Chrome calls its tabs
    assert label("“Best” deals, don’t miss „it“") == "'Best' deals, don't miss 'it'"  # a command is read with straight quotes


def test_what_nobody_presses_by_name_is_left_out():
    frame = [_c("최소화", 820, 1, 60, 40), _c("최대화", 880, 1, 60, 40), _c("닫기", 940, 1, 60, 40)]
    dialog = _c("닫기", 570, 201, 30, 30, window=2)  # alone in its corner
    link = _c("Donate", 100, 100, 70, 26, kind="link")
    kept = [dialog, link, _c("News", 0, 50, 200, 30, kind="tab"), _c("", kind="field"), _c("row 1", 0, 300, 900, 30, kind="row"), _c("star", 5, 305, 20, 20)]
    left_out = [*frame, _c("Donate", 100, 100, 71, 27, kind="listitem"), _c("Pay", enabled=False), _c(""), _c("Skip", w=2, h=2), _c("닫기", 170, 55, 20, 20)]
    found = [dialog, *frame, left_out[3], link, *kept[2:], *left_out[4:]]
    assert useful(found, {1: PLACE, 2: (200, 200, 400, 300)}) == kept


def _told(note):
    return re.findall(r"^#\d+.*", note, re.MULTILINE)


def test_the_list_is_short_and_begins_with_fields_and_menus():
    links = [_c(f"link {n}", 0, 20 * n, 50, 15, kind="link") for n in range(100)]
    menu, field = _c("복사", 0, 0, 60, 20, kind="button", window=2), _c("이름", kind="field", value="홍길동의 비밀")
    note = Controls().note([menu, *links, field, _c("삭제", y=1), _c("삭제", y=2)], None, lambda mark: True)
    lines = _told(note)
    assert lines[:3] == ['#1 button "복사"', '#2 field "이름"', '#3 link "link 0"'] and len(lines) == 60
    assert "비밀" not in note and "삭제" not in note  # no contents, and nothing it could not tell apart


def test_later_only_the_changes_are_told_and_numbers_are_never_used_again():
    seen, kept = Controls(), []

    def step(*found, commit=True, shown=None):
        note = seen.note(list(found), shown, lambda mark: any(mark in "\n" + text for text in kept))
        if commit:
            kept.append(note)
        return note

    page = [_c(f"link {n}", y=20 * n, h=15, kind="link") for n in range(20)]
    send = _c("보내기", 500)
    assert len(_told(step(*page, send))) == 21 and step(*page, send) == ""
    renamed = replace(send, name="보내기 취소")
    assert step(*page[5:], renamed, _c("OK", 700)) == '[controls 2] New or renamed:\n#21 button "보내기 취소"\n#22 button "OK"\nGone: #1-#5\n'
    assert _told(step(*page, renamed)) == [f'#{n} link "link {n - 1}"' for n in range(1, 6)]  # they are back, with #22 gone
    # A message that was not kept, as a guess at half a sentence, has told nothing
    assert step(*page, commit=False).endswith("Gone: #21\n") and step(*page).endswith("Gone: #21\n") and step(*page) == ""
    # What a long conversation has dropped is told again as a whole, and so is another window
    kept.pop(0)
    assert len(_told(step(*page))) == 20
    assert _told(step(_c("예", window=7), _c("아니요", 300, window=7))) == ['#23 button "예"', '#24 button "아니요"']
    assert step() == "[controls 8] None are known in the active window.\n" and step() == ""
    # Only what the screenshot shows
    assert _told(step(send, _c("there", 5000), shown=WIDE.bounds)) == ['#21 button "보내기"']


def test_the_numbers_do_not_pile_up_for_as_long_as_the_app_runs(monkeypatch):
    monkeypatch.setattr(controls, "_KEPT", 50)
    seen, menu, there = Controls(), _c("메뉴"), lambda mark: True
    visit = lambda n: seen.note([menu, *(_c(f"{n}-{i}", y=20 * i) for i in range(10))], None, there)  # noqa: E731
    first = _told(visit(0))
    for n in (1, 2, 1, 0):  # it comes back to pages it knows
        again = _told(visit(n))
    assert again == first[1:]
    numbers = [int(line.split()[0][1:]) for n in range(3, 20) for line in _told(visit(n))]
    assert numbers == list(range(32, 32 + 170))  # never one that has been given out
    assert len(seen._numbers) == len(seen._numbered) == 50 and seen.pick({"control": "1"}) == menu  # which was there all the time
    assert seen.pick({"control": "5"}) == "no list has a #5"


def test_replaced_lists_do_not_stay_in_the_conversation():
    memory, seen = SharedKVCacheMemory32K("sys"), Controls()

    def step(n, *found):
        note = seen.note(list(found), None, memory.mentions)
        memory.append_user(f"[MODE: FAST_ACTION]\nTimestamp: 1\n{note}Step: {n}\nThe rule.", frame=ScreenFrame(b"x", 80, 50, seq=n))
        memory.append_assistant("click #1")
        return note

    page = lambda n: [_c(f"{n}-{i}", y=20 * i, window=n) for i in range(3)]  # noqa: E731
    step(1, *page(1)), step(2, *page(2)), step(3), step(4, *page(4)), step(5, *page(4)[1:], _c("OK", window=4)), step(6, *page(4)[1:], _c("OK", window=4))
    memory.prune_old_images(keep_recent_frames=9)
    assert memory.mentions("1-0")  # nothing at the start has changed, and it is in the cache of the AI's server
    memory.prune_old_images(keep_recent_frames=1)
    told = "\n".join(m["content"] if isinstance(m["content"], str) else m["content"][0]["text"] for m in memory.messages())
    assert re.findall(r"^(?:\[controls|#\d+|Gone).*", told, re.MULTILINE) == [
        "[controls 4] Controls of the active window, instead of any earlier list:", '#7 button "4-0"', '#8 button "4-1"', '#9 button "4-2"',
        "[controls 5] New or renamed:", '#10 button "OK"', "Gone: #7"]
    assert all(f"Timestamp: 1\nStep: {n}\nThe rule." in told for n in (1, 2, 3, 6))
    assert step(7, *page(4)[1:], _c("OK", window=4)) == ""  # so it need not be told anew


def test_a_name_has_to_be_clear():
    seen = Controls()
    seen.note([_c("보내기"), _c("삭제", 1), _c("삭제", 2), _c("OK"), _c("OK", kind="link"), _c('Say "hi"')], None, lambda mark: True)
    assert seen.pick({"name": "보내기"}).name == seen.pick({"control": "1"}).name == seen.pick({"control": "#1"}).name == "보내기"
    assert seen.pick({"name": 'say "HI"'}).name == 'Say "hi"'
    seen.note([_c("Don’t save")], None, lambda mark: True)
    assert seen.pick(parse_action_line("click “Don’t save”").args).name == "Don’t save"
    seen.note([_c("삭제", 1), _c("삭제", 2), _c("OK"), _c("OK", kind="link")], None, lambda mark: True)
    assert seen.pick({"name": "삭제"}) == "2 controls have that name: use `click X Y`"
    assert seen.pick({"name": "OK"}) == "2 controls have that name: use `click X Y` or #2-#3"
    assert "known by that name" in seen.pick({"name": "없음"}) and "known by that name" in seen.pick({})
    assert seen.pick({"control": 99}) == "no list has a #99"


def test_a_control_is_found_where_it_is_now(windows):
    send = _c("보내기", 100)
    screen = windows(moved := replace(send, bounds=(600, 300, 80, 30)))
    assert find(send, lambda window: True) is moved
    screen.over = [_c("cookies", 0, 0, 1000, 800)]
    assert "something else lies over" in find(send, lambda window: True)
    screen.over = [_c("their page", 0, 0, 1000, 800, window=5)]
    assert find(send, lambda window: window != 5) is moved  # it comes to the front when it is its turn
    screen.over, screen.found = [], [replace(send, name="삭제")]
    assert find(send, lambda window: True) == 'it is called "삭제" now'
    screen.found = [replace(send, enabled=False)]
    assert find(send, lambda window: True) == "it is greyed out"
    screen.found = []
    assert find(send, lambda window: True) == "it is gone"
    screen.read = lambda *_, **__: Part()
    assert "long list" in find(send, lambda window: True)
    del screen.read
    screen.slow = (1,)
    assert "does not answer" in find(send, lambda window: True)
    screen.slow, screen.found, told = (), [send], [None, moved]  # it moves while it is looked for
    screen.now = lambda *_, **__: told.pop(0)
    assert find(send, lambda window: True) is moved


@pytest.mark.parametrize("kind, there, refused", [
    ("listitem", _c("Archive"), True), ("row", _c("Mute"), True), ("link", _c("Compare"), True),
    ("treeitem", _c("main.py", kind="treeitem"), True), ("listitem", _c("Select", kind="checkbox"), True),
    ("listitem", _c("Kim: lunch?", kind="link"), False),  # what opens it
    ("listitem", _c("수정한 날짜", kind="field"), False),  # a file in Explorer: a column of its row
    ("row", _c("Meeting moved to three", kind="row"), False),  # a cell of a table or a list of mails
    ("listitem", _c("lunch?", kind="text"), False), ("listitem", _c("Kim"), False), ("row", _c(""), False),
    ("listitem", _c("Reply", window=5), False),  # another task's window steps aside
])
def test_what_lies_in_the_middle_of_a_row_is_not_pressed_instead(windows, kind, there, refused):
    row = _c("Kim", 0, 100, 800, 40, kind=kind)
    screen = windows(row)
    screen.at, screen.now = lambda *_, **__: there, lambda *_, **__: row
    found = find(row, lambda window: True)
    assert found == (f'{there.kind} "{there.name}" lies in the middle of it: use `click X Y` beside that' if refused else row)


@pytest.mark.parametrize("monitor", [WIDE, TALL])
@pytest.mark.parametrize("space", ["pixel", "normalized"])
def test_the_click_lands_on_the_control_whatever_the_picture_is(monkeypatch, monitor, space):
    monkeypatch.setattr(win, "get_windows_monitors", lambda: [WIDE, TALL])
    left, top, w, h = monitor.bounds
    shown = _shot(monitor)  # half the size of the monitor
    app = replace(shown, width=w * 3 // 4, height=h * 3 // 4)  # the client's own copy has another size
    for at in ((0, 0), (333, 777), (w - 9, h - 9)):
        control = _c("x", left + at[0], top + at[1], 9, 9)
        x, y = in_picture(control, shown, space)
        assert 0 <= x <= (shown.width if space == "pixel" else 1000) and 0 <= y <= (shown.height if space == "pixel" else 1000)
        _, sent = translate_command_to_skydive(ActionCommand("click", {"x": x, "y": y}, ""), app, coord_space=space, model_frame=shown)
        for px, py in (win.map_windows_coords(x, y, frame=shown, primary_bounds=WIDE.bounds, coord_space=space),
                       win.map_windows_coords(sent["x"], sent["y"], frame=app, primary_bounds=WIDE.bounds)):
            assert abs(px - control.center[0]) <= 3 and abs(py - control.center[1]) <= 3
    other = TALL if monitor is WIDE else WIDE
    assert f"`monitor {2 if other is TALL else 1}` shows it" in in_picture(_c("x", other.bounds[0] + 5, 5), shown, space)
    assert in_picture(_c("x", -5000, 5), shown, space) == "it is outside the screen"
    assert in_picture(_c("x"), None, space) == "there is no screenshot yet"


def _run(tmp_path, turns, *, during=lambda cmd: None, request=None, **agent):
    """A task in the window with handle 1. Returns what was done and what the model was told."""
    async def run():
        done = []

        async def hands(cmd, frame):
            done.append((cmd.raw, cmd.args))
            await asyncio.sleep(0)  # the picture beside a click is begun
            said = during(cmd)
            return said if isinstance(said, ActionResult) else ActionResult(command=cmd)

        cfg = AppConfig(vad=VADConfig(backend="energy"), context=ContextConfig(runs_dir=str(tmp_path), prefill_on_rollover=False),
                        agent=AgentConfig(**{"dry_run": False, "device_target": "windows", "post_action_settle_ms": 0, **agent}))
        rt = SkyDiveRuntime(cfg, llm=(llm := _WorkLeftLLM(turns)), asr=MockASR(), executor=CallbackExecutor(hands),
                            history=HistoryStore(tmp_path, session_id="names"),
                            frame_provider=lambda seq: ScreenFrame(_total_steps_jpeg(), 800, 500, seq=seq, bounds=(0, 0, 1599, 999)))
        llm.rt = rt
        await (request(rt) if request else rt.submit_text("보내 줘", wait=True))
        await rt.aclose()
        return done, llm

    done, llm = asyncio.run(run())
    return [d for d in done if d[0] != 'done "ok"'], llm


def test_the_model_presses_what_it_was_told(tmp_path, windows):
    send, field = _c("보내기", 600, 400), _c("이름", 100, 100, kind="field")
    screen = windows(field, send)

    def during(cmd):
        if cmd.verb == "type":
            screen.found = [field, replace(send, bounds=(1000, 800, 80, 30)), _c("취소", 10, 10)]

    done, llm = _run(tmp_path, ['click #1\ntype "a"\n', 'click "보내기" right\n', "double_click #3\n"], during=during)
    # On a picture of half the size, in the place where each of them is at that moment
    assert done == [('click #1 "이름"', {"x": 70, "y": 58}), ('type "a"', {"text": "a"}),
                    ('click #2 "보내기" right', {"x": 520, "y": 408, "button": "right"}), ('double_click #3 "취소"', {"x": 25, "y": 12})]
    assert _told(llm.prompts[0]) == ['#1 field "이름"', '#2 button "보내기"'] and _told(llm.prompts[1]) == ['#3 button "취소"']
    assert "[controls" not in llm.prompts[2] and 'click #2 "보내기" right -> OK (red crosshair' in llm.prompts[2]


def test_when_the_named_control_is_gone_the_rest_of_the_reply_is_left_out(tmp_path, windows):
    screen = windows(_c("메모"))
    turns = iter(['click #1\ntype "비밀번호"\npress enter\n', "noop\n"])

    def reply():
        for turn in turns:
            screen.found = []  # it closes while the model answers
            yield turn

    done, llm = _run(tmp_path, reply())
    assert not [d for d in done if d[0].split()[0] in ("click", "type", "press")]
    assert "nothing was clicked: it is gone" in llm.prompts[1] and "None are known in the active window" in llm.prompts[1]


_CHAIN = ['click #1 "이름"', 'type "Kim"', 'click #2 "주소 찾기"', 'type "서울\\n"', 'click #3 "빨강"', "click 10 10"]


def _shop():
    return [_c("이름", 100, 100, kind="field"), _c("주소 찾기", 100, 200, kind="field"), _c("빨강", 100, 300, kind="checkbox"),
            _c("삭제", 100, 400), _c("다음", 100, 500)]


def _chain(tmp_path, monkeypatch, windows, reply, spoil=lambda screen, cmd: None, *, looks_the_same=False):
    """What of one reply is carried out if each click changes the whole screen, and what the model is told of the rest."""
    screen, shade = windows(*_shop()), [250]
    monkeypatch.setattr(runtime, "capture_windows_thumbnail", lambda _monitor=None: Image.new("L", (320, 180), shade[0]))

    def during(cmd):
        if cmd.verb == "click":
            shade[0] -= 0 if looks_the_same else 30
            screen.focus = next((c for c in screen.found if f'"{c.name}"' in cmd.raw), None)
        spoil(screen, cmd)

    done, llm = _run(tmp_path, ["\n".join(reply) + "\n", "noop\n"], during=during, post_action_settle_ms=1)
    replies = [m["content"] for m in llm.rt.memory.messages() if m["role"] == "assistant"]
    return [d[0] for d in done if d[0].split()[0] in ("click", "type", "press")], "\n".join([*replies, llm.prompts[1]])


def test_named_controls_are_pressed_one_after_the_other_although_the_screen_changes(tmp_path, monkeypatch, windows):
    def push_down(screen, cmd):
        screen.found = [replace(c, bounds=(c.bounds[0], c.bounds[1] + 10, *c.bounds[2:])) for c in screen.found]

    done, told = _chain(tmp_path, monkeypatch, windows, _CHAIN, lambda screen, cmd: (push_down(screen, cmd), _sliding(screen, cmd, 5)))
    assert done == _CHAIN[:-1]  # a place on the picture is not looked for again
    assert "`click 10 10` and the lines after it were NOT carried out: the screen has changed" in told


def _new_window(screen, cmd):
    screen.front = 2


def _new_window_late(screen, cmd):
    def now(control, **more):
        screen.front = 2
        return _Windows.now(screen, control)

    screen.now = now


def _ticked_already(screen, cmd):
    screen.found = [replace(c, state="checked" if c.kind == "checkbox" else "") for c in screen.found]


def _elsewhere(screen, cmd):
    screen.focus = screen.found[-1]


def _sliding(screen, cmd, steps=10**6):
    """What Windows tells is a little old: the control has just moved on."""
    left = iter(range(steps))

    def now(control, **more):
        here = _Windows.now(screen, control)
        if next(left, None) is not None:
            screen.found = [replace(c, bounds=(c.bounds[0], c.bounds[1] + 8, *c.bounds[2:])) for c in screen.found]
        return here

    screen.now = now


@pytest.mark.parametrize("reply, spoil", [
    (["click #1", "click #3"], _new_window),
    (["click #1", "click #3"], _new_window_late),
    (["click #1", "click #3"], _ticked_already),
    (["click #1", "click #3"], _sliding),
    (["click #1", 'type "a"'], _elsewhere),
    (["click #1", 'type "a\\n"'], None),  # sends it, for all that is known
    (["click #3", 'type "a"'], None),  # no field
    (["click #1", "press enter"], None),
    (["click #1", "click #4"], None),  # deletes
    (["click #5", "click #5"], None),  # the page after the next one
    (["click #1 right", 'type "a"'], None),  # into a menu
])
def test_what_has_to_be_seen_first_does_not_follow_a_change_of_the_screen(tmp_path, monkeypatch, windows, reply, spoil):
    done, told = _chain(tmp_path, monkeypatch, windows, [*reply, "press tab"], spoil or (lambda screen, cmd: None))
    assert len(done) == 1 and ("NOT carried out" in told or "nothing was clicked" in told)


def _date_form():
    """The date is half below the edge. Windows tells of its parts too, and the keyboard is always in one of these."""
    return [_c("City", 100, 100, 200, kind="field", id="city"), _c("Excel", 100, 300, 20, 20, kind="checkbox", id="excel"),
            _c("Python", 100, 340, 20, 20, kind="checkbox", id="python"), _c("year Start date", 110, 785, 40, 20, kind="spinner", id="year"),
            _c("month Start date", 155, 785, 20, 20, kind="spinner", id="month"), _c("Start date", 100, 780, 200, 30, kind="field", id="date"),
            _c("Start", 100, 500, id="start"), _c("Find a job", 100, 600, 200, kind="field", id="find")]


def _fill(tmp_path, monkeypatch, windows, reply, after, *, jumps_at, jump=-26, **agent):
    """What is carried out of `reply`, with what the executor got, if the page moves at the command `jumps_at`. `after`: raw command -> id with the keyboard."""
    screen, shade = windows(*_date_form()), [250]
    monkeypatch.setattr(runtime, "capture_windows_thumbnail", lambda _monitor=None: Image.new("L", (320, 180), shade[0]))

    def during(cmd):
        if cmd.raw == jumps_at:
            shade[0] -= 30
            screen.found = [replace(c, bounds=(c.bounds[0], c.bounds[1] + jump, *c.bounds[2:])) for c in screen.found]
        if callable(focus := after.get(cmd.raw, screen.focus)):
            focus(screen)
        else:
            screen.focus = next(c for c in screen.found if c.id == focus) if isinstance(focus, str) else focus

    done, llm = _run(tmp_path, ["\n".join(reply) + "\n", "noop\n"], during=during, **{"post_action_settle_ms": 1, **agent})
    return [d for d in done if d[0] != "noop"], llm.prompts[1] + "".join(m["content"] for m in llm.rt.memory.messages() if m["role"] == "assistant")


# What SkyBench's application form got on 2026-12-30: Tab brought the date into view, and the year after it was left out
_DATE = ["click 55 175", "press tab", 'type "2027"', "press right", 'type "05"', 'type "07"', "scroll 300 200 0 500"]
_DATE_KEYS = {"click 55 175": "python", "press tab": "year", "press right": "month"}


def test_a_date_is_typed_to_its_end_although_tab_has_moved_the_page(tmp_path, monkeypatch, windows):
    done, told = _fill(tmp_path, monkeypatch, windows, _DATE, _DATE_KEYS, jumps_at="press tab")
    assert [d[0] for d in done] == _DATE and "NOT carried out" not in told


def test_typing_goes_on_after_tab_into_what_windows_has_not_told_of(tmp_path, monkeypatch, windows):
    new = _c("Referral code", 100, 700, 200, kind="field", id="new")
    done, _told = _fill(tmp_path, monkeypatch, windows, _DATE[:3], {"press tab": new}, jumps_at="press tab")
    assert len(done) == 3
    # Not where a letter has brought it up, as a dialog may be, nor in another window
    done, told = _fill(tmp_path / "b", monkeypatch, windows, ["press c", 'type "Kim"'], {"press c": new}, jumps_at="press c")
    assert len(done) == 1 and "the screen has changed" in told
    done, _told = _fill(tmp_path / "c", monkeypatch, windows, _DATE[:3], {"press tab": replace(new, window=2)}, jumps_at="press tab")
    assert len(done) == 2
    # An app that is only busy is asked again
    def busy(screen):
        screen.slow, screen.focus = (1,), new

    done, _told = _fill(tmp_path / "e", monkeypatch, windows, _DATE[:3], {"press tab": busy}, jumps_at="press tab")
    assert len(done) == 3
    # Nor if the page has not scrolled: then it is in a dialog that has come up over it
    done, told = _fill(tmp_path / "d", monkeypatch, windows, _DATE[:3], {"press tab": new}, jumps_at="press tab", jump=0)
    assert len(done) == 2 and "the screen has changed" in told


@pytest.mark.parametrize("reply, after", [
    (["click 60 60", 'type "Osaka"'], {"click 60 60": _c("Search", kind="field", id="dialog")}),  # a dialog with a field of its own
    (['type "Osaka"', 'type "Kim"'], {'type "Osaka"': _c("Search", kind="field", id="dialog")}),
    (["press tab", 'type "Kim"'], {"press tab": "excel"}),  # no field
    (["press tab", "press enter"], {"press tab": "city"}),  # sends the form, for all that is known
    (["press tab", 'type "Osaka\\n"'], {"press tab": "city"}),
    (["press tab", 'type "Kim"'], {"press tab": None}),  # it does not tell
    (["click 390 10", 'type "Kim"'], {"click 390 10": "city"}),  # nothing is known there, so the keyboard may still be where it was
    (["hotkey ctrl+n", 'type "Kim"'], {"hotkey ctrl+n": "city"}),
    (["press ctrl+tab", 'type "Kim"'], {"press ctrl+tab": _c("Search", kind="field", id="other page")}),
    (["press tab", "press ctrl+w"], {"press tab": "city"}),
])
def test_keys_do_not_go_where_the_model_has_not_looked(tmp_path, monkeypatch, windows, reply, after):
    if reply[0][:5] == reply[1][:5] == "press":
        reply = [reply[0], 'type "a"', reply[1]]
    done, told = _fill(tmp_path, monkeypatch, windows, reply, after, jumps_at=reply[0])
    assert [d[0] for d in done] == reply[:-1] and "the screen has changed" in told


@pytest.mark.parametrize("drawn_late", [False, True])
def test_a_dialog_that_the_browser_tells_of_a_little_late_gets_no_keys(tmp_path, monkeypatch, windows, drawn_late):
    def late(screen):
        at, before = time.monotonic() + 0.05, screen.focus
        screen.focused = lambda **_: before if time.monotonic() < at else _c("Search", kind="field", id="dialog")
        if drawn_late:
            monkeypatch.setattr(runtime, "capture_windows_thumbnail",
                                lambda _monitor=None: Image.new("L", (320, 180), 250 if time.monotonic() < at else 220))

    done, told = _fill(tmp_path, monkeypatch, windows, ["click 60 60", 'type "Osaka"', 'type "Kim"'], {"click 60 60": "city", 'type "Osaka"': late},
                       jumps_at=None if drawn_late else 'type "Osaka"', post_action_settle_ms=250)
    assert len(done) == 2 and "the screen has changed" in told


def test_enter_still_searches_when_suggestions_have_come_up(tmp_path, monkeypatch, windows):
    reply = ["click 60 307", 'type "cook"', "press enter"]
    done, _told = _fill(tmp_path, monkeypatch, windows, reply, {"click 60 307": "find"}, jumps_at='type "cook"', jump=0)
    assert [d[0] for d in done] == reply


def test_a_place_on_the_screenshot_is_clicked_where_it_has_moved_to(tmp_path, monkeypatch, windows):
    reply = ["click 53 153", "press tab", "click 53 173", "click 65 395", 'type "2027"']
    done, told = _fill(tmp_path, monkeypatch, windows, reply, {"click 65 395": "year"}, jumps_at="press tab")
    assert [d[0] for d in done] == reply and "NOT carried out" not in told
    assert done[0][1] == {"x": 53, "y": 153} and done[2][1] == {"x": 53, "y": 160} and done[3][1] == {"x": 65, "y": 382}  # 26 pixels are 13 on the picture


@pytest.mark.parametrize("reply", [
    ["scroll 300 200 0 500", "click 60 60"],  # the place that it expects after that, for all that is known
    ["press pagedown", "click 60 60"],
    ["press enter", "click 60 60"],
    ["press f5", "click 60 60"],
    ['type "Osaka\\n"', "click 60 60"],
    ["click 60 257", "click 60 60"],  # "Start" may open a page that it knows from earlier
    ["click 390 10", "click 60 60"],
    ["click 53 153", "click 53 153"],  # twice the same
    ["click 53 153", "click 390 10"],  # nothing known there
])
def test_a_place_is_not_looked_for_after_more_than_filling_in(tmp_path, monkeypatch, windows, reply):
    done, told = _fill(tmp_path, monkeypatch, windows, reply, {}, jumps_at=reply[0])
    assert [d[0] for d in done] == reply[:1] and "the screen has changed" in told


def test_only_a_date_is_typed_on_when_no_list_has_come_in_time(tmp_path, monkeypatch, windows):
    for kind, number in (("field", 2), ("spinner", 3)):  # a dialog may begin with a field
        screen, shade = windows(*_date_form()), [250]
        lists = iter([_date_form()])
        monkeypatch.setattr(runtime, "read_controls", lambda *_: next(lists, None))
        monkeypatch.setattr(runtime, "capture_windows_thumbnail", lambda _monitor=None: Image.new("L", (320, 180), shade[0]))

        def during(cmd):
            if cmd.raw == 'type "2027"':
                _darker(screen, shade)
                screen.focus = _c("Search", kind=kind, id="new")

        done, _llm = _run(tmp_path / kind, ["click 390 10\n", 'type "2027"\ntype "05"\n', "noop\n"], during=during, post_action_settle_ms=1)
        assert len([d for d in done if d[0] != "noop"]) == number


def test_a_place_is_not_looked_for_in_a_list_that_is_older_than_the_picture(tmp_path, monkeypatch, windows):
    """What a live frame shows may have moved since the controls were read."""
    screen, shade, tasks = windows(*_date_form()), [250], []
    monkeypatch.setattr(runtime, "capture_windows_thumbnail", lambda _monitor=None: Image.new("L", (320, 180), shade[0]))

    def during(cmd):
        if cmd.raw == "press tab":
            _darker(screen, shade)
        elif live and cmd.raw == "click 390 10":
            newer = io.BytesIO()
            Image.new("RGB", (800, 500), "navy").save(newer, "JPEG")
            tasks[0]._live_stream_frames.append(ScreenFrame(newer.getvalue(), 800, 500, seq=0, ts=time.time() + 5, bounds=(0, 0, 1599, 999)))

    for live, number in ((False, 4), (True, 3)):
        tasks.clear()
        done, _llm = _run(tmp_path / str(live), ["click 390 10\n", "click 53 153\npress tab\nclick 53 173\n", "noop\n"], during=during,
                          request=lambda rt: (tasks.append(rt), rt.submit_text("fill it in", wait=True))[1], post_action_settle_ms=1)
        assert len([d for d in done if d[0] != "noop"]) == number


_BUSY = ["click #1", 'type "Kim"', "click #3", 'type "a"']


def _busy(tmp_path, monkeypatch, windows, *, answers, reply=_BUSY, spoil=lambda screen, shade: None):
    """A browser that does not say where the control of the third command is. `answers`: whether it does when it is asked once more."""
    screen, shade = windows(_c("First name", 100, 100, 200, kind="field"), _c("Email", 100, 200, 200, kind="field"),
                            _c("Job title", 100, 300, 200, kind="field"), _c("Delete", 100, 400)), [250]
    monkeypatch.setattr(runtime, "capture_windows_thumbnail", lambda _monitor=None: Image.new("L", (320, 180), shade[0]))

    def during(cmd):
        if cmd.raw == 'type "Kim"':
            screen.slow = (1,)
            screen.now = lambda control, **_: None if screen.slow else _Windows.now(screen, control)
            if not answers:
                screen.settle = lambda _budget_s: None
            spoil(screen, shade)

    done, llm = _run(tmp_path, ["\n".join(reply) + "\n", "noop\n"], during=during, post_action_settle_ms=1)
    return [d for d in done if d[0] != "noop"], llm.prompts[1]


@pytest.mark.parametrize("answers", [True, False], ids=["asked once more", "where it was"])
def test_an_app_that_is_busy_for_a_moment_does_not_end_the_reply(tmp_path, monkeypatch, windows, answers):
    done, told = _busy(tmp_path, monkeypatch, windows, answers=answers)
    assert [d[0].split(' "')[0] for d in done] == ["click #1", "type", "click #3", "type"] and "nothing was clicked" not in told
    assert done[2][1] == {"x": 100, "y": 158}


def _darker(screen, shade):
    shade[0] -= 30


@pytest.mark.parametrize("reply, spoil", [
    (_BUSY, _darker),  # it may be somewhere else
    ([*_BUSY[:2], "click #4"], lambda screen, shade: None),  # deletes
    (_BUSY, lambda screen, shade: setattr(screen, "front", 2)),
], ids=["changed", "deletes", "another window"])
def test_a_control_of_a_busy_app_is_not_clicked_blindly(tmp_path, monkeypatch, windows, reply, spoil):
    done, told = _busy(tmp_path, monkeypatch, windows, answers=False, reply=reply, spoil=spoil)
    assert len(done) == 2 and "its app does not answer" in told


def test_an_old_place_is_not_clicked_when_an_app_is_busy(tmp_path, windows):
    """The last screenshot came without a list, so nobody knows whether it is still there."""
    screen = windows(_c("Email", 100, 200, 200, kind="field"))

    def during(cmd):
        screen.slow, screen.now, screen.settle = (1,), lambda *_, **__: None, lambda _budget_s: None

    done, llm = _run(tmp_path, ["click 390 10\n", "click #1\n", "noop\n"], during=during)
    assert [d[0] for d in done if d[0] != "noop"] == ["click 390 10"] and "its app does not answer" in llm.prompts[2]


def test_what_the_command_before_has_ticked_is_not_unticked(tmp_path, monkeypatch, windows):
    done, told = _chain(tmp_path, monkeypatch, windows, ["click #1", "click #3"], _ticked_already, looks_the_same=True)
    assert len(done) == 1 and "nothing was clicked: it is checked now" in told
    done, _told = _chain(tmp_path / "b", monkeypatch, windows, ["click #1", "click #3", "click #4"], looks_the_same=True)
    assert len(done) == 3  # as before


@pytest.mark.parametrize("click", ["click #1 button Save as", "click #1 and wait", "click 1"])
def test_a_number_that_cannot_be_read_is_no_reason_to_type_somewhere_else(tmp_path, windows, click):
    windows(_c("메모"))
    done, llm = _run(tmp_path, [f'{click}\ntype "cats"\npress enter\n', "noop\n"])
    assert not [d for d in done if d[0].split()[0] in ("click", "type", "press")]
    assert f"{click} -> ERR(nothing was clicked" in llm.prompts[1]


def test_who_is_not_told_the_controls(tmp_path, windows):
    screen = windows(_c("보내기"))
    for off in ({"read_controls": False}, {"dry_run": True}, {"device_target": "linux"}):
        _done, llm = _run(tmp_path / str(off)[2:6], ["click 10 10\n"], **off)
        assert not screen.asked and "[controls" not in "".join(llm.prompts)
    watch = ScreenFrame(_total_steps_jpeg(), 800, 500, seq=1)
    _run(tmp_path / "watch", ["noop\n"], request=lambda rt: rt.submit_screen_watch(watch, change_ratio=0.3, wait=True))
    assert not screen.asked  # many times an hour, and it only looks
    helper = _Helper(rt := SkyDiveRuntime(AppConfig(context=ContextConfig(runs_dir=str(tmp_path)))), AgentTeam(_Screen(), _NoWeb(), rt, None), "h", None)
    assert not helper._reads_controls and "click #12" not in helper.memory.system_prompt and "click #12" in build_system_prompt("windows")


def test_a_window_that_does_not_answer_is_not_asked_all_the_time(tmp_path, windows):
    screen = windows(slow=(1,))
    done, _llm = _run(tmp_path, [f"click {n}0 10\n" for n in range(1, 7)])
    assert len(done) == 6 and screen.asked == [1, 1]
    # One slow page now and then is no reason to give up on a browser, which has one window for all its pages
    screen, asked = windows(_c("보내기", 600)), []
    tell = screen.read
    screen.read = lambda window, **more: asked.append(window) or (None if len(asked) % 2 else tell(window))
    _run(tmp_path / "now and then", [f"click {n}0 10\n" for n in range(1, 9)])
    assert len(asked) >= 8


def test_half_a_sentence_presses_nothing_that_cannot_be_undone(tmp_path, windows):
    windows(_c("보내기", 600), _c("메뉴", 100))
    half = lambda rt: rt._run_goal("그거 눌러", source="voice_partial", early_partial=True)  # noqa: E731
    assert not _run(tmp_path / "a", ["click #1\n"], request=half)[0]
    assert _run(tmp_path / "b", ["click #2\n"], request=half)[0] == [('click #2 "메뉴"', {"x": 70, "y": 108})]


def test_each_of_several_tasks_presses_only_what_is_in_its_own_window(windows):
    desk = _Users()
    room = UsersRoom(desk, "pixel")
    room.leads = {"default", "b"}
    first, second = desk.new("first"), desk.new("second")  # in front of it, over all of it
    room._owner = {first: "default", second: "b"}
    crew = TaskCrew(None, default := Lead("default", None), room)
    other = Lead("b", None)
    assert (crew.window_of(default), crew.window_of(other)) == (first, second)
    assert crew.owns(default, first) and not crew.owns(default, second) and crew.owns(other, second)

    button, theirs = _c("보내기", window=first), _c("삭제", window=second)
    windows(theirs, button)
    here = find(button, lambda window: crew.owns(default, window))
    assert here is button and "something else" in find(button, lambda window: True)
    shown = ScreenFrame(b"", *SIZE, ts=time.time() + 1, bounds=(0, 0, *SIZE))
    x, y = in_picture(here, shown, "pixel")
    clicked = []

    async def do(cmd, frame):
        clicked.append(desk.at(cmd.args["x"], cmd.args["y"]))
        return ActionResult(cmd)

    assert asyncio.run(room.use("default", ActionCommand("click", {"x": x, "y": y}, ""), shown, do)).ok and clicked == [first]
    room.leads = {"default"}
    assert crew.window_of(default) == 1 and crew.owns(default, second)  # alone, it is the window in front, whosever it is


_LIBRARY = {  # what comes up after a click, page by page
    "Shelves": [_c("Shelves", 0, 0), _c("Got it", 300, 400)],
    "Got it": [_c("Shelves", 0, 0), _c("Older books", 100, 600), _c("Delete list", 300, 600), _c("Close", 500, 600)],
    "Older books": [_c("Shelves", 0, 0), _c("Lend", 200, 300), _c("Lend", 200, 400), _c("Front desk", 500, 300, kind="link")],
    "Front desk": [_c("Card number", 100, 100, 200, kind="field"), _c("Reader", 100, 200, 200, kind="field"),
                   _c("Title", 100, 300, 200, kind="field"), _c("Reserve", 100, 400)],
}


def _go_ahead(tmp_path, monkeypatch, windows, reply, *, pages=_LIBRARY, takes=0.02, looks_the_same=False, also=lambda screen, cmd: None, **agent):
    """What of one reply is carried out if every page `takes` a while to come up, and what the model is told of the rest."""
    screen, shade, due = windows(_c("Shelves", 0, 0)), [250], []
    monkeypatch.setattr(runtime, "capture_windows_thumbnail", lambda _monitor=None: Image.new("L", (320, 180), shade[0]))
    monkeypatch.setattr(runtime, "_COMES_UP_S", 0.3)
    tell = screen.read

    def read(window=None, **more):
        while due and time.monotonic() >= due[0][0]:
            screen.found = due.pop(0)[1]
        return tell(window, **more)

    screen.read = read
    fields = ["Card number", "Reader", "Title"]

    def during(cmd):
        name = next((n for n in [*pages, *fields] if f'"{n}"' in cmd.raw), None)
        if name in pages:
            shade[0] -= 0 if looks_the_same else 30
            due.append((time.monotonic() + takes, pages[name]))
        at = fields.index(screen.focus.name) if screen.focus else None
        to = fields.index(name) if name in fields else at + (-1 if "shift" in cmd.raw else 1) if at is not None and "tab" in cmd.raw else at
        screen.focus = None if to is None or name in pages else next((c for c in screen.found if c.name == [*fields, "Reserve"][to]), None)
        also(screen, cmd)

    done, llm = _run(tmp_path, ["\n".join(reply) + "\n", "noop\n"], during=during, **{"post_action_settle_ms": 1, **agent})
    replies = [m["content"] for m in llm.rt.memory.messages() if m["role"] == "assistant"]
    return [d for d in done if d[0] != "noop"], "\n".join([*replies, llm.prompts[1]])


_AHEAD = ["click #1", 'click "Got it"', "wait 50", 'click "older books"', 'click "Front desk"']
_FORM_AHEAD = [*_AHEAD, 'click "Reader"', "hotkey shift+tab", 'type "77"', "press tab", 'type "Kim"', "press tab", 'type "Atlas"']


@pytest.mark.parametrize("mode", ["fast", "deep"])
@pytest.mark.parametrize("looks_the_same", [False, True])
def test_a_reply_goes_ahead_to_what_it_knows_by_name(tmp_path, monkeypatch, windows, mode, looks_the_same):
    done, told = _go_ahead(tmp_path, monkeypatch, windows, _FORM_AHEAD, mode=mode, looks_the_same=looks_the_same)
    assert [d[0] for d in done] == ['click #1 "Shelves"', 'click "Got it"', 'click "Older books"', 'click "Front desk"', 'click "Reader"', *_FORM_AHEAD[6:]]
    assert "NOT carried out" not in told and done[1][1] == {"x": 170, "y": 208}  # where it is, on a picture of half the size


@pytest.mark.parametrize("line, why", [
    ('click "Newest books"', "no control of that name has come up within 0.3 s"),
    ('click "Lend"', "2 controls have that name now"),
    ('click "Older books"', "what the click before it did has not been seen yet"),  # twice "Next"
    ("click 100 100", "the screen has changed"),
    ("double_click 100 100", "the screen has changed"),
    ("drag 100 100 200 200", "the screen has changed"),
    ("press enter", "the screen has changed"),
    ("hotkey alt+f4", "the screen has changed"),
    ('type "Kim"', "the screen has changed"),  # nothing there has the keyboard
])
@pytest.mark.parametrize("looks_the_same", [False, True])
def test_a_reply_that_goes_ahead_stops_where_it_is_not_clear(tmp_path, monkeypatch, windows, line, why, looks_the_same):
    done, told = _go_ahead(tmp_path, monkeypatch, windows, [*_AHEAD[:4], line, 'click "Front desk"', 'say "Done."'], looks_the_same=looks_the_same)
    assert len(done) == 3 and f"# `{line}` and the lines after it were NOT carried out: {why}" in told


def test_a_page_that_nobody_expected_is_looked_at_soon(tmp_path, monkeypatch, windows):
    monkeypatch.setattr(runtime, "_SOMETHING_ELSE_S", 0.05)
    done, told = _go_ahead(tmp_path / "a", monkeypatch, windows, ["click #1", 'click "Older books"'])
    assert len(done) == 1 and "something else has come up, with no control of that name" in told
    done, told = _go_ahead(tmp_path / "b", monkeypatch, windows, ["click #1", 'click "Got it"'], takes=0.15)  # nothing at all has come up yet
    assert len(done) == 2


@pytest.mark.parametrize("name", ["Delete list", "Close"])
def test_what_is_hard_to_undo_is_not_clicked_before_it_was_seen(tmp_path, monkeypatch, windows, name):
    done, told = _go_ahead(tmp_path, monkeypatch, windows, [*_AHEAD[:2], f'click "{name}"', 'click "Older books"'])
    assert len(done) == 2 and "it may send, pay, delete, confirm, save or close something" in told


@pytest.mark.parametrize("name", ["OK", "Yes, empty it", "Confirm", "Continue", "Save", "I agree", "Checkout", "Book now", "Reserve", "Cancel booking",
                                  "확인", "예", "예약하기", "변경 사항 저장", "회원 탈퇴", "确定", "保存"])
def test_a_question_that_was_not_seen_is_not_answered(tmp_path, monkeypatch, windows, name):
    done, told = _go_ahead(tmp_path, monkeypatch, windows, ["click #1", f'click "{name}"'], pages={"Shelves": [_c(name, 300, 400)]})
    assert len(done) == 1 and "it may send, pay, delete, confirm, save or close something" in told


@pytest.mark.parametrize("name", ["Next", "Dismiss", "Got it", "Booking", "Books", "Settings", "Saved items", "Cancel", "Orders", "다음", "설정", "저장소", "下一步"])
def test_what_only_leads_on_is_no_answer(name):
    assert not risky.agrees(name)


def test_nothing_is_clicked_ahead_after_what_is_hard_to_undo(tmp_path, monkeypatch, windows):
    done, told = _go_ahead(tmp_path, monkeypatch, lambda _shelves: windows(_c("Delete list", 0, 0)), ["click #1", 'click "Shelves"'],
                           pages={"Delete list": [_c("Shelves", 300, 400)]})
    assert len(done) == 1 and "see first what the click before it did" in told


@pytest.mark.parametrize("last", ["press enter", 'type "\\n"', "press space", 'type "Atlas\\n"'])
def test_a_form_that_was_not_seen_is_not_sent(tmp_path, monkeypatch, windows, last):
    """Two keys in a row are otherwise a game, and always carried out."""
    done, told = _go_ahead(tmp_path, monkeypatch, windows, [*_FORM_AHEAD[:-1], last])
    assert len(done) == len(_FORM_AHEAD) - 2 and f"# `{last}` and the lines after it were NOT carried out" in told


def test_a_control_is_not_the_only_one_while_more_of_them_are_on_the_way(tmp_path, monkeypatch, windows):
    first, both = [_c("Lend", 200, 300)], [_c("Lend", 200, 300), _c("Lend", 200, 400)]
    screen_reads = []

    def grow(screen, cmd):
        tell = screen.read
        screen.read = lambda window=None, **more: (tell(window, **more), screen_reads.append(1), first if len(screen_reads) == 1 else both)[2]

    done, told = _go_ahead(tmp_path, monkeypatch, windows, ["click #1", 'click "Lend"'], also=grow)
    assert len(done) == 1 and "2 controls have that name now" in told


def test_a_reply_does_not_go_ahead_into_another_window_or_after_a_stop(tmp_path, monkeypatch, windows):
    done, told = _go_ahead(tmp_path / "a", monkeypatch, windows, _AHEAD, also=lambda screen, cmd: setattr(screen, "front", 2))
    assert len(done) == 1 and "another window has come up" in told

    async def stopped():
        rt = SkyDiveRuntime(AppConfig(context=ContextConfig(runs_dir=str(tmp_path / "b"))))
        rt._listed = 1
        rt._cancel_event.set()
        began = time.monotonic()
        assert isinstance(await rt._comes_up("Never", None), str) and time.monotonic() - began < 1
        await rt.aclose()

    windows(_c("Shelves"))
    asyncio.run(stopped())


_NEXT, _THERE = _c("Next", 300, 400), (75, 100, 95, 107)  # where it is on a picture of a quarter of the size


def _picture(*boxes):
    shown = Image.new("L", (400, 250), 200)
    for box in boxes:
        shown.paste(0, box)
    return shown


@pytest.mark.parametrize("then, now, fresh, seconds", [
    (_picture(_THERE), _picture(_THERE), True, None),
    (_picture(_THERE), _picture(_THERE), False, "_WATCHED_S"),  # the page may stand still, and change only after the next click
    (_picture(_THERE), _picture((75, 104, 95, 111)), True, "_REST_S"),
    (_picture(_THERE), _picture(_THERE, (150, 20, 180, 50)), True, "_WATCHED_S"),  # a video beside it, or a dialog on its way
    (None, _picture(_THERE), True, "_WATCHED_S"),
    (_picture(_THERE), None, True, "_WATCHED_S"),
])
def test_only_what_has_come_up_on_a_screen_at_rest_is_clicked_at_once(then, now, fresh, seconds):
    for shared in (True, False):
        rt = SimpleNamespace(looks_at=(-1600, 0, 1600, 1000), shares_screen=lambda shared=shared: shared)  # the monitor on the left
        rt._moves = functools.partial(SkyDiveRuntime._moves, rt)
        assert SkyDiveRuntime._to_watch(rt, replace(_NEXT, bounds=(-1300, 400, 80, 30)), then, now, fresh) == (
            runtime._WATCHED_S if shared else getattr(runtime, seconds) if seconds else 0)
    huge = replace(_NEXT, bounds=(-45000, -45000, 90000, 90000))  # more than Pillow cuts out
    assert SkyDiveRuntime._to_watch(rt, huge, then, now, fresh) == runtime._WATCHED_S


@pytest.mark.parametrize("glides", [0, 9])
def test_a_reply_is_quick_on_a_page_at_rest_and_waits_while_it_glides(tmp_path, monkeypatch, windows, glides):
    monkeypatch.setattr(runtime, "_WATCHED_S", 9)  # so that only the picture can end the wait
    monkeypatch.setattr(runtime, "_REST_S", 9)
    screen, left, looked, clicked = windows(_c("Shelves", 0, 0)), [], [], []
    tell = screen.now
    screen.now = lambda control, **more: looked.append(control.name) or tell(control, **more)

    def look(_monitor=None):
        off = 3 * left.pop() if left else 0
        return _picture((75, 100 + off, 95, 107 + off))

    def during(cmd):
        clicked.append((cmd.raw, len(left)))
        screen.found = [replace(_NEXT, id="last", name="Last") if "Next" in cmd.raw else _NEXT]
        if "click" in cmd.raw and "Last" not in cmd.raw:
            left.extend(range(glides))

    monkeypatch.setattr(runtime, "capture_windows_thumbnail", look)
    _run(tmp_path, ['click #1\nclick "Next"\nclick "Last"\n', "noop\n"], post_action_settle_ms=1, during=during)
    assert clicked[:3] == [('click #1 "Shelves"', 0), ('click "Next"', 0), ('click "Last"', 0)]
    assert glides or looked.count("Next") == looked.count("Last") == 1


def test_one_slow_look_is_not_enough(monkeypatch):
    """On a large page a look takes long, and the first answer is the most likely to be out of date."""
    moved, told = replace(_NEXT, bounds=(300, 700, 80, 30)), [_NEXT]
    monkeypatch.setattr(runtime, "_WATCHED_S", 0.05)

    def slow(_control, _is_own):
        time.sleep(0.1)
        return told.pop() if told else moved

    async def glance():
        return None

    monkeypatch.setattr(runtime, "find", slow)
    rt = SimpleNamespace(_glanced=None, _glance=glance, is_own=None, own_window=lambda: 1, _listed=1, _to_watch=lambda *_: runtime._WATCHED_S)
    assert asyncio.run(SkyDiveRuntime._find_at_rest(rt, _NEXT, False)) is moved


_SHELVES, _TRUE = _c("Shelves", 0, 0), _c("True", 100, 400)


@pytest.mark.parametrize("reply, listed, shifts", [
    ('click #1\nclick "True"', [_SHELVES], 0),
    ('click #1\nclick "True"', [_SHELVES], 5),  # what has moved it is something that came late, and not the next page
    ("click #1\nclick #2", [_SHELVES, _TRUE], 0),
    ("click #1", [_TRUE], 0),  # the rest of its page has come up after the controls were read
])
def test_a_name_that_was_there_before_is_not_clicked_on_the_page_that_is_about_to_go(tmp_path, monkeypatch, windows, reply, listed, shifts):
    """Every page of a quiz has a "True" and a "Next"."""
    monkeypatch.setattr(runtime, "_WATCHED_S", 0.5)
    screen, due, clicked = windows(*listed), [], []
    tell = screen.now

    def now(control, **more):
        if due and time.monotonic() > due[0]:
            screen.found = [replace(c, bounds=(c.bounds[0], 700, *c.bounds[2:])) for c in screen.found]
            due.clear()
        return tell(control, **more)

    def during(cmd):
        if "click" in cmd.raw:
            clicked.append(screen.found[-1].bounds[1])
        if "Shelves" in cmd.raw:
            screen.found = [_TRUE, _NEXT]
        elif "True" in cmd.raw:
            due.append(time.monotonic() + 0.1)
            screen.found = [_TRUE, replace(_NEXT, bounds=(300, 400 + shifts, *_NEXT.bounds[2:]))]

    screen.now = now
    monkeypatch.setattr(runtime, "capture_windows_thumbnail", lambda _monitor=None: _picture(_THERE))
    _run(tmp_path, [f'{reply}\nclick "Next"\n', "noop\n"], post_action_settle_ms=1, during=during)
    assert clicked[-1] == 700


def test_what_is_greyed_out_for_a_moment_is_looked_at_again(tmp_path, monkeypatch, windows):
    monkeypatch.setattr(runtime, "_WATCHED_S", 2)
    screen, grey = windows(_c("Shelves", 0, 0)), [1, 2, 3]
    tell = screen.now
    screen.now = lambda control, **more: replace(tell(control, **more), enabled=not (control.name == "Next" and grey and grey.pop()))
    monkeypatch.setattr(runtime, "capture_windows_thumbnail", lambda _monitor=None: _picture(_THERE))

    def during(cmd):
        screen.found = [_NEXT]

    done, _llm = _run(tmp_path, ['click #1\nclick "Next"\n', "noop\n"], post_action_settle_ms=1, during=during)
    assert [d[0] for d in done][:2] == ['click #1 "Shelves"', 'click "Next"']


_FORM_PAGE = [_c("News", 100, 100, id="news", kind="checkbox"), _c("City", 200, 100, id="city", kind="field"), _c("Red", 100, 200, id="red", kind="radio"),
              _c("Age", 300, 200, id="age", kind="spinner"), _c("Country", 100, 300, id="country", kind="combobox"), _c("Go on", 200, 300, id="go"),
              _c("Delete my account", 400, 300, id="delete", kind="checkbox")]
_MARK, _MANY = (300, 200, 306, 206), (0, 20, 400, 60)  # elsewhere on the page: a number that has changed, and a dialog


def _becomes(screen, control, **changed):
    new = replace(control, **changed)
    screen.found = [new if c.id == control.id else c for c in screen.found]
    screen.focus = new if screen.focus and screen.focus.id == control.id else screen.focus


def _fill_in(tmp_path, monkeypatch, windows, reply, then=lambda screen, cmd: None, *, more=(), answers=("click", "type"), page=_FORM_PAGE):
    """What is carried out of a reply, and of `more` after it, on a page that `answers` by showing it, and what had to wait as it does after a button."""
    screen, marks, waited = windows(*page), [], []
    closely, begin, shown = SkyDiveRuntime._breaks_off, SkyDiveRuntime._at_click, threading.Event()
    monkeypatch.setattr(SkyDiveRuntime, "_breaks_off", lambda rt, last, cmd, *more: waited.append(cmd.raw) or closely(rt, last, cmd, *more))

    def at_click(rt, looked=None):  # the picture beside it is there before the page answers
        (shown.set if looked else shown.clear)()
        return begin(rt, looked)

    def look(_monitor=None):
        picture = _picture(*marks)
        shown.set()
        return picture

    monkeypatch.setattr(SkyDiveRuntime, "_at_click", at_click)
    monkeypatch.setattr(runtime, "capture_windows_thumbnail", look)

    def during(cmd):
        if cmd.verb == "click":
            shown.wait(1)
            screen.focus = screen.at(2 * cmd.args["x"], 2 * cmd.args["y"])
        if cmd.verb == "type" in answers and screen.focus:
            _becomes(screen, screen.focus, value=screen.focus.value + str(cmd.args["text"]))
        if cmd.raw == "press tab":
            ways = [c for c in screen.found if c.kind in ("field", "spinner", "combobox")]
            screen.focus = ways[(ways.index(screen.focus) + 1) % len(ways)]
        if cmd.verb in answers:
            marks.append((300 + 6 * len(marks), 200, 303 + 6 * len(marks), 203))
        return then(screen, cmd)

    done, llm = _run(tmp_path, [*("\n".join(lines) + "\n" for lines in (reply, *more)), "noop\n"], during=during, post_action_settle_ms=100)
    return [d for d in done if d[0] != "noop"], waited, llm


@pytest.mark.parametrize("reply", [
    ["click #1", 'type "Osaka"', "click #4", 'type "7"', "click #3", "click #2", "click #1"],
    ['click "City"', 'type "Osaka"', 'click "Age"', 'type "7"', 'click "News"', 'click "Red"'],
    ["click 120 57", 'type "Osaka"', "click 170 107", 'type "7"', "click 70 57", "click 70 107"],
])
def test_a_form_is_filled_in_without_waiting(tmp_path, monkeypatch, windows, reply):
    done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, reply)
    assert len(done) == len(reply) and not waited


@pytest.mark.parametrize("reply", [
    ['click "Go on"', 'click "City"'],
    ['click "News"', 'click "Go on"'],
    ['click "Go on"', 'type "Osaka"'],
    ['click "Country"', 'click "City"'],  # its list lies over what is below it
    ['click "News"', 'click "News"'],
    ['click "News"', 'type "Osaka"'],
    ['click "News" right', 'click "City"'],
    ['click "News"', 'click "City" right'],
    ["click 275 300", 'click "City"'],  # nobody knows what is there
    ['click "City"', 'type "Osaka\\n"'],  # Enter sends the form
    ['click "City"', "press enter"],
    ['click "News"', 'click "Delete my account"'],
])
def test_only_what_fills_in_a_form_is_done_without_waiting(tmp_path, monkeypatch, windows, reply):
    done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, reply)
    assert len(done) == 2 and waited == reply[1:]


@pytest.mark.parametrize("reply", [
    ['click "City"', 'type "Osaka"', "press tab", 'type "7"', "press tab", 'type "Ja"'],
    ['click "City"', 'type "(02) 12"', 'type "34"', 'click "News"'],
    ['click "City"', "hotkey ctrl+a", 'type "Kobe"', "press right", 'type "!"'],
    ['click "News"', 'click "Country"', 'type "Japan"'],
])
def test_keys_go_on_as_soon_as_the_page_has_taken_those_before(tmp_path, monkeypatch, windows, reply):
    done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, reply)
    assert len(done) == len(reply) and not waited


def _dialog(screen, cmd):
    screen.focus = _c("Search", 300, 300, id="dialog", kind="field")


@pytest.mark.parametrize("reply, then", [
    (['type "Osaka"', 'type "Kobe"'], lambda screen, _: _becomes(screen, screen.focus, value="")),  # it has not come yet
    (['type "Osaka"', 'type "Kobe"'], lambda screen, _: _becomes(screen, screen.focus, value="*")),
    (['type "Osaka"', "press tab"], lambda screen, _: setattr(screen, "focus", None)),
    (['type "Osaka"', 'type "Kobe"'], lambda screen, _: setattr(screen, "focus", screen.found[3])),  # the page has sent it on
    (['type "Osaka"', 'type "Kobe"'], _dialog),
    (["press tab", 'type "7"'], _dialog),
    (["press tab", 'type "7"'], lambda screen, _: setattr(screen, "focus", screen.found[1])),  # the field has kept the Tab
    (["press tab", 'type "7"'], lambda screen, _: setattr(screen, "focus", screen.found[5])),  # on to a button
])
def test_keys_wait_as_ever_if_nothing_tells_that_the_page_has_taken_those_before(tmp_path, monkeypatch, windows, reply, then):
    _done, waited, _llm = _fill_in(
        tmp_path, monkeypatch, windows, ['click "City"', *reply], lambda screen, cmd: then(screen, cmd) if cmd.raw == reply[0] else None)
    assert waited == [reply[1]]


def test_a_dialog_that_takes_the_keyboard_right_after_the_text_gets_no_keys(tmp_path, monkeypatch, windows):
    """The text is told a moment before it."""
    def then(screen, cmd):
        if cmd.raw == 'type "Osaka"':
            answers = itertools.chain([screen.focus], itertools.repeat(_c("Search", 300, 300, id="dialog", kind="field")))
            screen.focused = lambda **_: next(answers)

    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "City"', 'type "Osaka"', 'type "Kobe"'], then)
    assert waited == ['type "Kobe"']


def test_a_text_that_was_there_already_does_not_tell_that_it_has_come(tmp_path, monkeypatch, windows):
    page = [replace(c, value="Osaka") if c.id == "city" else c for c in _FORM_PAGE]
    _done, waited, _llm = _fill_in(
        tmp_path, monkeypatch, windows, ['click "City"', 'type "Osaka"', "press tab"], page=page,
        then=lambda screen, cmd: _becomes(screen, screen.focus, value="Osaka") if cmd.verb == "type" else None)
    assert waited == ["press tab"]


def test_an_arrow_in_a_date_has_to_move_on_first(tmp_path, monkeypatch, windows):
    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "Age"', 'type "7"', "press right", 'type "8"'])
    assert waited == ['type "8"']


def test_keys_wait_as_ever_on_a_screen_that_other_tasks_use(tmp_path, monkeypatch, windows):
    begin = SkyDiveRuntime.__init__
    monkeypatch.setattr(SkyDiveRuntime, "__init__", lambda rt, *a, **k: (begin(rt, *a, **k), setattr(rt, "shares_screen", lambda: True))[0])
    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "City"', 'type "Osaka"', 'click "News"'])
    assert waited == ['type "Osaka"', 'click "News"']


def test_after_two_tabs_nobody_knows_whether_both_have_been_taken(tmp_path, monkeypatch, windows):
    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "City"', "press tab", "press tab", 'type "Ja"'])
    assert waited == ["press tab", 'type "Ja"']


def test_a_date_is_typed_part_by_part_at_once(tmp_path, monkeypatch, windows):
    parts = [_c(name, 105 + 50 * n, 102, 40, 20, kind="spinner", id=name) for n, name in enumerate(("year", "month", "day"))]
    goes_to = {'click "Start"': 0, "press right": 1, 'type "05"': 2}
    reply = ['click "Start"', 'type "2027"', "press right", 'type "05"', 'type "07"']
    done, waited, _llm = _fill_in(
        tmp_path, monkeypatch, windows, reply, lambda screen, cmd: cmd.raw.split(" #")[0] in goes_to and setattr(
            screen, "focus", screen.found[goes_to[cmd.raw]]) if cmd.verb != "click" else setattr(screen, "focus", screen.found[0]),
        page=[*parts, _c("Start", 100, 100, 200, kind="field", id="date")])
    assert len(done) == 5 and not waited


_COUNTRIES = [_c(name, 100, 330 + 30 * n, 80, 30, id=name, kind="listitem") for n, name in enumerate(("Japan", "Korea"))]
_LIST = (25, 83, 45, 98)  # where it shows
_LONG_FORM = [*_FORM_PAGE, _c("Terms", 100, 340, id="terms", kind="checkbox")]


def _unfold(screen, options, told):
    _becomes(screen, next(c for c in screen.found if c.id == "country"), state="expanded")
    screen.found = [*options, *screen.found] if told else [*screen.found, *options]


def _fold(screen):
    screen.found = [c for c in screen.found if c.kind != "listitem"]
    _becomes(screen, next(c for c in screen.found if c.id == "country"), state="", value="Korea")


def _pick(tmp_path, monkeypatch, windows, reply, options=_COUNTRIES, late=0.0, opens='"Country"', closes=True, told=True):
    """`_fill_in` with a combobox that unfolds its list over the field below it. `told`: that it lies there."""
    timers = []

    def then(screen, cmd):
        def unfold():
            _unfold(screen, options, told)
            shows.append(_LIST)

        if cmd.raw.endswith(opens):
            timers.append(threading.Timer(late, unfold))
            timers[0].start() if late else unfold()
        elif cmd.raw.endswith('"Korea"') and closes:
            _fold(screen)
            shows.clear()

    shows, still = [], _picture
    monkeypatch.setattr(sys.modules[__name__], "_picture", lambda *boxes: still(*boxes, *shows))
    done, waited, llm = _fill_in(tmp_path, monkeypatch, windows, reply, then, page=_LONG_FORM)
    return done, waited, llm.prompts[1]


@pytest.mark.parametrize("late", [0, 0.1])
@pytest.mark.parametrize("reply, opens", [
    (['click "News"', 'click "Country"', 'click "Korea"', 'click "Terms"', 'click "City"', 'type "Osaka"'], '"Country"'),
    (['click "Country"', 'type "Ko"', 'click "Korea"', 'click "Terms"'], '"Ko"'),
])
def test_a_country_is_picked_from_its_list_as_soon_as_it_is_there(tmp_path, monkeypatch, windows, reply, opens, late):
    monkeypatch.setattr(SkyDiveRuntime, "_comes_up", None)  # which looks at least twice
    done, waited, _told = _pick(tmp_path, monkeypatch, windows, reply, opens=opens, late=late)
    assert [d[0].split(" ", 2)[-1] for d in done] == [line.split(" ", 1)[1] for line in reply] and not waited
    assert next(d[1] for d in done if "Korea" in d[0]) == {"x": 70, "y": 188}


@pytest.mark.parametrize("options", [
    [_COUNTRIES[0]],  # it never comes
    [*_COUNTRIES, replace(_COUNTRIES[1], id="another", bounds=(100, 420, 80, 30))],
    [replace(_COUNTRIES[1], kind="button")],
])
def test_what_is_no_single_option_is_looked_at_as_ever(tmp_path, monkeypatch, windows, options):
    monkeypatch.setattr(runtime, "_COMES_UP_S", 0.3)
    _done, waited, _told = _pick(tmp_path, monkeypatch, windows, ['click "Country"', 'click "Korea"'], options)
    assert waited == ['click "Korea"']


def test_a_list_that_was_there_before_the_text_may_still_move(tmp_path, monkeypatch, windows):
    reply = ['click "Country"', 'type "Ko"', 'click "Korea"']
    _done, waited, _told = _pick(tmp_path, monkeypatch, windows, reply)
    assert waited == ['click "Korea"']


def test_an_option_that_still_moves_is_looked_at_as_ever(tmp_path, monkeypatch, windows):
    looks, still = itertools.count(1), _picture
    monkeypatch.setattr(sys.modules[__name__], "_picture", lambda *boxes: still(*boxes).point(lambda by, n=next(looks) % 7: by + 5 * n))
    _done, waited, _told = _pick(tmp_path, monkeypatch, windows, ['click "Country"', 'click "Korea"'])
    assert waited == ['click "Korea"']


def test_what_is_typed_into_a_combobox_goes_on_although_its_list_shows(tmp_path, monkeypatch, windows):
    monkeypatch.setattr(sys.modules[__name__], "_LIST", _MANY)
    done, waited, _told = _pick(tmp_path, monkeypatch, windows, ['click "Country"', 'type "Ko"'])
    assert len(done) == 2 and not waited


def test_nothing_under_an_open_list_is_clicked(tmp_path, monkeypatch, windows):
    """Under the words of an option Chrome tells what is behind them, so the click would pick that option."""
    done, _waited, told = _pick(tmp_path, monkeypatch, windows, ['click "Country"', 'click "Terms"', 'click "News"'], told=False)
    assert len(done) == 1 and "a list that has unfolded lies over it" in told
    done, _waited, _told = _pick(tmp_path / "b", monkeypatch, windows, ['click "Country"', 'click "City"'], told=False)
    assert len(done) == 2


@pytest.mark.parametrize("options", [[], _COUNTRIES])  # which lie somewhere else
def test_a_button_that_only_lights_up_after_a_combobox_is_clicked(tmp_path, monkeypatch, windows, options):
    monkeypatch.setattr(sys.modules[__name__], "_LIST", (50, 75, 70, 83))
    done, _waited, _told = _pick(tmp_path, monkeypatch, windows, ['click "Country"', 'type "Ja"', 'click "Go on"'], options=options, opens='"Ja"')
    assert len(done) == 3


def test_the_next_field_waits_until_the_list_over_it_has_closed(tmp_path, monkeypatch, windows):
    _done, waited, _told = _pick(tmp_path, monkeypatch, windows, ['click "Country"', 'click "Korea"', 'click "Terms"'], closes=False, told=False)
    assert waited == ['click "Terms"']


def test_a_list_item_without_a_combobox_may_open_anything(tmp_path, monkeypatch, windows):
    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "Japan"', 'click "City"'], page=[*_FORM_PAGE, _COUNTRIES[0]])
    assert waited == ['click "City"']


def test_a_place_is_not_clicked_at_once_after_a_button(tmp_path, monkeypatch, windows):
    """What the model wants there may be on what that has brought up."""
    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "Go on"', 'click "News"', "click 70 107"])
    assert waited == ['click "News"', "click 70 107"]


def test_nothing_follows_what_failed_in_a_form(tmp_path, monkeypatch, windows):
    done, _waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "News"', 'click "Red"'], lambda _, cmd: ActionResult(command=cmd, ok=False, error="no"))
    assert len(done) == 1


def test_the_time_that_a_closer_look_took_is_not_waited_once_more(monkeypatch):
    waits = []
    monkeypatch.setattr(runtime.asyncio, "sleep", lambda s, sleep=asyncio.sleep: waits.append(s) or sleep(0))
    rt = SimpleNamespace(cfg=SimpleNamespace(agent=AgentConfig(post_action_settle_ms=180)))
    last, cmd = ActionResult(command=parse_action_line("click 1 1")), parse_action_line("click 2 2")
    for ago in (0, 9):
        asyncio.run(SkyDiveRuntime._breaks_off(rt, last, cmd, None, False, time.perf_counter() - ago))
    assert 0.05 < waits[0] <= 0.1 and waits[1] < 0


def _all(screen, **changed):
    screen.found = [replace(c, **changed) for c in screen.found]


@pytest.mark.parametrize("then, answers", [
    (None, ()),  # the page may not have taken it yet
    (lambda screen, _: screen.over.append(_c("Agree", 0, 0, 900, 700)), ("click",)),
    (lambda screen, _: _all(screen, state="checked"), ("click",)),
    (lambda screen, _: _all(screen, name="Newsletter for partners"), ("click",)),
    (lambda screen, _: _all(screen, enabled=False), ("click",)),
    (lambda screen, _: screen.found.clear(), ("click",)),
    (lambda screen, _: setattr(screen, "front", 2), ("click",)),
])
def test_the_next_in_a_form_waits_unless_it_is_as_it_was(tmp_path, monkeypatch, windows, then, answers):
    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "News"', 'click "Red"'], then or (lambda *_: None), answers=answers)
    assert waited == ['click "Red"']


def test_the_next_click_waits_until_what_was_typed_shows(tmp_path, monkeypatch, windows):
    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "City"', 'type "Osaka"', 'click "News"'], answers=("click",))
    assert waited == ['click "News"']


@pytest.mark.parametrize("focus", ["news", None, "elsewhere"])
def test_typing_waits_if_the_field_does_not_have_the_keyboard(tmp_path, monkeypatch, windows, focus):
    def then(screen, cmd):
        screen.focus = {"news": _FORM_PAGE[0], "elsewhere": replace(_FORM_PAGE[1], window=2)}.get(focus)

    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "City"', 'type "Osaka"'], then)
    assert waited == ['type "Osaka"']


@pytest.mark.parametrize("late", [0.15, 9])
def test_nothing_is_typed_into_another_field_of_the_form(tmp_path, monkeypatch, windows, late):
    """The click has missed, or the page is busy and still has to hand the keyboard on."""
    monkeypatch.setattr(runtime, "_BUSY_S", 0.4)

    def then(screen, cmd):
        at = time.perf_counter() + late
        screen.focused = lambda **_: screen.found[3 if time.perf_counter() < at else 1]

    done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "City"', 'type "Osaka"'], then)
    assert len(done) == 1 + (late < 1) and not waited


def test_a_dialog_that_shows_but_has_no_keyboard_yet_is_waited_for(tmp_path, monkeypatch, windows):
    def dialog(screen, cmd):
        monkeypatch.setattr(runtime, "capture_windows_thumbnail", lambda _monitor=None: _picture(_MANY))
        screen.focus = screen.found[1]

    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "City"', 'type "Osaka"'], dialog)
    assert waited == ['type "Osaka"']


def test_a_field_may_take_a_moment_to_get_the_keyboard(tmp_path, monkeypatch, windows):
    def then(screen, cmd):
        asked = []
        screen.focused = lambda **_: asked.append(1) or (screen.found[1] if len(asked) > 2 else None)

    done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "City"', 'type "Osaka"'], then)
    assert len(done) == 2 and not waited


def test_a_form_that_has_shifted_is_read_once_more(tmp_path, monkeypatch, windows):
    reads = []

    def then(screen, cmd):
        reads.append(len(screen.asked))
        if "Red" in cmd.raw:
            screen.found = [replace(c, bounds=(c.bounds[0], c.bounds[1] + 200 * (c.bounds[1] < 200), *c.bounds[2:])) for c in screen.found]

    done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ["click #3", "click #2", "click #1", 'type "Osaka"'], then, page=_FORM_PAGE[:4])
    assert not waited and [d[1] for d in done[1:3]] == [{"x": 70, "y": 158}, {"x": 120, "y": 158}] and reads[:4] == [1, 2, 2, 2]


@pytest.mark.parametrize("change", [{"name": "No news"}, {"state": "checked"}])
def test_what_is_different_in_a_form_that_has_shifted_waits(tmp_path, monkeypatch, windows, change):
    def then(screen, cmd):
        if "Red" in cmd.raw:
            screen.found = [replace(c, bounds=(c.bounds[0] + 300, *c.bounds[1:]), **change if c.name == "News" else {}) for c in screen.found]

    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "Red"', 'click "City"', 'click "News"'], then)
    assert waited == ['click "News"']


def test_the_next_reply_goes_by_the_new_list(tmp_path, monkeypatch, windows):
    def then(screen, cmd):
        if "Red" in cmd.raw:
            screen.found = [replace(c, bounds=(c.bounds[0] + 300, *c.bounds[1:])) for c in screen.found]
        elif "News" in cmd.raw:
            screen.found = [replace(c, state="checked" * (c.name == "News")) for c in screen.found]

    done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "Red"', 'click "News"'], then, more=[['click "City"', 'click "News"']])
    assert len(done) == 4 and not waited


def test_nothing_in_a_form_is_clicked_while_it_glides_or_a_dialog_fades_in(tmp_path, monkeypatch, windows):
    looks, still = itertools.count(1), _picture
    monkeypatch.setattr(sys.modules[__name__], "_picture", lambda *boxes: still(*boxes).point(lambda by, n=next(looks) % 7: by - 5 * n))
    _done, waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "News"', 'click "Red"'])
    assert waited == ['click "Red"']


def test_a_slow_answer_of_windows_is_not_trusted(tmp_path, monkeypatch, windows):
    """Something has come up while it was on its way."""
    def then(screen, cmd):
        asked = []

        def at(x, y, **_more):
            said = _Windows.at(screen, x, y)
            asked.append(1)
            if len(asked) == 2:
                time.sleep(0.1)
                screen.over.append(_c("Agree", 0, 0, 900, 700))
            return said

        screen.at = at

    done, _waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "News"', 'click "Red"'], then)
    assert len(done) == 1


@pytest.mark.parametrize("left", [True, False])
def test_what_goes_away_at_the_last_moment_is_looked_for_again(tmp_path, monkeypatch, windows, left):
    def then(screen, cmd):
        if "Red" in cmd.raw and cmd.on:  # as the last look at it says, which only the session has
            screen.found = [replace(c, bounds=(c.bounds[0] + 100, *c.bounds[1:])) for c in screen.found if left or c.name != "Red"]
            return ActionResult(command=cmd, ok=False, error=risky.GONE)

    done, waited, llm = _fill_in(tmp_path, monkeypatch, windows, ['click "News"', 'click "Red"'], then)
    assert not waited and [d[1] for d in done[1:]] == [{"x": 70, "y": 108}, {"x": 120, "y": 108}][:1 + left]
    assert ("nothing was clicked: it is gone" in str(llm.asked)) != left


def test_a_place_does_not_follow_a_new_name_in_a_form(tmp_path, monkeypatch, windows):
    """The model has not seen what else that has brought."""
    def then(screen, cmd):
        if "News" in cmd.raw:
            screen.found = [*screen.found, _c("Late", 500, 100, kind="checkbox", id="late")]

    done, _waited, _llm = _fill_in(tmp_path, monkeypatch, windows, ['click "News"', 'click "Late"', "click 70 107"], then)
    assert len(done) == 2


def test_the_picture_after_a_quick_reply_waits_for_what_its_last_click_does(monkeypatch):
    """What the one before it does late must not be taken for that."""
    waits, sleep = [], asyncio.sleep
    monkeypatch.setattr(runtime, "_CLICK_QUIET_S", 0)
    monkeypatch.setattr(runtime, "capture_windows_thumbnail", lambda _monitor: _picture(_MANY))
    rt = SimpleNamespace(cfg=SimpleNamespace(agent=AgentConfig(post_action_settle_ms=180)), _looked=_picture(), looks_at=None)
    monkeypatch.setattr(runtime.asyncio, "sleep", lambda s: waits.append(s) or sleep(0))
    asyncio.run(SkyDiveRuntime._wait_for_click_result(rt, rt._looked))
    assert waits == [0.18]


def test_only_what_follows_something_is_waited_for(tmp_path, monkeypatch, windows):
    """A name that was read wrongly from the picture must not cost the user seconds."""
    monkeypatch.setattr(SkyDiveRuntime, "_comes_up", None)
    done, told = _go_ahead(tmp_path / "a", monkeypatch, windows, ['say "One moment."', 'click "Got it"', "click #1"])
    assert [d[0] for d in done] == ['say "One moment."'] and "no control of the active window is known by that name" in told
    monkeypatch.undo()
    screen = windows(_c("Shelves"))
    _done, llm = _run(tmp_path / "b", ["wait 50\nclick \"Shelves\"\n"], read_controls=False)
    assert not screen.asked and "waits for it" not in llm.prompts[0]


def test_going_ahead_is_explained_only_where_it_works():
    windows_too = build_system_prompt("windows")
    assert "Going ahead by name" in windows_too and "with those after it that go ahead by name" in windows_too
    for plain in (build_system_prompt("windows", controls=False), *map(build_system_prompt, ("macos", "linux", "android"))):
        assert "ahead by" not in plain and "__AHEAD" not in plain
    assert "__AHEAD" not in windows_too


def test_every_step_tells_where_its_time_went(tmp_path, monkeypatch, windows, capsys):
    windows(_c("Shelves"))
    _done, llm = _run(tmp_path, ["click #1\n", "click #1\n"])
    events = [json.loads(line) for line in read_lines(llm.rt.history.events_path)]
    parts = [e["times_ms"] for e in events if e["kind"] == "fast_action"]
    assert list(parts[1]) == ["settle", "screenshot", "planner", "controls", "model", "commands"] and all(ms >= 0 for ms in parts[1].values())
    assert "[STEP 2] ms: settle " in capsys.readouterr().out
