"""Arithmetic dictated to the calculator: typed and corrected while the user speaks, without the model."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from test_wake_word import _HearsTwice, _say, _session

from skydive_agent.actions import windows_executor
from skydive_agent.api import calculator
from skydive_agent.api.calculator import parse_dictation
from skydive_agent.api.task_crew import Task
from skydive_agent.types import ActionResult


@pytest.mark.parametrize(
    ("heard", "settled", "keys", "rest"),
    [  # nearly all of these are what the local speech recognition made of a voice
        ("계산기 1.", "", "1", ""),
        ("계산기 열고1터 한.", "", "1", "터한"),
        ("계산기 열고 일 더 하기.", "1+", "1+", ""),
        ("계산기 열고1 더하기 19320 이 52 곱하기 아.", "1+", "1+19320", "이52곱하기아"),
        ("계산기 열고 일 더하기. 1932 빼기. 52 곱하기. 아니 아니. 나누기. 플러스 8941은.", "1+1932-52+", "1+1932-52+8941=", ""),
        ("계상기 열고. 1 더하기. 1932 빼기. 52 곱하기. 아 아니, 아니 나누기 플러스 8941는?", "1+1932-52+", "1+1932-52+8941=", ""),
        ("1932배기 5시", "1932-", "1932-5", "시"),
        ("500배이 32는.", "500-", "500-32=", ""),
        ("45배기 6터하기 3.", "45-6+", "45-6+3", ""),
        ("1932. 애기. 52 곱하기.", "1932-52*", "1932-52*", ""),
        ("3.5 곱하기2는.", "3.5*", "3.5*2=", ""),
        ("5 만3 000원 더 하기 7500 원은 얼 마야.", "53000+", "53000+7500=", ""),
        ("1 억 2 천만 나누기 3 은 얼마 에요.", "120000000/", "120000000/3=", ""),
        ("1,932 더하기 천구백삼십이", "1932+", "1932+1932", ""),
        ("140 마이너스 60분.", "140-", "140-60=", ""),
        ("25 곱하기 아니 더 하기 칠 계산해 줘.", "25+", "25+7=", ""),
        ("2 곱하기 3 아니5 곱하기 4는.", "2*5*", "2*5*4=", ""),
        ("백 나누기 팔 아니 나누기 사는.", "100/", "100/4=", ""),
        ("52 곱하기 아니 53", "52*", "52*", "53"),  # what is wrong there?
        ("3 곱하기 마이너스 2", "3*", "3*", "마이너스2"),  # takes other keys
        ("1 더하기 2는 더하기 5는?", "1+2+", "1+2+5=", ""),
        ("더하기 5는", "", "", "더하기5는"),
        ("오늘 날씨 어때", "", "5", "늘날씨어때"),
        ("이 애기는 나중에 하자", "", "2", "애기는나중에하자"),
        ("이 애기 귀엽다", "", "2", "애기귀엽다"),
        ("2에 기록해줘", "", "2", "에기록해줘"),
    ],
)
def test_arithmetic_as_it_is_heard(heard, settled, keys, rest):
    said = parse_dictation(heard)
    assert (said.settled, said.keys, said.rest) == (settled, keys, rest)


@pytest.mark.parametrize(
    ("heard", "opens"),
    [("계산기 열고", True), ("계상기 열고.", True), ("계산 기 켜 줘.", True), ("계산기로 1 더하기 2는?", True), ("계산기 켜지 마", False), ("계산기 닫아줘", False)],
)
def test_opening_the_calculator(heard, opens):
    assert parse_dictation(heard).opens is opens


class _Calculator:
    """The Calculator of Windows in its standard mode, and the executor in front of it."""

    def __init__(self, opens_after=0.0):
        self.opens_after, self.front_at, self.opened, self.sent = opens_after, float("inf"), 0, []
        self.total, self.sign, self.entry = 0.0, "", ""

    def calculator_in_front(self):
        return time.monotonic() >= self.front_at

    async def execute(self, cmd, _frame):
        assert cmd.raw == 'open_app "Calculator"'
        self.opened += 1
        self.front_at = time.monotonic() + self.opens_after
        return ActionResult(command=cmd)

    def type_in_calculator(self, text, *, clear):
        assert self.calculator_in_front()
        self.sent.append(("C" if clear else "") + text)
        if clear:
            self.total, self.sign, self.entry = 0.0, "", ""
        for key in text:
            if key in "+-*/=":
                if self.entry:
                    n = float(self.entry)
                    self.total = {"": n, "+": self.total + n, "-": self.total - n, "*": self.total * n, "/": self.total / n}[self.sign]
                self.sign, self.entry = key.strip("="), ""
            else:
                self.entry += key


def _dictating(tmp_path, calculator):
    session, started = _session(tmp_path, wake=False, early_action_on_partial=True, device_target="windows", post_action_settle_ms=0)
    session.mode = "drive"
    session._wire_executor._local_executor = lambda: calculator
    early = []

    async def submit_partial_speech(text, **_):
        early.append(text)
        return {}

    session.runtime.submit_partial_speech = submit_partial_speech

    async def say(partly, whole=None):
        session.runtime.asr = _HearsTwice(partly, whole or partly)
        await _say(session, None, seconds=0.9)
        await asyncio.gather(*session._early_dispatch_tasks)

    return session, started, early, say


def test_types_and_corrects_at_every_pause_and_the_model_only_reads_the_result(tmp_path):
    async def run():
        calc = _Calculator()
        session, started, early, say = _dictating(tmp_path, calc)
        for heard, sent in [
            ("계산기 열고.", []), ("1 더하기.", ["C1+"]), ("1932 빼기.", ["1932-"]), ("52 곱하기.", ["52*"]), ("아니 아니.", []),
            ("나누기.", ["/"]), ("플러스.", ["+"]),
        ]:
            before = len(calc.sent)
            await say(heard)
            assert calc.sent[before:] == sent
        assert started == early == [] and calc.opened == 1
        assert session.status_label == "Listening" and session._active_task_id is None
        await say("8941은.")
        assert calc.sent[-1] == "8941=" and calc.total == 10822
        assert started == ["계산기 열고 1 더하기 1932 빼기 52 곱하기 아니 아니 나누기 플러스 8941은."]
        assert 'type "8941="' in str(session.runtime.memory.messages())  # so it does not type that again

    asyncio.run(run())


def test_in_one_breath_only_what_is_settled_is_typed_before_the_end(tmp_path):
    async def run():
        calc = _Calculator()
        session, started, early, say = _dictating(tmp_path, calc)
        await say("계산기 열고 1 더하기 1932 빼기 5.", "계산기 열고 1 더하기 1932 곱하기 52.")
        assert calc.sent == ["C1+1932-", "*52"] and calc.opened == 1
        assert started == early == []

        await say("7 곱하기.")  # at once after a number: is that one misheard, or another calculation?
        assert calc.sent[2:] == [] and len(started) == 1

        session._voice_ended_at -= 3
        await say("3 더하기 4 빼기.", "3 더하기 5 빼기 1은?")  # another calculation, whose number was misheard at first
        assert calc.sent[2:] == ["C3+4-", "C3+5-1="] and calc.total == 7
        assert started[1:] == ["3 더하기 5 빼기 1은?"] and calc.opened == 1

    asyncio.run(run())


def test_the_same_calculation_said_again_is_typed_again(tmp_path):
    async def run():
        calc = _Calculator()
        session, started, _, say = _dictating(tmp_path, calc)
        for _ in range(2):  # in between, the user may have cleared it with the mouse
            session._voice_goal = ""
            await say("계산기로 1 더하기 2는?")
        assert calc.sent == ["C1+", "2=", "C1+", "2="] and calc.opened == 1 and len(started) == 2

    asyncio.run(run())


@pytest.mark.parametrize(
    ("text", "already_open"),
    [("계산기 열고 1 더하기 2는?", False), ("계산기 열고 1 더하기 2는?", True), ("계산기 열고 그다음에 날씨도 알려 줘.", False)],
)
def test_the_calculator_is_opened_only_once(tmp_path, text, already_open):
    async def run():
        calc = _Calculator(opens_after=0.5)
        session, started, _, say = _dictating(tmp_path, calc)
        del session.runtime.submit_partial_speech  # the real one, which opens apps named while the user speaks as well
        if already_open:
            calc.front_at = 0
        await say(text)
        assert calc.opened == (not already_open) and started == [text]

    asyncio.run(run())


def test_waits_for_the_calculator_to_appear(tmp_path):
    async def run():
        calc = _Calculator(opens_after=0.4)
        _, started, early, say = _dictating(tmp_path, calc)
        await say("계산기 열고 1 더하기 2.")
        assert calc.sent == ["C1+2"] and calc.opened == 1 and started == early == []

    asyncio.run(run())


def test_the_model_gets_it_if_the_calculator_never_appears(tmp_path, monkeypatch):
    monkeypatch.setattr(calculator, "_OPENS_S", 0.2)

    async def run():
        calc = _Calculator(opens_after=60)
        _, started, _, say = _dictating(tmp_path, calc)
        await say("계산기 열고 1 더하기 2.")
        assert calc.sent == [] and calc.opened == 1 and started == ["계산기 열고 1 더하기 2."]

    asyncio.run(run())


def test_other_requests_and_other_windows_are_left_to_the_model(tmp_path):
    async def run():
        calc = _Calculator()
        session, started, early, say = _dictating(tmp_path, calc)
        await say("1 더하기 2 빼기 3은?")  # something else is in front
        assert calc.sent == [] and calc.opened == 0
        assert len(early) == len(started) == 1

        calc.front_at = 0
        session._voice_goal = ""
        await say("크롬 열어줘.")
        assert calc.sent == [] and started[-1] == "크롬 열어줘."

        session._voice_goal = ""
        await say("계산기 열고 2 더하기 3 빼기 하고 저장해줘.")
        assert calc.sent == ["C2+3-"] and calc.opened == 0 and started[-1] == "계산기 열고 2 더하기 3 빼기 하고 저장해줘."

        session.runtime._state = "running"
        session.runtime.hear = lambda text: True
        session._voice_goal = ""
        await say("7 더하기 8 빼기.")  # the task that runs has the screen
        assert calc.sent == ["C2+3-"]

        session.runtime._state, session._active_task_id, heard = "idle", "9", []
        session.crew._tasks.append(Task("9", "a trip", "a trip", session.crew.default))
        session.crew.hear = lambda text, **_: heard.append(text)
        session._voice_goal = ""
        await say("7 더하기 8 빼기.")
        assert calc.sent == ["C2+3-"] and heard == ["7 더하기 8 빼기."]

    asyncio.run(run())


@pytest.mark.parametrize(("text", "goes_on"), [("더하기 5는?", True), ("은행 열어줘", False), ("7 더하기 1은?", False), ("그만", False)])
def test_a_calculation_goes_on_after_a_long_pause(tmp_path, text, goes_on):
    async def run():
        calc = _Calculator()
        session, started, _, say = _dictating(tmp_path, calc)
        await say("계산기 열고 1 더하기 2는?")
        assert calc.total == 3
        session._voice_ended_at -= 10
        session._voice_began_at -= 20
        await say(text)
        assert started[-1] == (f"계산기 열고 1 더하기 2는? {text}" if goes_on else text)
        assert calc.total == {"더하기 5는?": 8, "7 더하기 1은?": 8}.get(text, 3)

    asyncio.run(run())


def test_types_everything_anew_after_the_model_or_the_user_changed_the_calculator(tmp_path):
    async def run():
        calc = _Calculator()
        session, _, _, say = _dictating(tmp_path, calc)
        await say("계산기 열고 1 더하기.")
        session._on_global_esc(False)
        await say("2 빼기.")
        assert calc.sent == ["C1+", "C1+2-"]

    asyncio.run(run())


def test_the_end_waits_for_an_early_step_only_once_it_acts(tmp_path):
    async def run():
        session, _ = _session(tmp_path)
        for acting in (False, True):
            step = session.runtime._active_task = asyncio.create_task(asyncio.sleep(0.2))
            session.runtime._state, session.runtime._early_on_screen = "early_acting", acting
            await session._start_task("크롬 열어줘", source="voice")
            assert step.cancelled() is not acting

    asyncio.run(run())


def test_keys_go_only_to_the_calculator_of_windows(monkeypatch):
    names = {1: "ApplicationFrameHost.exe", 2: "CalculatorApp.exe", 3: "notepad.exe"}
    front, inner = [1], [2]

    class Call:  # like a ctypes function, which takes argtypes
        def __init__(self, do):
            self.do = do

        def __call__(self, *args):
            return self.do(*args)

    def process_of(hwnd, pid):
        pid._obj.value = hwnd
        return 1

    user32 = SimpleNamespace(
        GetForegroundWindow=lambda: front[0], FindWindowExW=Call(lambda *_: inner[0]), GetWindowThreadProcessId=process_of)
    monkeypatch.setattr(windows_executor, "_get_uipi_dlls", lambda: (None, None, user32, None, False))
    monkeypatch.setattr(windows_executor, "get_process_integrity_info", lambda pid: (None, False, 0, names[pid]))
    executor, sent = windows_executor.WindowsExecutor(), []
    monkeypatch.setattr(executor, "_exec_win32_sync", lambda cmd, _frame, _let_go: sent.append(cmd.raw))
    executor.type_in_calculator("1+", clear=True)
    executor.type_in_calculator("2=", clear=False)
    assert sent == ["press esc", 'type "1+"', 'type "2="']
    front[0], inner[0] = 3, None
    with pytest.raises(RuntimeError):
        executor.type_in_calculator("3", clear=True)
    front[0] = None
    assert not executor.calculator_in_front() and len(sent) == 3
