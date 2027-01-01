"""What keeps the AI quick where a round runs against the clock: a reply goes on to a button that Windows does not tell of, and the planner waits."""
import asyncio
import io
import json
import time

import pytest
from PIL import Image, ImageDraw

from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult, ScreenFrame

_W, _H = 1280, 720
_BUTTON = (860, 420, 1080, 476)  # its middle: 970 448
_THEME, _NEXT = "click 460 280", "click 970 448"


def _page(canvas=230, *, button="Next", ink=20, over=None, dim=0, rows=()):
    """A canvas that the theme button repaints, and a button far from it. `over`: a dialog there."""
    page = Image.new("L", (_W, _H), 30)
    draw = ImageDraw.Draw(page)
    draw.rectangle((548, 183, 824, 549), fill=canvas)
    if button:
        draw.rounded_rectangle(_BUTTON, 20, fill=200)
        draw.text((940, 440), button, fill=ink)
    for y in rows:  # the same button again and again
        draw.rounded_rectangle((860, y, 1080, y + 40), 12, fill=200)
        draw.text((940, y + 14), "Delete", fill=20)
    if over:
        draw.rectangle(over, fill=250)
        draw.text((over[0] + 20, over[1] + 20), "Really?", fill=0)
    return page.point(lambda v: v - dim) if dim else page


class _AI:
    def __init__(self, replies):
        self.replies, self.seen, self.plans = iter(replies), [], []
        self.last_usage, self.last_ttft_ms = {}, 1.0

    async def stream_fast_action(self, messages):
        self.seen.append(list(messages))
        yield next(self.replies, 'done "ok"') + "\n"

    async def reflect_low_thinking(self, messages):
        self.plans.append(len(self.seen))
        done = "done" in str([m["content"] for m in messages if m["role"] == "assistant"][-1])
        return LLMCallResult(content=json.dumps({"task_completed": done, "should_continue": not done, "next_action_plan": "" if done else "go on"}), elapsed_ms=1.0)

    async def aclose(self):
        return None


def _run(tmp_path, monkeypatch, replies, shows=(), *, first=None, fails=(), moves=False, steps=24):
    """What is carried out, what the model was told, and after which steps the planner was asked. `shows`: (after which command, seconds later, the screen)."""
    timeline, ran = [(0.0, first or _page())], []

    def now(*_):
        return [page for at, page in timeline if time.monotonic() >= at][-1]

    def frame(seq):
        buf = io.BytesIO()
        now().save(buf, "JPEG")
        shot = ScreenFrame(buf.getvalue(), _W, _H, seq=seq, bounds=(0, 0, _W, _H))
        for n in (1, 2) if moves and ran else ():  # what the live screen sends after it
            rt.push_live_stream_update(frame=ScreenFrame(buf.getvalue() + bytes([n]), _W, _H, seq=seq + n, ts=shot.ts + n / 1000, bounds=shot.bounds))
        return shot

    async def execute(cmd, shown):
        ran.append(cmd.raw)
        timeline.extend((time.monotonic() + after, page) for which, after, page in shows if which == cmd.raw)
        return ActionResult(command=cmd, ok=cmd.raw not in fails, error="no" if cmd.raw in fails else None)

    monkeypatch.setattr("skydive_agent.agent.runtime.capture_windows_thumbnail", lambda *_: now().resize((_W // 2, _H // 2), Image.Resampling.NEAREST))
    monkeypatch.setattr("skydive_agent.agent.runtime.on_desktop", lambda args, *_: (args["x"], args["y"]))
    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(
        dry_run=False, device_target="windows", post_action_settle_ms=100 if shows else 0, fast_burst_max_steps=steps))
    rt = SkyDiveRuntime(cfg, llm=(ai := _AI(replies)), asr=MockASR(), executor=CallbackExecutor(execute),
                        history=HistoryStore(tmp_path, session_id="clock"), frame_provider=frame)
    assert asyncio.run(rt.submit_text("make the poster as I say", wait=True))["status"] == "completed"
    told = "\n".join(str(m["content"]) for m in ai.seen[-1] if m["role"] == "assistant")
    return [r for r in ran if not r.startswith("done")], told, ai.plans


_REPLY = f"{_THEME}\nwait 50\n{_NEXT}"


@pytest.mark.parametrize("ink", [20, 40], ids=["same", "its text drawn anew"])
def test_a_button_that_has_stayed_the_same_is_clicked_although_the_rest_has_changed(tmp_path, monkeypatch, ink):
    ran, told, _ = _run(tmp_path, monkeypatch, [_REPLY], [(_THEME, 0.02, _page(60, ink=ink))])
    assert ran == [_THEME, _NEXT] and "NOT carried out" not in told


def test_what_was_dragged_before_it_counts_like_a_click(tmp_path, monkeypatch):
    drag = "drag 600 240 774 240"
    ran, told, _ = _run(tmp_path, monkeypatch, [f"{drag}\n{_NEXT}"], [(drag, 0.02, _page(60))])
    assert ran == [drag, _NEXT] and "NOT carried out" not in told


def test_a_button_close_beside_what_has_changed_is_clicked(tmp_path, monkeypatch):
    icon = "click 500 300"  # of a tool bar beside the canvas, which begins at 548
    tools = [_page(shade) for shade in (230, 60)]
    for page in tools:
        ImageDraw.Draw(page).text((494, 294), "@", fill=200)
    ran, told, _ = _run(tmp_path, monkeypatch, [f"click 500 220\n{icon}"], [("click 500 220", 0.02, tools[1])], first=tools[0])
    assert ran == ["click 500 220", icon] and "NOT carried out" not in told


@pytest.mark.parametrize("shows", [
    [(0.02, _page(60, over=(800, 380, 1120, 520)))],
    [(0.02, _page(60)), (0.25, _page(60, over=(800, 380, 1120, 520)))],  # late
    [(0.02, _page(60)), (0.25, _page(60, over=(300, 100, 600, 300), dim=8))],  # elsewhere, but the page behind it goes dim
    [(0.02, _page(60, button="Delete"))],
    [(0.02, _page(60, button=""))],
], ids=["dialog", "late dialog", "page goes dim", "another button", "gone"])
def test_a_button_that_is_covered_or_another_one_is_not_clicked(tmp_path, monkeypatch, shows):
    ran, told, _ = _run(tmp_path, monkeypatch, [_REPLY], [(_THEME, *show) for show in shows])
    assert ran == [_THEME] and f"`{_NEXT}` and the lines after it were NOT carried out: the screen has changed" in told


@pytest.mark.parametrize("first, then", [
    (_THEME, "click 200 650"),  # an empty place looks the same on any page
    (_NEXT, _NEXT),  # the page after the next one
    (_NEXT, "click 975 450"),
    ("press enter", _NEXT),  # may have sent something
    (_THEME, "double_click 970 448"),
], ids=["empty place", "twice", "nearly the same place", "after a key", "double click"])
def test_what_it_cannot_know_again_is_looked_at_first(tmp_path, monkeypatch, first, then):
    ran, told, _ = _run(tmp_path, monkeypatch, [f"{first}\n{then}"], [(first, 0.02, _page(60))])
    assert ran == [first] and "NOT carried out" in told


def test_a_button_that_the_next_row_has_too_is_looked_at_first(tmp_path, monkeypatch):
    lst, shorter = (_page(shade, button="", rows=rows) for shade, rows in ((230, range(80, 640, 60)), (60, range(80, 580, 60))))
    ran, told, _ = _run(tmp_path, monkeypatch, ["click 970 160\nclick 970 340"], [("click 970 160", 0.02, shorter)], first=lst)
    assert ran == ["click 970 160"] and "NOT carried out" in told


@pytest.mark.parametrize("moves, fails, plans", [
    (False, (), [4, 8, 12, 14]),
    (True, (), [6, 12, 14]),
    (True, ("click 103 100",), [4, 10, 14]),  # something went wrong: looked at as early as ever
], ids=["still screen", "live screen", "live screen, one failed"])
def test_the_planner_holds_up_a_live_screen_less_often(tmp_path, monkeypatch, moves, fails, plans):
    clicks = [f"click {100 + n} 100" for n in range(13)]
    ran, _, asked = _run(tmp_path, monkeypatch, clicks, moves=moves, fails=fails, steps=4)
    assert ran == clicks and asked == plans
