"""What keeps the AI quick where a round runs against the clock: a reply goes on to a button that Windows does not tell of, and the planner waits."""
import asyncio
import io
import json
import time
from dataclasses import replace

import pytest
from PIL import Image, ImageDraw

from skydive_agent.actions.colours import share_of
from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.agent.standing import Standing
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


def _jpeg(page):
    buf = io.BytesIO()
    page.save(buf, "JPEG")
    return buf.getvalue()


class _AI:
    def __init__(self, replies):
        self.replies, self.seen, self.plans = iter(replies), [], []
        self.last_usage, self.last_ttft_ms = {}, 1.0

    async def stream_fast_action(self, messages):
        self.seen.append(list(messages))
        yield next(self.replies, 'done "ok"') + "\n"

    stream_deep_action = stream_fast_action

    async def reflect_low_thinking(self, messages):
        self.plans.append(len(self.seen))
        done = "done" in str([m["content"] for m in messages if m["role"] == "assistant"][-1])
        return LLMCallResult(content=json.dumps({"task_completed": done, "should_continue": not done, "next_action_plan": "" if done else "go on"}), elapsed_ms=1.0)

    async def aclose(self):
        return None


def _run(tmp_path, monkeypatch, replies, shows=(), *, first=None, fails=(), moves=False, steps=24, bounds=(0, 0, _W, _H), texts=None, mode="fast"):
    """What is carried out, what the model was told, and after which steps the planner was asked. `shows`: (after which command, seconds later, the screen)."""
    timeline, ran = [(0.0, first or _page())], []

    def now(*_):
        return [page for at, page in timeline if time.monotonic() >= at][-1]

    def frame(seq):
        shot = ScreenFrame(_jpeg(now()), _W, _H, seq=seq, bounds=bounds)
        for n in (1, 2) if moves and ran else ():  # what the live screen sends after it
            rt.push_live_stream_update(frame=ScreenFrame(shot.jpeg_bytes + bytes([n]), _W, _H, seq=seq + n, ts=shot.ts + n / 1000, bounds=shot.bounds))
        return shot

    async def execute(cmd, shown):
        ran.append(cmd.raw)
        timeline.extend((time.monotonic() + after, page(len(ran)) if callable(page) else page) for which, after, page in shows if which == cmd.raw)
        return ActionResult(command=cmd, ok=cmd.raw not in fails, error="no" if cmd.raw in fails else None)

    monkeypatch.setattr("skydive_agent.agent.runtime.capture_windows_thumbnail", lambda _bounds=None, mode="L": now().convert(mode).resize((_W // 2, _H // 2), Image.Resampling.NEAREST))
    monkeypatch.setattr("skydive_agent.agent.runtime.on_desktop", lambda args, *_: (args["x"], args["y"]))  # of this PC
    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(
        dry_run=False, device_target="windows", post_action_settle_ms=100 if shows else 0, fast_burst_max_steps=steps, mode=mode))
    rt = SkyDiveRuntime(cfg, llm=(ai := _AI(replies)), asr=MockASR(), executor=CallbackExecutor(execute),
                        history=HistoryStore(tmp_path, session_id="clock"), frame_provider=frame)
    assert asyncio.run(rt.submit_text("make the poster as I say", wait=True))["status"] == "completed"
    told = "\n".join(str(m["content"]) for m in ai.seen[-1] if m["role"] == "assistant")
    if texts is not None:
        texts += [str(m["content"]) for m in ai.seen[-1]]
    return [r for r in ran if not r.startswith("done")], told, ai.plans


_DONE = "click 879 508"


@pytest.mark.parametrize(("replies", "told"), [
    (["click 330 303\nwait 50", _DONE, "drag 617 480 548 325", "click 881 508"], True),
    (["click 330 303", _DONE, "click 409 355"], False),  # once may be care
    ([f"click 330 303\n{_DONE}", f"click 409 355\n{_DONE}", f"click 30 30\n{_DONE}", f"click 9 9\n{_DONE}"], False),
    ([_DONE] * 4, False),
    (["click 330 303", _DONE, "click 409 355", "click 30 30"], False),
    (["click 330 303", _DONE, "click 330 303", _DONE], False),  # that is sorting
    (["click 330 303", f'confirm "Delete 1?"\n{_DONE}', "click 330 343", f'confirm "Delete 2?"\n{_DONE}'], False),  # the user is asked in between
])
def test_it_is_told_when_the_same_click_gets_a_reply_of_its_own_each_time(tmp_path, monkeypatch, replies, told):
    async def yes(self, *_):
        return True

    monkeypatch.setattr(SkyDiveRuntime, "ask_user", property(lambda self: lambda *_: yes(self), lambda self, _: None), raising=False)
    texts = []
    ran, _, _ = _run(tmp_path, monkeypatch, replies, texts=texts, mode="deep")
    assert ran == [line for reply in replies for line in reply.split("\n") if line.startswith(("click", "drag", "confirm"))]
    assert ("Twice now you have done one thing and then given `click 879 508` a reply of its own" in "".join(texts)) is told


def test_elsewhere_than_on_windows_one_command_is_all_a_reply_may_hold(tmp_path, monkeypatch):
    monkeypatch.setattr(SkyDiveRuntime, "_resolved_target", lambda _self: "linux")
    texts = []
    _run(tmp_path, monkeypatch, ["click 330 303", _DONE, "drag 617 480 548 325", "click 881 508"], texts=texts, mode="deep")
    assert "a reply of its own" not in "".join(texts)


_REPLY = f"{_THEME}\nwait 50\n{_NEXT}"


@pytest.mark.parametrize("ink", [20, 40], ids=["same", "its text drawn anew"])
def test_a_button_that_has_stayed_the_same_is_clicked_although_the_rest_has_changed(tmp_path, monkeypatch, ink):
    ran, told, _ = _run(tmp_path, monkeypatch, [_REPLY], [(_THEME, 0.02, _page(60, ink=ink))])
    assert ran == [_THEME, _NEXT] and "NOT carried out" not in told


def test_a_picture_that_does_not_tell_where_its_screen_is_will_do(tmp_path, monkeypatch):
    ran, _, _ = _run(tmp_path, monkeypatch, [_REPLY], [(_THEME, 0.02, _page(60))], bounds=None)  # as those of the AI's own screen
    assert ran == [_THEME, _NEXT]


def test_what_was_dragged_before_it_counts_like_a_click(tmp_path, monkeypatch):
    drag = "drag 600 240 774 240"
    ran, told, _ = _run(tmp_path, monkeypatch, [f"{drag}\n{_NEXT}"], [(drag, 0.02, _page(60))])
    assert ran == [drag, _NEXT] and "NOT carried out" not in told


def test_several_things_are_dragged_in_one_reply_as_long_as_they_stay_where_they_were(tmp_path, monkeypatch):
    first, second = "drag 600 240 774 240", "drag 970 448 200 650"  # to an empty place
    for page, done in ((_page(60), [first, second]), (_page(60, button="Delete"), [first])):  # the list has moved up
        ran, _, _ = _run(tmp_path / str(len(done)), monkeypatch, [f"{first}\n{second}"], [(first, 0.02, page)])
        assert ran == done


def test_a_switch_can_be_pressed_twice_while_nothing_else_changes(tmp_path, monkeypatch):
    lamps = [_page() for _ in range(2)]
    ImageDraw.Draw(lamps[1]).ellipse((300, 300, 340, 340), fill=250)
    ran, _, _ = _run(tmp_path, monkeypatch, ["click 320 320\nclick 320 320"], [("click 320 320", 0.02, lamps[1])], first=lamps[0])
    assert ran == ["click 320 320"] * 2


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


def test_who_has_sent_both_clicks_together_is_not_told_to_do_so(tmp_path, monkeypatch):
    texts, over, other = [], _page(60, over=(800, 380, 1120, 520)), "click 200 620"
    _run(tmp_path, monkeypatch, [_REPLY, _NEXT, f"{other}\n{_NEXT}", _NEXT], [(_THEME, 0.02, over), (_NEXT, 0.02, _page()), (other, 0.02, over)], texts=texts, mode="deep")
    assert sum("NOT carried out: the screen has changed" in text for text in texts) == 2 and "Twice now" not in "".join(texts)


@pytest.mark.parametrize("first, then", [
    (_THEME, "click 200 650"),  # an empty place looks the same on any page
    (_NEXT, _NEXT),  # the page after the next one
    (_NEXT, "click 975 450"),
    ("press enter", _NEXT),  # may have sent something
], ids=["empty place", "twice", "nearly the same place", "after a key"])
def test_what_it_cannot_know_again_is_looked_at_first(tmp_path, monkeypatch, first, then):
    ran, told, _ = _run(tmp_path, monkeypatch, [f"{first}\n{then}"], [(first, 0.02, _page(60))])
    assert ran == [first] and "NOT carried out" in told


def _timetable(chosen=False, *, by=0, light=0, film=90):
    """Acts to choose from, alike, and below them empty places with a name beside each. `by`: how far down it all is. `film`: one frame of it."""
    page = Image.new("L", (_W, _H), 30 + light)
    draw = ImageDraw.Draw(page)
    draw.rectangle((20, 20, 200, 700), fill=film)
    for n in range(6):
        draw.ellipse((300 + 80 * n, 100 + by, 340 + 80 * n, 140 + by), fill=200)
    if chosen:
        draw.rectangle((292, 92 + by, 348, 148 + by), outline=250, width=3)
        draw.rectangle((800, 300, 1200, 640), fill=90)  # what there is to know about it
    for n, what in enumerate(("Lunch", "Coffee", "Concert", "Fireworks")):
        draw.rectangle((300, 300 + 70 * n + by, 420, 360 + 70 * n + by), outline=45 + light)
        draw.text((240, 325 + 70 * n + by), what, fill=220)
    return page


@pytest.mark.parametrize("then", ["click 360 400", "click 480 120", "double_click 480 120"], ids=["an empty place", "one of several", "double click"])
@pytest.mark.parametrize("change, passed, goes", [
    ({}, [], True),
    ({"light": 6}, [_timetable(light=3), _timetable(light=9)], True),  # lights go to and fro behind it all the time
    ({"film": 200}, [_timetable(film=0), _timetable(film=120)], True),  # beside the names, which stay
    ({"light": 6}, [], False),  # the page begins to fade
    ({"by": 70}, [], False),
    ({"by": 70}, [_timetable(film=0), _timetable(film=120)], False),
], ids=["only what was chosen", "moving background", "a film", "fades", "has moved down", "has moved down beside a film"])
def test_what_has_others_like_it_is_known_by_what_is_around_it(tmp_path, monkeypatch, then, change, passed, goes):
    first = "click 320 120"
    frames = [ScreenFrame(_jpeg(page), _W, _H) for page in passed]
    monkeypatch.setattr(SkyDiveRuntime, "_passed", lambda self: frames)
    ran, told, _ = _run(tmp_path, monkeypatch, [f"{first}\n{then}"], [(first, 0.02, _timetable(True, **change))], first=_timetable())
    assert ran == [first] + [then] * goes


def test_a_picture_in_the_same_row_that_had_stood_still_and_is_another_one_now_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(SkyDiveRuntime, "_passed", lambda self: [ScreenFrame(_jpeg(_timetable()), _W, _H)] * 2)
    ran, _, _ = _run(tmp_path, monkeypatch, ["click 320 120\nclick 480 120"], [("click 320 120", 0.02, _timetable(True, film=200))], first=_timetable())
    assert ran == ["click 320 120"]


def test_a_button_that_the_next_row_has_too_is_looked_at_first(tmp_path, monkeypatch):
    lst, shorter = (_page(shade, button="", rows=rows) for shade, rows in ((230, range(80, 640, 60)), (60, range(80, 580, 60))))
    ran, told, _ = _run(tmp_path, monkeypatch, ["click 970 160\nclick 970 340"], [("click 970 160", 0.02, shorter)], first=lst)
    assert ran == ["click 970 160"] and "NOT carried out" in told


@pytest.mark.parametrize("reply, changes, least, most", [
    (f"{_THEME}\nwait 1500", [0.1, 0.3], 0.95, 1.3),
    (f"{_THEME}\nwait 1500", [], 1.5, 1.8),  # nothing has come of it yet
    (f"{_THEME}\nwait 1500", [0.1, 0.7, 1.3], 1.5, 1.8),  # it still moves
    (f"{_THEME}\nwait 2600", [0.1], 2.6, 2.9),  # that long is meant
    ("wait 1500", [0.1], 1.5, 1.8),  # it waits for something else
    (f"press s 100\nwait 1500\npress w 100", [0.05], 1.5, 1.8),  # the next one is to come just then
], ids=["at rest", "no answer", "moves", "long", "without a command", "before another command"])
def test_a_wait_at_the_end_of_a_reply_ends_when_all_is_there(tmp_path, monkeypatch, reply, changes, least, most):
    began = []
    monkeypatch.setattr(SkyDiveRuntime, "_changed_at", lambda self: max(
        [began[0] + at for at in changes if began and began[0] + at <= time.time()], default=0.0))
    took, carry_out = [], SkyDiveRuntime._carry_out

    async def acts(self, cmd, frame, *acted):
        began or began.append(time.time())
        return await carry_out(self, cmd, frame, *acted)

    async def waits(self, *args, **more):
        began or began.append(time.time())
        start = time.time()
        woken = await wait(self, *args, **more)
        took.append(time.time() - start)
        return woken

    wait = SkyDiveRuntime._wait_for_words
    monkeypatch.setattr(SkyDiveRuntime, "_carry_out", acts)
    monkeypatch.setattr(SkyDiveRuntime, "_wait_for_words", waits)
    _run(tmp_path, monkeypatch, [reply], mode="deep")
    assert least - 0.15 <= took[0] <= most, took


@pytest.mark.parametrize("reply, still_s, told", [
    (f"{_THEME}\nwait 1500", 1.3, True),
    (f"{_THEME}\nwait 1500", 0.4, False),  # it has only just come up
    (f"{_THEME}\nwait 1500", 60, False),  # nothing has come of the click yet
    ("wait 1500", 1.3, False),  # it waits for something else
], ids=["too long", "just right", "no answer", "without a click"])
def test_it_is_told_when_it_waits_longer_than_a_page_needs(tmp_path, monkeypatch, reply, still_s, told):
    monkeypatch.setattr(SkyDiveRuntime, "_changed_at", lambda self: time.time() - still_s)
    _run(tmp_path, monkeypatch, [reply], [(_THEME, 0.0, _page(60))], texts=(texts := []))
    assert ("wait 1500 -> OK (too long: nothing has changed on the screen for the last 1.3 s)" in "\n".join(texts)) == told


@pytest.mark.parametrize("moves, fails, plans", [
    (False, (), [4, 8, 12, 14]),
    (True, (), [6, 12, 14]),
    (True, ("click 103 100",), [4, 10, 14]),  # something went wrong: looked at as early as ever
], ids=["still screen", "live screen", "live screen, one failed"])
def test_the_planner_holds_up_a_live_screen_less_often(tmp_path, monkeypatch, moves, fails, plans):
    clicks = [f"click {100 + n} 100" for n in range(13)]
    ran, _, asked = _run(tmp_path, monkeypatch, clicks, moves=moves, fails=fails, steps=4)
    assert ran == clicks and asked == plans


@pytest.mark.parametrize("comes, plans", [
    (lambda nth: _page(60 + 30 * nth), [6]),  # "Next" on a page after the other, or the next of a row of things to sort
    (_page(60), [2, 4, 6]),  # nothing comes of it any more: it is stuck
], ids=["gets somewhere", "stuck"])
def test_the_same_click_again_is_a_circle_only_if_nothing_comes_of_it(tmp_path, monkeypatch, comes, plans):
    ran, _, asked = _run(tmp_path, monkeypatch, [_NEXT] * 5, [(_NEXT, 0.0, comes)])
    assert ran == [_NEXT] * 5 and asked == plans


@pytest.mark.parametrize("buttons, plans", [((_NEXT,), [6, 12, 14]), ((_NEXT, "click 970 200"), [11, 14])], ids=["one", "two in turn"])
def test_a_dead_button_beside_a_film_is_noticed(tmp_path, monkeypatch, buttons, plans):
    """The screen changes after every click, but not by it."""
    clicks = [buttons[n % len(buttons)] for n in range(13)]
    ran, _, asked = _run(tmp_path, monkeypatch, clicks, [(button, 0.0, lambda nth: _page((60 + 30 * nth) % 250)) for button in buttons])
    assert ran == clicks and asked == plans


@pytest.mark.parametrize("reply, film, ends", [
    ("wait 2500", (), True),
    ("wait 2500", tuple(1 + n / 5 for n in range(30)), False),  # a film
    (f"{_THEME}\nwait 2500", (), False),  # the first thing to come up is only what the click has done
], ids=["another room", "a film", "after a click"])
def test_a_wait_is_over_when_something_new_has_come_up(tmp_path, monkeypatch, reply, film, ends):
    other = Image.new("RGB", (_W, _H), "white")
    other.paste("black", (0, 0, _W // 2, _H // 2))
    texts, began = [], time.time()
    monkeypatch.setattr(SkyDiveRuntime, "_passed", lambda self: [
        ScreenFrame(_jpeg(other), _W, _H, ts=began + at) for at in (1.0, *film) if time.time() >= began + at])
    _run(tmp_path, monkeypatch, [reply], texts=texts, mode="deep")
    assert ("ended early: something new has come up" in "\n".join(texts)) == ends


def test_a_note_that_says_nothing_new_is_not_kept(tmp_path, monkeypatch):
    texts = []
    _run(tmp_path, monkeypatch, [f"wait 50\n# state: {note}" for note in ("a=1", "a=1", "a=2", "a=2.")], texts=texts)
    assert [text.partition("# state: ")[2] for text in texts if text.startswith("wait 50")] == ["a=1", "", "a=2", ""]


def _belt(at=None):
    """Something red comes along, and stands at `at` now."""
    page = _page()
    if at:
        ImageDraw.Draw(page).rectangle((at - 20, 600, at + 20, 640), fill=250)
    return page


@pytest.mark.parametrize("comes, grips", [(400, True), (250, False)], ids=["it comes", "it stops before"])
def test_it_waits_for_what_comes_to_a_place_and_then_acts_at_once(tmp_path, monkeypatch, comes, grips):
    shows = [("press s 1300", 0.1 + n / 10, _belt(100 + 50 * n)) for n in range((comes - 100) // 50 + 1)]
    ran, _, _ = _run(tmp_path, monkeypatch, ["press s 1300\nwait 1500 400 620\npress space\ndrag 400 620 900 300"], shows, texts=(texts := []))
    assert ran == ["press s 1300", *["press space", "drag 400 620 900 300"] * grips]
    assert ("`press space` and the lines after it were NOT carried out: nothing has come there" in "\n".join(texts)) != grips


def _symbol(shape=None):
    """Two symbols on a tile that look the same in their middle."""
    page = _page()
    draw = ImageDraw.Draw(page)
    if shape:
        draw.rectangle((450, 560, 550, 660), fill=240)
        draw.ellipse((470, 580, 530, 640), fill=20) if shape == "circle" else draw.rectangle((470, 595, 530, 625), fill=20)
    return page


@pytest.mark.parametrize("reply, ends", [
    (f"{_THEME}\nwait 2500 500 610", True),
    (f"{_THEME}\nwait 2500 500 610\npress space", False),  # what follows needs it just there
], ids=["the last line", "before another command"])
def test_another_symbol_with_the_same_middle_is_something_new_there(tmp_path, monkeypatch, reply, ends):
    started = time.monotonic()
    ran, _, _ = _run(tmp_path, monkeypatch, [reply], [(_THEME, 0.02, _symbol("bar"))], first=_symbol("circle"), texts=(texts := []), mode="deep")
    assert (time.monotonic() - started < 2.0 and "nothing has changed there" not in "\n".join(texts)) == ends


@pytest.mark.parametrize("wait, ends", [("wait 2500 500 610", True), ("wait 2500 500 610 green", False)], ids=["any change", "a colour"])
def test_a_wait_for_a_place_is_over_when_another_page_has_come_up(tmp_path, monkeypatch, wait, ends):
    other = Image.new("RGB", (_W, _H), "white")
    other.paste("black", (0, 0, _W // 2, _H // 2))
    texts, began = [], time.time()
    monkeypatch.setattr(SkyDiveRuntime, "_passed", lambda self: [ScreenFrame(_jpeg(other), _W, _H, ts=began + 0.5)] if time.time() >= began + 0.5 else [])
    _run(tmp_path, monkeypatch, [wait], [("nothing", 0, _page())], texts=texts, mode="deep")
    assert ("ended early: something new has come up" in "\n".join(texts)) == ends


def test_a_place_to_wait_for_is_two_numbers():
    assert parse_action_line("wait 3000 640 300").args == {"ms": 3000, "x": 640, "y": 300}
    assert parse_action_line("wait 3000 640 300 green").args == {"ms": 3000, "x": 640, "y": 300, "colour": [0, 128, 0]}
    assert [parse_action_line(f"wait 90000{at}").args["ms"] for at in ("", " 640 300")] == [10000, 60000]
    assert parse_action_line("wait 500 for it").args == parse_action_line("wait 500").args == {"ms": 500}


@pytest.mark.parametrize("between, told", [(_page(0), True), (None, False)], ids=["the next of its kind", "nothing has happened"])
def test_it_is_told_that_the_same_picture_has_come_anew(tmp_path, monkeypatch, between, told):
    monkeypatch.setattr(SkyDiveRuntime, "_passed", lambda self: [ScreenFrame(_jpeg(between), _W, _H, ts=time.time())] if between else [])
    _run(tmp_path, monkeypatch, [_THEME], texts=(texts := []))
    assert ("looks as before again" in "\n".join(texts)) == told


@pytest.mark.parametrize("turns, goes", [((50, 206, 150), True), ((250, 120, 30), False)], ids=["the colour", "another one first"])
@pytest.mark.parametrize("where", ["302 620", "320 590"], ids=["a ring", "a thin line"])
def test_it_waits_for_a_colour(tmp_path, monkeypatch, turns, goes, where):
    def light(colour):
        page = _page().convert("RGB")
        ImageDraw.Draw(page).ellipse((300, 600, 340, 640), outline=colour, width=5)
        ImageDraw.Draw(page).line((320, 570, 320, 600), fill=colour, width=2)
        return page

    ran, _, _ = _run(tmp_path, monkeypatch, [f"press s 1300\nwait 800 {where} green\npress space"], [("press s 1300", 0.3, light(turns))], first=light((33, 204, 229)))
    assert ran == ["press s 1300", *["press space"] * goes]


@pytest.mark.parametrize("line", ["follow 640 444", 'when "now" follow 640 444'])
def test_what_moves_is_looked_for_as_the_model_saw_it(tmp_path, monkeypatch, line):
    """The click before has started the film, so it is no longer where it was."""
    pictures, carry_out, order = [], SkyDiveRuntime._carry_out, Standing.order

    async def acts(self, cmd, frame, *acted):
        pictures.append((cmd.verb, frame and frame.seq))
        result = await carry_out(self, cmd, frame, *acted)
        if cmd.verb == "click":
            self._latest_frame = replace(frame, seq=frame.seq + 50)  # the live screen goes on
        return result

    monkeypatch.setattr(SkyDiveRuntime, "_carry_out", acts)
    monkeypatch.setattr(Standing, "order", lambda self, cmd, frame: pictures.append((cmd.verb, frame.seq)) or order(self, cmd, frame))
    _run(tmp_path, monkeypatch, [f"click 464 166\nwait 100\n{line}"], [("click 464 166", 0.02, _page(60))], moves=True, mode="deep")
    assert [verb for verb, _seq in pictures[:2]] == ["click", line.split()[0]] and pictures[0][1] == pictures[1][1]


@pytest.mark.parametrize("held, goes", [("press w 900", True), ("press pagedown 900", False)], ids=["an arm is moved", "a page is scrolled"])
def test_a_drag_after_a_held_key_is_for_what_is_steered(tmp_path, monkeypatch, held, goes):
    ran, _, _ = _run(tmp_path, monkeypatch, [f"{held}\ndrag 600 240 774 500"], [(held, 0.02, _page(60))])
    assert ran == [held, *["drag 600 240 774 500"] * goes]


def _before_it(monkeypatch):
    """The glance beside a command is always from before it, as on a real screen."""
    small = _page().resize((_W // 2, _H // 2), Image.Resampling.NEAREST)
    monkeypatch.setattr(SkyDiveRuntime, "_at_click", lambda self, looked=None: asyncio.create_task(asyncio.sleep(0, small)))


def _when(monkeypatch):
    at = []
    monkeypatch.setattr(SkyDiveRuntime, "_carry_out", lambda self, cmd, frame, *acted: at.append(time.monotonic()) or carry_out(self, cmd, frame, *acted))
    return at


@pytest.mark.parametrize("line, least, most", [
    ("click 320 320", 0.0, 0.5), ("drag 100 100 320 320", 0.0, 0.5), ("double_click 320 320", 0.0, 0.5),
    ("press s 600", 0.85, 1.4),  # the key may have moved the whole view, so that alone ends nothing early
])
def test_what_has_come_right_with_the_command_has_come(tmp_path, monkeypatch, line, least, most):
    """It was there before the first look at the place."""
    _before_it(monkeypatch)
    at = _when(monkeypatch)
    ran, _, _ = _run(tmp_path, monkeypatch, [f"{line}\nwait 900 400 620\npress space"], [(line, 0.0, _belt(400))], mode="deep")
    assert ran == [line, "press space"] and least <= at[1] - at[0] <= most, at


@pytest.mark.parametrize("second, shows, least, most", [
    ("400 620", [(0.3, 400), (1.1, 700)], 1.05, 1.7),  # first "get ready" there, then "go"
    ("700 620", [(0.0, None)], 0.0, 0.5),  # two things that have both come right with the click
], ids=["the same place again", "another place"])
def test_a_second_wait_after_a_click(tmp_path, monkeypatch, second, shows, least, most):
    _before_it(monkeypatch)
    at, both = _when(monkeypatch), _belt(400)
    ImageDraw.Draw(both).rectangle((680, 600, 720, 640), fill=250)
    ran, _, _ = _run(tmp_path, monkeypatch, [f"click 320 320\nwait 2500 400 620\nwait 2500 {second}\npress space"],
                     [("click 320 320", after, _belt(x) if x else both) for after, x in shows], mode="deep")
    assert ran == ["click 320 320", "press space"] and least <= at[1] - at[0] <= most, at


def test_a_button_that_only_darkens_under_the_mouse_has_not_come_yet(tmp_path, monkeypatch):
    def button(fill):
        page = _page()
        ImageDraw.Draw(page).rectangle((300, 600, 500, 660), fill=fill)
        return page

    _before_it(monkeypatch)
    at, line = _when(monkeypatch), "click 400 630"
    _run(tmp_path, monkeypatch, [f"{line}\nwait 2500 400 630\nclick 404 630"], [(line, 0.0, button(90)), (line, 0.8, button(250))], mode="deep")
    assert 0.75 <= at[1] - at[0] <= 1.5, at


def test_a_button_that_is_let_go_does_not_hide_that_nothing_has_come(tmp_path, monkeypatch):
    ran, _, _ = _run(tmp_path, monkeypatch, ["mouse_down 5 5\nwait 300 400 620 green\nmouse_up 9 9\npress space"], [("mouse_up 9 9", 9, _page())], texts=(texts := []))
    assert ran == ["mouse_down 5 5", "mouse_up 9 9"] and "`press space` and the lines after it were NOT carried out" in "\n".join(texts)


def test_an_unknown_colour_is_told_and_nothing_goes_on(tmp_path, monkeypatch):
    ran, _, _ = _run(tmp_path, monkeypatch, ["wait 900 400 620 greenish\npress space"], texts=(texts := []))
    assert ran == [] and "`greenish` is no colour" in "\n".join(texts)
    assert parse_action_line("wait 900 400 620 dark green").args["colour"] == [0, 100, 0]
    assert parse_action_line("wait 900 400 620 amber  # the lamp").args["colour"] == [255, 181, 71]
    assert "colour" not in parse_action_line("wait 900 400 620 # the lamp").args
    assert {str(parse_action_line(f"wait 900 400 620 {green}").args["colour"]) for green in ("#0f0", "#00ff00", "#00ff00ff")} == {"[0, 255, 0]"}


@pytest.mark.parametrize("line", ["wait 900 400 620 green # it's lit", "wait 900 400 620 green #it's lit", "wait 900 (400,620), green", "wait 900 [400, 620] green", "wait 900 (400,620),green"])
def test_a_place_and_a_colour_however_they_are_written(line):
    assert parse_action_line(line).args == {"ms": 900, "x": 400, "y": 620, "colour": [0, 128, 0]}


def test_a_remark_with_an_apostrophe_lets_go_too():
    assert parse_action_line("follow off  # it's caught").args == {}


def test_where_nothing_can_be_watched_it_waits_the_time(tmp_path, monkeypatch):
    async def blind(self, mode="L"):
        return None

    monkeypatch.setattr(SkyDiveRuntime, "_glance", blind)
    began = time.monotonic()
    ran, _, _ = _run(tmp_path, monkeypatch, ["wait 700 400 620\npress space"])
    assert ran == ["press space"] and time.monotonic() - began > 0.65


@pytest.mark.parametrize("first, then, least, most", [
    ("press s 100", "press w 100", 1.45, 1.9), ("press pagedown", "press pagedown", 1.45, 1.9),  # a way in a game, a slide show
    ("click 460 280", "click 462 282", 0.0, 1.1), ("press enter", "press enter", 0.0, 1.1),  # once the page has answered it goes on
])
def test_a_pause_before_another_command_is_kept_while_the_screen_moves(tmp_path, monkeypatch, first, then, least, most):
    at = []

    async def film(rt):
        for n in range(30):
            rt.push_live_stream_update(frame=ScreenFrame(_jpeg(_page()) + bytes([n]), _W, _H, seq=90 + n, ts=time.time(), bounds=(0, 0, _W, _H)))
            await asyncio.sleep(0.1)

    async def acts(self, cmd, frame, *acted):
        at.append(time.monotonic())
        if len(at) == 1:
            self._film = asyncio.create_task(film(self))
        return await carry_out(self, cmd, frame, *acted)

    monkeypatch.setattr(SkyDiveRuntime, "_carry_out", acts)
    _run(tmp_path, monkeypatch, [f"{first}\nwait 1500\n{then}"])
    assert least < at[1] - at[0] < most, at


def test_a_spinner_keeps_a_wait_going(tmp_path, monkeypatch):
    """It is too small for the app to tell of it."""
    def spins(nth):
        page = _page()
        ImageDraw.Draw(page).rectangle((300 + 4 * (nth % 5), 300, 303 + 4 * (nth % 5), 303), fill=250)  # 2 x 2 pixels of a glance
        return page

    def caret(nth):
        page = _page()
        ImageDraw.Draw(page).rectangle((300, 300, 301, 340), fill=250 if nth // 3 % 2 else 30)
        return page

    for of, least, most in ((spins, 1.45, 1.9), (caret, 0.5, 1.3), (None, 0.5, 1.3)):
        shows = [(_THEME, n / 10, of(n)) for n in range(18)] if of else []
        began = time.time()
        monkeypatch.setattr(SkyDiveRuntime, "_changed_at", lambda self, began=began: began + 0.3 if time.time() > began + 0.3 else 0.0)
        took = []
        monkeypatch.setattr(SkyDiveRuntime, "_wait_for_words", lambda self, *a, **k: _timed(wait_for_words(self, *a, **k), took))
        _run(tmp_path / str(of and of.__name__), monkeypatch, [f"{_THEME}\nwait 1500"], shows or [(_THEME, 0.0, _page(60))], mode="deep")
        assert least <= sum(took) <= most, took


def test_where_the_app_cannot_look_a_wait_is_not_cut_short(tmp_path, monkeypatch):
    began, took = time.time(), []
    monkeypatch.setattr(SkyDiveRuntime, "_changed_at", lambda self: began + 0.3 if time.time() > began + 0.3 else 0.0)
    monkeypatch.setattr(SkyDiveRuntime, "_wait_for_words", lambda self, *a, **k: _timed(wait_for_words(self, *a, **k), took))
    _run(tmp_path, monkeypatch, [f"{_THEME}\nwait 1500"], mode="deep")  # as on macOS, Linux or a phone: no glances
    assert sum(took) > 1.45, took


async def _timed(coro, took):
    began = time.monotonic()
    try:
        return await coro
    finally:
        took.append(time.monotonic() - began)


carry_out, wait_for_words = SkyDiveRuntime._carry_out, SkyDiveRuntime._wait_for_words


def test_a_shade_of_grey_is_a_colour_too():
    assert share_of([(250, 250, 250)], (255, 255, 255)) == 1
    assert share_of([(20, 20, 20), (250, 250, 250), (250, 0, 0)], (0, 0, 0)) == pytest.approx(1 / 3)


def test_only_windows_is_told_of_places_to_wait_for_and_of_orders():
    """Nothing else can look at the screen so often."""
    windows, android = build_system_prompt("windows"), build_system_prompt("android")
    for words in ("[COLOUR]", "every MS COMMAND"):
        assert words in windows and words not in android, words


def test_the_colour_to_leave_out_reaches_the_app_and_a_word_that_is_none_is_told(tmp_path):
    from test_played_sound import _LLM, _runtime

    from skydive_agent.api.skydive_session import translate_command_to_skydive

    cmd = parse_action_line("rhythm 90 860 d=410 f=470 skip=light blue")
    line, _ = translate_command_to_skydive(cmd, ScreenFrame(b"", 1000, 1000, bounds=(0, 0, 1000, 1000)), display_id=0, coord_space="pixel")
    assert parse_action_line(line).args["skip"] == cmd.args["skip"] == [173, 216, 230]
    llm = _LLM(["rhythm 90 860 d=410 f=470 skip=foo\n"])
    asyncio.run(_runtime(tmp_path, llm).submit_text("play the song", wait=True))
    assert "`foo` is no colour" in llm.texts[1]


@pytest.mark.parametrize("mode, plans, told", [("deep", [7, 9], True), ("fast", [2, 4], False)], ids=["the model that plans acts itself", "another model plans"])
def test_what_comes_again_and_looks_the_same_is_told_before_the_planner_is_asked(tmp_path, monkeypatch, mode, plans, told):
    """In a row of things to sort, the next one may look just like the last: the planner's pause of 5 to 8 s would lose the round."""
    steps = [_THEME] * (7 if mode == "deep" else 2) + [_NEXT, 'done "ok"']
    _, _, asked = _run(tmp_path, monkeypatch, steps, texts=(texts := []), mode=mode)
    assert ("You are doing the same again and again" in "\n".join(texts)) == told and asked == plans, asked


@pytest.mark.parametrize("fails", [("press s", "press d"), ("press s",)], ids=["again", "once"])
def test_it_thinks_about_what_keeps_failing_beside_the_task(tmp_path, monkeypatch, fails):
    plan, asked, texts = _AI.reflect_low_thinking, [], []

    async def reflect(self, messages):
        if '"instead"' not in str(messages[-1]["content"]):
            return await plan(self, messages)
        asked.append(len(self.seen))
        await asyncio.sleep(0.1)
        return LLMCallResult(content=json.dumps({"cause": "The jaws stand across the belt.", "instead": "Turn them first."}), elapsed_ms=1.0)

    monkeypatch.setattr(_AI, "reflect_low_thinking", reflect)
    ran, _, _ = _run(tmp_path, monkeypatch, ["press s", "press d", "press a\nwait 300", "press e", "press f"], fails=fails, mode="deep", texts=texts)
    assert ran == ["press s", "press d", "press a", "press e", "press f"]  # which goes on meanwhile
    told = [n for n, text in enumerate(texts) if "The jaws stand across the belt. Instead: Turn them first." in text]
    assert (len(asked), len(told)) == ((1, 1) if len(fails) > 1 else (0, 0))
