"""Passwords and card numbers are painted over, also while a page moves. The windows, their fields and the time are made up here."""
import asyncio
import ctypes
import io
import itertools
import json
import queue
import sys
import threading
import time
import types
from ctypes import wintypes
from pathlib import Path

import pytest
import websockets
from PIL import Image, ImageDraw

from skydive_agent.actions import secret_cover, uia
from skydive_agent.actions import windows_executor as win
from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.actions.uia import Control, Window
from skydive_agent.agent import SkyDiveRuntime, prompts
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.types import ScreenFrame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "windows"))
import miniskydive_win  # noqa: E402

SCREEN = (0, 0, 400, 300)
PINK, BLACK = (255, 0, 255), (0, 0, 0)
PAGE = Control("page", "text", "Shop", (0, 20, 400, 280), True, False)


def _field(y=100, x=50, name="pw", **more):
    return Control(name, "field", name, (x, y, 200, 20), True, True, **more)


@pytest.fixture
def screen(monkeypatch):
    """Window 1 is all of the screen. `shown(t)`: what is there at a time, `told(t)`: the fields Windows knows of, None = no answer."""
    s = types.SimpleNamespace(now=100.0, windows=[Window(1, 1, SCREEN)], asked=0, shown=lambda t: _page(100), told=lambda t: [_field(), PAGE],
                              solid=lambda handle: True)

    def sleep(seconds):
        s.now += seconds

    def read(window, budget_s):
        s.asked += 1
        s.now += 0.02
        return s.told(s.now) if window.handle == 1 else []

    def look():
        s.now += 0.02
        return secret_cover.cover(lambda: s.shown(s.now), lambda full: full, SCREEN)

    s.look = look
    monkeypatch.setattr(secret_cover, "time", types.SimpleNamespace(monotonic=lambda: s.now, sleep=sleep))
    monkeypatch.setattr(secret_cover, "_seen", {})
    monkeypatch.setattr(secret_cover, "_windows", lambda display: s.windows)
    monkeypatch.setattr(secret_cover, "_solid", lambda handle: s.solid(handle))
    monkeypatch.setattr(secret_cover, "_wake", lambda windows, found: False)
    monkeypatch.setattr(secret_cover, "_read", read)
    return s


def _page(y, x=50):
    """Lines of text and a field with something pink in it, whose top is at `y`."""
    im = Image.new("RGB", SCREEN[2:], "white")
    draw = ImageDraw.Draw(im)
    for line in range(-20, 40):
        draw.text((50, y + 30 * line + 5), f"Line {line} of the page", fill="black")
    draw.rectangle((x, y, x + 199, y + 19), fill=PINK, outline="grey")
    draw.rectangle((0, 0, 400, 19), fill="silver")
    return im


def _count(im, color):
    return dict((c, n) for n, c in im.getcolors(1 << 20)).get(color, 0)


@pytest.mark.parametrize("text, secret", [
    ("4111111111111111", True), ("5555 5555 5555 4444", True), ("3782-822463-10005", True), ("card: 4111 1111 1111 1111 12/29", True),
    ("6212 3456 7890 0000 003", True), ("4111111111111112", False), ("1735430400000000", False), ("+82 10 1234 5678", False),
    ("https://shop.example/order/4111111111111111", False), ("2200 1234 5678 9019", True), ("2223 0031 2200 3222", True),
    ("3056 930902 5904", True), ("354190023896443", False), ("2025122912345674", False), ("20251229123455", False), ("41111111111111111111111", False), ("", False)])
def test_a_card_number_is_told_from_other_digits(text, secret):
    assert uia._card_number(text) is secret


@pytest.mark.parametrize("name, value, secret", [
    ("Card number", "4000", True), ("CVC", "123", True), ("카드번호", "12", True), ("비밀번호 확인", "abc", True), ("验证码", "8841", True),
    ("Password", "abc", True), ("PIN", "1234", True), ("memo", "4111 1111 1111 1111", True), ("Card number", "", False),
    ("Shipping", "abc", False), ("Opinion", "good", False), ("Discard", "1", False), ("Search", "password", False),
    ("새 암호 확인", "abc", True), ("암호화 키", "abc", True), ("user_password", "abc", True), ("암호화폐 검색", "비트코인", False), ("암호화 방식", "AES-256", False),
    ("비밀번호 찾기 이메일", "a@b.c", False), ("密码学 搜索", "RSA", False), ("Message #password-reset", "hi", False), ("reset_password.py", "x = 1", False),
    ("Password length", "16", False)])
def test_what_a_field_holds_is_not_told_if_it_is_secret(name, value, secret):
    reader = uia._Reader.__new__(uia._Reader)
    has = {uia._TYPE: uia._FIELD, uia._NAME: name, uia._VALUE: value, uia._BOUNDS: (1.0, 2.0, 30.0, 4.0), uia._RUNTIME_ID: (1, 2)}
    reader._get = lambda element, prop: has.get(prop)
    control = reader._control(object(), 7)
    assert (control.password, control.value) == (secret, "" if secret else value)


def test_a_window_that_tells_only_a_part_loses_no_field(screen):
    """Such as one that is slow while it opens."""
    screen.told = lambda t: uia.Late()
    for _ in range(6):
        screen.look()
        screen.now += 1
    screen.told = lambda t: [_field(), PAGE]
    assert not _count(screen.look(), PINK)
    typed = _page(100)
    typed.paste(BLACK, (60, 105, 99, 115))
    screen.told, screen.shown = lambda t: uia.Late(), lambda t: typed
    assert not _count(screen.look(), PINK)


def test_a_secret_is_black_and_the_rest_is_as_it_was(screen):
    im = screen.look()
    assert not _count(im, PINK) and im.getpixel((150, 110)) == BLACK
    assert im.crop((0, 130, 400, 300)).tobytes() == _page(100).crop((0, 130, 400, 300)).tobytes()
    for _ in range(2):  # what Windows tells is sure once the page has been the same for a while
        screen.now += 5
        screen.look()
    asked = screen.asked
    assert screen.look().tobytes() == im.tobytes() and screen.asked == asked  # nothing has changed, so nobody is asked


@pytest.mark.parametrize("every", [0.5, 1.7])
@pytest.mark.parametrize("wait", [0.02, 0.1, 0.2, 0.3, 0.45, 0.6])
@pytest.mark.parametrize("last_s", [0.0, 0.25, 0.9])
def test_no_secret_shows_while_a_page_is_scrolled(screen, every, wait, last_s):
    """As in Chrome: the places are told every half second, however long the page has been moving. On a slow PC it is still less often."""
    screen.look()
    began = screen.now

    def top(t):
        return round(100 + 90 * (min(1.0, (t - began) / last_s) if last_s else t > began))

    screen.shown = lambda t: _page(top(t))
    screen.told = lambda t: [_field(top(began + (t - began) // every * every)), PAGE]
    screen.now += wait
    while screen.now < began + 2.5:
        before = screen.now
        im = screen.look()
        assert not _count(im, PINK) and _count(im, BLACK) < 9000  # only the field
        assert screen.now - before < 0.1  # nobody waits
        screen.now += 0.1
    assert im.getpixel((150, 200)) == BLACK


def test_without_text_to_go_by_time_tells(screen):
    def blank(y):
        im = Image.new("RGB", SCREEN[2:], "white")
        ImageDraw.Draw(im).rectangle((50, y, 249, y + 19), fill=PINK)
        return im

    screen.shown = lambda t: blank(100)
    screen.look()
    began = screen.now
    screen.shown = lambda t: blank(190)
    screen.told = lambda t: [_field(190 if t > began + 0.5 else 100), PAGE]
    im = screen.look()
    assert not _count(im, PINK) and _count(im, BLACK) < 9000 and screen.now - began > 0.5


def test_what_windows_tells_late_is_still_heard(screen):
    began = screen.now
    screen.told = lambda t: [_field(), PAGE] if t > began + 0.5 else [PAGE]
    assert _count(screen.look(), PINK)  # nobody knows yet
    screen.now += 10
    assert not _count(screen.look(), PINK)  # though the picture is the same


def test_a_place_that_was_told_too_late_is_put_right(screen):
    def blank(y):
        im = Image.new("RGB", SCREEN[2:], "white")
        ImageDraw.Draw(im).rectangle((50, y, 249, y + 19), fill=PINK)
        return im

    screen.shown = lambda t: blank(100)
    screen.look()
    began = screen.now
    screen.shown, screen.told = lambda t: blank(190), lambda t: [_field(190 if t > began + 1 else 100), PAGE]
    screen.look()
    screen.now += 10
    assert not _count(screen.look(), PINK)


def test_a_page_is_scrolled_behind_another_window(screen):
    def shown(y):
        im = _page(y)
        im.paste("lime", (0, 60, 400, 150))
        return im

    screen.windows = [Window(2, 2, (0, 60, 400, 90)), Window(1, 1, SCREEN)]
    screen.shown = lambda t: shown(100)  # hidden by the other window
    screen.look()
    screen.shown = lambda t: shown(190)
    im = screen.look()  # Windows still tells the old place
    assert not _count(im, PINK) and _count(im, (0, 255, 0)) == 400 * 90


def test_how_far_a_page_was_scrolled():
    def lines(texts, skip=0, box=None):
        im = Image.new("RGB", (120, 300), "white")
        for i, text in enumerate(texts):
            ImageDraw.Draw(im).text((5, 20 * i - skip), text, fill="black")
        if box:
            im.paste(*box)
        return im

    texts, header = [f"{i * 7919 % 1000} {i}" for i in range(40)], ("navy", (0, 0, 120, 30))
    scrolled = secret_cover._scrolled
    assert scrolled(lines(texts), lines(texts, 73), 100, 120, []) == -73 and scrolled(lines(texts, 73), lines(texts), 100, 120, []) == 73
    assert scrolled(lines(texts, 0, header), lines(texts, 40, header), 100, 120, []) == -40  # the header stays
    assert scrolled(lines(texts), lines(texts, 0, ("red", (0, 102, 120, 118))), 100, 120, []) == 0  # something typed into the field
    assert scrolled(lines(["same"] * 40), lines(["same"] * 40, 30), 100, 120, []) is None
    assert scrolled(lines(texts), lines(texts[::-1]), 100, 120, []) is None
    # Only the part with the field was scrolled
    part = lines(texts)
    part.paste(lines(texts, 7).crop((0, 60, 120, 160)), (0, 60))
    assert scrolled(lines(texts), part, 100, 120, []) is None
    field = "red", (0, 100, 120, 120)
    assert scrolled(lines(texts[:3], 0, field), lines(texts[:3]), 100, 120, []) is None  # it has gone, and nothing else tells where
    assert scrolled(lines(texts[:5], 0, field), lines(texts[:5] + [""] * 3 + texts[8:]), 100, 120, []) is None  # only a header has stayed
    frame = "black", (0, 299, 120, 300)
    one, two = lines(texts[:5], 0, field), lines(texts[:5], 0, ("red", (0, 180, 120, 200)))
    one.paste(*frame)
    two.paste(*frame)
    assert scrolled(one, two, 100, 120, []) is None  # and the edge of the window


def test_a_field_scrolled_in_is_hidden(screen):
    screen.shown, screen.told = lambda t: _page(400), lambda t: [_field(400, shown=False), PAGE]
    assert not _count(screen.look(), PINK)
    began = screen.now
    screen.shown = lambda t: _page(100)
    screen.told = lambda t: [_field(100) if t > began + 0.5 else _field(400, shown=False), PAGE]
    assert not _count(screen.look(), PINK)


def test_a_page_that_was_left_is_hidden_while_it_can_still_be_seen(screen):
    screen.look()
    screen.told = lambda t: [PAGE]
    screen.shown = lambda t: ImageDraw.Draw(im := _page(100)).point((5, 5), "red") or im
    assert not _count(screen.look(), PINK)


def test_a_window_on_top_is_not_painted_over(screen):
    def with_a_small_one(t):
        im = _page(100)
        im.paste("lime", (150, 90, 210, 150))
        return im

    screen.windows, screen.shown = [Window(2, 2, (150, 90, 60, 60)), Window(1, 1, SCREEN)], with_a_small_one
    im = screen.look()
    assert not _count(im, PINK) and im.getpixel((60, 110)) == BLACK and im.getpixel((180, 110)) == (0, 255, 0)
    screen.solid = lambda handle: handle != 2  # what is behind can be seen through it
    assert screen.look().getpixel((180, 110)) == BLACK


def test_a_window_that_does_not_tell_is_asked_again(screen):
    screen.told = lambda t: None
    assert _count(screen.look(), PINK)  # as if nothing were hidden
    asked, screen.told = screen.asked, lambda t: [_field(), PAGE]
    assert not _count(screen.look(), PINK) and screen.asked > asked


def test_whatever_fails_there_is_a_picture_and_no_secret_in_the_log(screen, monkeypatch, capsys):
    monkeypatch.setattr(secret_cover, "_windows", lambda display: 1 / 0)
    assert screen.look().size == SCREEN[2:]
    assert "ZeroDivisionError" in capsys.readouterr().out


def test_an_error_costs_one_picture(screen):
    secret_cover._seen[SCREEN] = {1: "nothing that can be compared with"}
    assert _count(screen.look(), PINK) and not _count(screen.look(), PINK)


@pytest.mark.parametrize("x", [-9999, 9999])
def test_a_field_that_lies_outside_of_the_display_does_not_harm_the_others(screen, capsys, x):
    screen.told = lambda t: [_field(name="card"), _field(x=x, shown=False), PAGE]
    screen.look()
    screen.shown = lambda t: _page(100).transpose(Image.Transpose.FLIP_TOP_BOTTOM) if screen.now > 110 else _page(100)
    screen.told = lambda t: [_field(180, name="card"), _field(180, x, shown=False), PAGE]  # other rows of text: the pixels do not say how far it has gone
    screen.now = 120
    for _ in range(2):
        assert not _count(screen.look(), PINK)
    assert not capsys.readouterr().out


def test_a_field_that_slides_out_is_hidden_while_it_can_still_be_seen(screen):
    screen.look()
    began = screen.now
    ImageDraw.Draw(another := Image.new("RGB", SCREEN[2:], "white")).rectangle((50, 100, 249, 119), fill="lime")
    screen.shown = lambda t: another if t < began + 0.3 else _page(100, 500)
    screen.told = lambda t: [_field() if t < began + 0.4 else _field(x=500, shown=False), PAGE]
    assert screen.look().getpixel((150, 110)) == BLACK


def test_a_moving_background_does_not_hide_the_page(screen):
    """Everything around the field moves all the time, but the page is not scrolled."""
    def form(letters):
        im = Image.effect_noise(SCREEN[2:], 90).point(lambda v: 64 + v // 2).convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.rectangle((50, 100, 249, 119), fill=PINK, outline="grey")
        draw.text((55, 104), "*" * letters, fill="black")
        return im

    screen.shown = lambda t: form(0)
    screen.look()
    screen.shown = lambda t: form(8)
    screen.look()
    for _ in range(4):
        screen.now += 1
        before, im = screen.now, screen.look()
        assert not _count(im, PINK) and _count(im, BLACK) < 9000 and screen.now - before < 0.1  # nobody waits
    # The same once the field has been scrolled out of sight
    screen.shown = lambda t: Image.effect_noise(SCREEN[2:], 90).point(lambda v: 64 + v // 2).convert("RGB")
    screen.told = lambda t: [_field(500, shown=False), PAGE]
    assert not _count(screen.look(), BLACK)


@pytest.mark.parametrize("title", ["", "Shop of everything, with a long name"])
@pytest.mark.parametrize("wait", [0.02, 0.1, 0.2])
def test_a_field_that_goes_under_a_header_is_hidden_until_it_is_there(screen, title, wait):
    """The header stays where it is, and the page is nearly blank. So the pixels say little."""
    def shown(y):
        im = Image.new("RGB", SCREEN[2:], "white")
        draw = ImageDraw.Draw(im)
        draw.rectangle((50, y, 249, y + 19), fill="white", outline="grey")
        draw.rectangle((55, y + 5, 200, y + 14), fill=PINK)
        draw.rectangle((0, 0, 399, 59), fill="silver")
        draw.text((60, 20), title, fill="black")
        return im

    page = Control("page", "text", "Shop", SCREEN, True, False)
    screen.shown, screen.told = lambda t: shown(200), lambda t: [_field(200), page]
    screen.look()
    screen.now += 5
    screen.look()
    began = screen.now

    def top(t):
        return round(200 - 180 * max(0.0, min(1.0, (t - began) / 0.4)))

    screen.shown, screen.told = lambda t: shown(top(t)), lambda t: [_field(top(began + (t - began) // 0.5 * 0.5)), page]
    screen.now += wait
    assert not _count(screen.look(), PINK)


def test_a_field_that_comes_out_from_under_a_header_is_hidden(screen):
    """While it is under it, its old place looks as if nothing had moved."""
    def shown(y):
        im = _page(y)
        im.paste("silver", (0, 0, 400, 60))
        return im

    for y in (100, 30, 100):
        began, last = screen.now, 130 - y if y != 100 else 100 if screen.asked == 0 else 30
        screen.shown = lambda t, y=y: shown(y)
        screen.told = lambda t, y=y, last=last, began=began: [_field(y if t > began + 0.5 else last), PAGE]
        for _ in range(8):
            assert not _count(screen.look(), PINK)
            screen.now += 0.1


@pytest.mark.parametrize("from_x, slides", [(50, False), (500, True), (-9999, False)])
@pytest.mark.parametrize("wait", [0.02, 0.2])
def test_a_field_that_is_opened_or_slides_in_is_hidden(screen, from_x, slides, wait):
    """Its page is not scrolled, so everything else stays where it is."""
    def shown(x):
        return _page(100, x) if x else (im := _page(100, 500), im.paste("white", (0, 95, 400, 125)))[0]

    screen.shown, screen.told = lambda t: shown(from_x if slides else 0), lambda t: [_field(x=from_x, shown=False), PAGE]
    for _ in range(2):
        screen.look()
        screen.now += 5
    began = screen.now
    screen.shown = lambda t: shown(round(500 - 450 * min(1.0, (t - began) / 0.3)) if slides else 50)
    screen.told = lambda t: [_field() if t > began + 0.5 else _field(x=from_x, shown=False), PAGE]
    screen.now += wait
    for _ in range(4):
        assert not _count(screen.look(), PINK)
        screen.now += 0.3


def test_a_panel_that_is_still_opening_is_hidden_though_windows_does_not_tell_yet(screen):
    def shown(rows):
        im = _page(100)
        im.paste("white", (0, 100 + rows, 400, 125))
        return im

    screen.shown, screen.told = lambda t: shown(0), lambda t: [_field(shown=False), PAGE]
    screen.look()
    began = screen.now
    screen.shown = lambda t: shown(round(20 * min(1.0, (t - began) / 0.9)))
    screen.now += 0.2
    assert not _count(screen.look(), PINK)


def test_what_changes_in_front_of_a_window_is_no_change_of_it(screen):
    def shown(t):
        im = _page(100)
        im.paste("lime", (0, 150, 400, 300))
        ImageDraw.Draw(im).text((10, 200), f"{t:.2f}", fill="black")
        return im

    screen.windows, screen.shown = [Window(2, 2, (0, 150, 400, 150)), Window(1, 1, SCREEN)], shown
    for _ in range(3):
        screen.look()
        screen.now += 5
    asked = screen.asked
    assert not _count(screen.look(), PINK) and screen.asked == asked + 1  # only the one in front
    screen.windows, screen.shown = screen.windows[1:], lambda t: _page(170)
    screen.told = lambda t: [_field(170), PAGE]
    assert not _count(screen.look(), PINK) and screen.asked == asked + 2  # what was behind it is new


def test_pictures_of_a_monitor_that_is_gone_are_not_kept(screen, monkeypatch):
    monkeypatch.setattr(win, "get_windows_monitors", lambda: [win.WindowsMonitor(SCREEN, SCREEN), win.WindowsMonitor((400, 0, 9, 9), SCREEN)])
    secret_cover._seen.update({(0, 0, 640, 480): {}, (400, 0, 9, 9): {}})
    screen.look()
    assert set(secret_cover._seen) == {SCREEN, (400, 0, 9, 9)}


def test_two_agents_look_in_turn_and_neither_has_to_wait(screen, monkeypatch):
    """On the AI's own screen each sees the windows of the other greyed out."""
    def grey(box):
        return lambda im: im.paste("grey", box) or im

    monkeypatch.setenv("MINISKYDIVE_ALLOW_MSS_SIM", "1")
    monkeypatch.setattr(win, "enable_windows_dpi_awareness", lambda: None)
    monkeypatch.setattr(win, "_display", lambda bounds: SCREEN)
    monkeypatch.setattr(win, "_grab_without_overlays", lambda bounds: _page(100))
    for turn in range(6):
        before = screen.now
        shot = win.capture_windows_screen(jpeg_quality=95, edit=grey((0, 0, 400, 90) if turn % 2 else (0, 90, 400, 300)))
        field = Image.open(io.BytesIO(shot.jpeg_bytes)).getpixel((150, 110))
        assert max(field) < 20 if turn % 2 else min(field) > 100
        assert screen.now - before < 0.1
        screen.now += 1


@pytest.fixture
def answers(monkeypatch):
    """The real way to Windows with a made-up reader: after how many seconds a window tells what. Each has a sixth of the screen."""
    told = {}

    def read(windows, typed, until, rows):
        seconds, found = told[windows[0]]
        if time.monotonic() > until:
            return uia.Late()
        time.sleep(seconds)
        return found() if callable(found) else found

    monkeypatch.setattr(uia, "_reader", types.SimpleNamespace(read=read))
    for name, value in {"_seen": {}, "_slow": {}, "_pageless": set(), "_solid": lambda handle: True, "_class": lambda window: "Some",
                        "_windows": lambda display: [Window(n, n, (0, 50 * (n - 1), 400, 50)) for n in sorted(told)]}.items():
        monkeypatch.setattr(secret_cover, name, value)
    yield told
    uia.settle(10)  # or the next test would find it busy


_changes = itertools.count()


def _look_again():
    """Something changes in every window. There is a secret in the lowest one."""
    def take():
        change, im = str(next(_changes)), Image.new("RGB", SCREEN[2:], "white")
        for n in range(6):
            ImageDraw.Draw(im).text((300, 50 * n + 10), change, fill="black")
        im.paste(PINK, (50, 260, 250, 280))
        return im

    return secret_cover.cover(take, lambda full: full, SCREEN)


on_windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


@on_windows
def test_one_slow_program_is_not_the_fault_of_the_others(answers):
    answers.update({1: (0.8, []), 6: (0, [_field(260)])})
    for _ in range(2):
        _look_again()  # the second time Windows is still busy with the slow one
    assert 6 not in secret_cover._slow
    uia.settle(5)
    assert not _count(_look_again(), PINK)


@on_windows
def test_a_window_that_was_never_asked_comes_first(answers):
    answers.update({n: (0.07, []) for n in range(1, 6)} | {6: (0, [_field(260)])})  # together more than there is time for
    _look_again()
    assert not _count(_look_again(), PINK)


@on_windows
def test_a_window_for_which_there_was_no_time_left_comes_first_the_next_time(answers):
    """And does not count as slow, or the big one would always be asked before it."""
    answers.update({1: (0.285, []), 6: (0, [_field(260)])})
    _look_again()
    assert not _count(_look_again(), PINK) and 6 not in secret_cover._slow


@on_windows
def test_a_question_of_our_own_is_waited_for_but_not_one_that_hangs(answers):
    answers[6] = 0, [_field(260)]
    uia._pool.submit(time.sleep, 0.4)  # such as reading all the controls of a large page
    assert not _count(_look_again(), PINK) and not secret_cover._slow
    assert uia._ask(lambda reader: time.sleep(1.5), 0.01) is None
    began = time.monotonic()
    _look_again()
    assert time.monotonic() - began < 0.7


@on_windows
def test_a_window_that_changed_while_it_was_read_is_read_again_at_once(answers):
    """Such as the next page of a login."""
    told = iter([None, uia.Late()])
    answers[6] = 0, lambda: next(told, [_field(260)])
    assert not _count(_look_again(), PINK) and 6 not in secret_cover._slow


@on_windows
def test_a_second_try_without_enough_time_does_not_replace_what_the_first_has_told(answers):
    answers[6] = 0.18, uia.Late([_field(260)])
    assert not _count(_look_again(), PINK)


@on_windows
def test_a_window_that_tells_only_a_part_is_left_alone_for_a_while(answers):
    answers[6] = 0, uia.Late([_field(260)])
    assert not _count(_look_again(), PINK) and 6 in secret_cover._slow


@on_windows
def test_a_browser_is_waited_for_until_it_tells_its_page(answers, monkeypatch):
    monkeypatch.setattr(secret_cover, "_class", lambda window: "Chrome_WidgetWin_1")
    asked = []
    answers[6] = 0, lambda: asked.append(1) or ([_field(260), PAGE] if len(asked) > 2 else [])
    assert not _count(_look_again(), PINK)
    answers[5] = 0.8, []
    _look_again()  # No answer does not mean that there is no page in it
    assert 5 not in secret_cover._pageless


@on_windows
def test_new_browsers_and_a_slow_program_do_not_hold_up_a_picture(answers, monkeypatch):
    monkeypatch.setattr(secret_cover, "_class", lambda window: "Chrome_WidgetWin_1" if window.handle > 1 else "Some")
    answers.update({1: (1.5, [])} | {n: (0, []) for n in range(2, 6)})
    began = time.monotonic()
    _look_again()
    assert time.monotonic() - began < 1.3  # the brain sends an old picture if it takes longer than 1.8 s


@on_windows
def test_what_is_behind_a_window_that_is_left_out_of_pictures_is_not_hidden_by_it():
    user32 = ctypes.windll.user32
    user32.CreateWindowExW.restype = wintypes.HWND
    window = wintypes.HWND(user32.CreateWindowExW(0, "STATIC", None, 0, 0, 0, 9, 9, None, None, None, None))  # never shown
    try:
        assert secret_cover._solid(window.value)
        assert user32.SetWindowDisplayAffinity(window, 0x11) and not secret_cover._solid(window.value)  # WDA_EXCLUDEFROMCAPTURE
    finally:
        user32.DestroyWindow(window)


def test_nothing_is_looked_for_if_the_user_does_not_want_it(monkeypatch):
    monkeypatch.setenv("MINISKYDIVE_ALLOW_MSS_SIM", "1")
    monkeypatch.setattr(win, "enable_windows_dpi_awareness", lambda: None)
    monkeypatch.setattr(win, "_display", lambda bounds: SCREEN)
    monkeypatch.setattr(win, "_grab_without_overlays", lambda bounds: _page(100))
    asked = []
    monkeypatch.setattr(secret_cover, "cover", lambda take, shrink, display: asked.append(display) or shrink(take()))
    win.capture_windows_screen(hide_secrets=False)
    assert not asked
    win.capture_windows_screen()
    assert asked == [SCREEN]


@pytest.mark.parametrize("hide", [True, False])
def test_the_setting_reaches_every_capture_of_the_brain(monkeypatch, hide):
    from skydive_agent.agent import runtime
    from skydive_agent.api import skydive_session

    seen = []
    agent = types.SimpleNamespace(adb_serial="", adb_path="adb", hide_secrets=hide)
    fake = types.SimpleNamespace(cfg=types.SimpleNamespace(agent=agent), looks_at=None, _resolved_target=lambda: "windows")
    fake.runtime = fake
    for module in (runtime, skydive_session):
        monkeypatch.setattr(module, "capture_platform_screen", lambda **how: seen.append(how["hide_secrets"]))
    runtime.SkyDiveRuntime._capture_native_screen(fake, max_edge=640, jpeg_quality=50, seq=1)
    skydive_session.SkydiveAppSession._capture_local_target(fake, max_edge=640, jpeg_quality=50, seq=1)
    assert seen == [hide, hide]


def test_only_the_windows_prompt_speaks_of_black_boxes():
    assert "Black boxes" in build_system_prompt("windows")
    assert not any("Black boxes" in build_system_prompt(target) for target in ("macos", "linux", "android"))
    windows = build_system_prompt("windows")
    without = build_system_prompt("windows", hides_secrets=False)
    assert "Black boxes" not in without and len(windows) - len(without) == len(prompts._PLATFORM_PROMPT_PROFILES["windows"]["hidden"])
    assert all(build_system_prompt(target, hides_secrets=False) == build_system_prompt(target) for target in ("macos", "linux", "android"))


def test_the_ai_is_told_of_black_boxes_only_while_there_are_any(tmp_path):
    cfg = AppConfig()
    cfg.context.runs_dir, cfg.context.persistent_desktop_memory = str(tmp_path), False
    cfg.agent.device_target, cfg.agent.dry_run = "windows", True
    rt = SkyDiveRuntime(cfg, asr=MockASR(), executor=DryRunExecutor(), history=HistoryStore(tmp_path, session_id="s"))
    assert "Black boxes" in rt.memory.system_prompt
    cfg.agent.hide_secrets = False
    rt.sync_target_prompt()
    assert "Black boxes" not in rt.memory.system_prompt


def _sent(monkeypatch, client, capture, until):
    """What the app itself sends to the brain: how bright each of its pictures is. `capture` makes them, `until` ends it and may talk to the app."""
    sent = []

    def shot(*, hide_secrets=True, bounds=None, **_):
        jpeg = io.BytesIO()
        Image.new("RGB", (64, 36), (capture(hide_secrets),) * 3).save(jpeg, "JPEG")
        return ScreenFrame(jpeg.getvalue(), 64, 36, bounds=bounds)

    async def run():
        over = asyncio.Event()

        async def brain(ws):
            async def talk():
                await asyncio.wait_for(until(sent, ws), 6)
                over.set()

            talking = asyncio.create_task(talk())
            async for message in ws:
                if isinstance(message, bytes):
                    sent.append(Image.open(io.BytesIO(message[miniskydive_win.MEDIA_HEADER.size:])).convert("L").getpixel((9, 9)))
            await asyncio.gather(talking, return_exceptions=True)

        async with websockets.serve(brain, "127.0.0.1", 0) as server:
            client.ws_url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            app = asyncio.create_task(client._network_main())
            try:
                await asyncio.wait_for(over.wait(), 8)
            finally:
                client.stop_flag.set()
                app.cancel()
                await asyncio.gather(app, return_exceptions=True)

    monkeypatch.setattr(miniskydive_win, "capture_windows_screen", shot)
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    asyncio.run(run())
    return sent


@pytest.fixture
def client():
    c = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    c.stop_flag, c.live_on, c.ui_queue, c._rich_ui = threading.Event(), True, queue.Queue(), False
    c.screen_w, c.screen_h, c.max_edge, c.jpeg_quality = 1600, 900, 1280, 60
    c.executor = types.SimpleNamespace(let_go=lambda: None)
    c._hydrate_saved_settings_to_backend = c._sync_runtime_config_from_backend = lambda: None
    c._bar_monitor = lambda: SCREEN
    return c


def test_the_picture_from_before_hiding_was_turned_on_is_replaced(monkeypatch, client):
    client.live_on = client.hide_secrets = False  # the app sends one picture then, for a request that is typed

    async def until(sent, ws):
        while len(sent) < 1:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.6)
        client.hide_secrets = True
        while len(sent) < 2:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.6)

    first, second = _sent(monkeypatch, client, lambda hidden: 10 if hidden else 200, until)
    assert first > 150 > second


def test_a_picture_from_before_a_click_is_not_sent_after_the_one_from_after_it(monkeypatch, client):
    looking, after = threading.Event(), threading.Event()

    def capture(hidden):
        if hidden and not looking.is_set():  # The loop is still about to find out where secrets are, while the AI clicks
            looking.set()
            after.wait(5)
            return 10
        return 200

    async def until(sent, ws):
        await asyncio.to_thread(looking.wait, 5)
        await ws.send(json.dumps({"type": "media.frame.request", "data": {"request_id": "r"}}))
        while not sent:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.1)
        after.set()
        while len(sent) < 2:
            await asyncio.sleep(0.02)

    assert min(_sent(monkeypatch, client, capture, until)) > 150
