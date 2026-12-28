"""Passwords and card numbers are painted over, also while a page moves. The windows, their fields and the time are made up here."""
import types

import pytest
from PIL import Image, ImageDraw

from skydive_agent.actions import secret_cover, uia
from skydive_agent.actions import windows_executor as win
from skydive_agent.actions.uia import Control, Window
from skydive_agent.agent.prompts import build_system_prompt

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
    ("https://shop.example/order/4111111111111111", False), ("41111111111111111111111", False), ("", False)])
def test_a_card_number_is_told_from_other_digits(text, secret):
    assert uia._card_number(text) is secret


@pytest.mark.parametrize("name, value, secret", [
    ("Card number", "4000", True), ("CVC", "123", True), ("카드번호", "12", True), ("비밀번호 확인", "abc", True), ("验证码", "8841", True),
    ("Password", "abc", True), ("PIN", "1234", True), ("memo", "4111 1111 1111 1111", True), ("Card number", "", False),
    ("Shipping", "abc", False), ("Opinion", "good", False), ("Discard", "1", False), ("Search", "password", False)])
def test_what_a_field_holds_is_not_told_if_it_is_secret(name, value, secret):
    reader = uia._Reader.__new__(uia._Reader)
    has = {uia._TYPE: uia._FIELD, uia._NAME: name, uia._VALUE: value, uia._BOUNDS: (1.0, 2.0, 30.0, 4.0), uia._RUNTIME_ID: (1, 2)}
    reader._get = lambda element, prop: has.get(prop)
    control = reader._control(object(), 7)
    assert (control.password, control.value) == (secret, "" if secret else value)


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
