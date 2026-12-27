"""Styled `label` text: parsing, wire format, placement and the Windows renderer."""
from __future__ import annotations

import queue
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skydive_agent.actions.parser import parse_action_line
from skydive_agent.api.skydive_session import _ink_payload, translate_command_to_skydive
from skydive_agent.llm.realtime_bridge import _convert_norm1000_cmd_to_session_space
from skydive_agent.types import ScreenFrame
from windows import miniskydive_win, ui_text

FULL = (
    'label 640 300 "It\'s size=3 done!" anchor=center size=120px font="Malgun Gothic" weight=bold italic=on '
    "underline=on strike=off spacing=4 align=center wrap=500 rotate=-12 opacity=0.8 color=Gold gradient=#FF0000 "
    "outline=ink shadow=off glow=on bg=navy anim=pop ttl=8000"
)
FULL_ARGS = {
    "x": 640, "y": 300, "text": "It's size=3 done!", "anchor": "center", "size": 120, "font": "Malgun Gothic",
    "weight": 700, "italic": True, "underline": True, "strike": False, "spacing": 4, "align": "center", "wrap": 500,
    "rotate": -12, "opacity": 0.8, "color": "gold", "gradient": "#FF0000", "outline": "ink", "shadow": False,
    "glow": True, "bg": True, "bg_color": "navy", "anim": "pop", "ttl": 8000,
}


def test_label_reads_every_style_and_survives_the_wire_line():
    cmd = parse_action_line(FULL)
    assert cmd.args == FULL_ARGS
    frame = ScreenFrame(jpeg_bytes=b"", width=1280, height=720)
    assert parse_action_line(translate_command_to_skydive(cmd, frame, coord_space="pixel")[0]).args == FULL_ARGS


def test_forever_travels_as_zero():
    frame = ScreenFrame(jpeg_bytes=b"", width=1280, height=720)
    for line in ('label 1 2 "안녕" size=30 ttl=forever', "pen 1 2 3 4 ttl=Infinite", "marker 1 2 3 4 color=gold ttl=inf",
                 "circle 100 100 20 color=coral ttl=forever", "ellipse 100 100 40 20 0 color=coral ttl=permanent",
                 '{"verb": "label", "x": 1, "y": 2, "text": "안녕", "ttl": "forever"}'):
        cmd = parse_action_line(line)
        assert cmd.verb in ("label", "pen", "marker"), line  # never a mouse drag
        assert _ink_payload(cmd, frame, "pixel")["ttl_ms"] == 0, line
        assert " ttl=0" in translate_command_to_skydive(cmd, frame, coord_space="pixel")[0], line


def test_a_bad_style_never_costs_or_pollutes_the_text():
    plain = {"x": 1, "y": 2, "text": "안녕", "bg": True}
    for tail in ("size=huge", "size=nan", "anim=explode", "gradient=on", "italic=maybe", "fontsize=40", "bold=on", "color=blurple"):
        assert parse_action_line(f'label 1 2 "안녕" {tail}').args == plain, tail
    assert parse_action_line('label 1 2 "안녕" size=30 fontsize=40').args == {**plain, "size": 30}
    assert parse_action_line('label 1 2 "안녕" size=99999 opacity=7').args == {**plain, "size": 10_000, "opacity": 1}
    assert parse_action_line('label 1 2 "안녕" size=30 size=50 color=Turquoise bg=skyblue').args == {
        **plain, "size": 50, "color": "#40e0d0", "bg_color": "#87ceeb"}
    for bg in ("none", "transparent", "off"):
        assert parse_action_line(f'label 1 2 "안녕" bg={bg}').args == {**plain, "bg": False}
    # Shapes models often write: a bare font name with spaces, and options before the text
    font = {**plain, "font": "Malgun Gothic", "size": 30, "color": "sky"}
    assert parse_action_line('label 1 2 "안녕" color=sky font=Malgun Gothic size=30').args == font
    assert parse_action_line('label 1 2 "안녕" size=30 color=sky font=Malgun Gothic').args == font
    assert parse_action_line('label 1 2 size=30 font="Malgun Gothic" "안녕" color=sky').args == font
    # Text that looks like an option stays text
    assert parse_action_line('label 1 2 "use font=Arial Black size=3"').args["text"] == "use font=Arial Black size=3"
    assert parse_action_line('label 1 2 "a=1 b=2"').args["text"] == "a=1 b=2"
    assert parse_action_line("label 1 2 \"set font='Arial'\"").args["text"] == "set font='Arial'"
    assert parse_action_line('{"verb": "label", "x": 1, "y": 2, "text": "안녕", "size": "30px", "anim": [1]}').args == {
        "x": 1, "y": 2, "text": "안녕", "size": 30}


def test_lengths_scale_with_the_display():
    cmd = parse_action_line('label 640 360 "hi" size=72 wrap=320 spacing=7.2')
    model = ScreenFrame(jpeg_bytes=b"", width=1280, height=720)
    screen = ScreenFrame(jpeg_bytes=b"", width=2560, height=1440)
    params = _ink_payload(cmd, screen, "pixel", model_frame=model)["params"]
    assert (params["nsize"], params["nwrap"], params["nspacing"]) == pytest.approx((0.1, 0.25, 0.01))
    assert "size" not in params
    # Realtime models use a 0..1000 grid whatever the session uses
    grid = parse_action_line('label 500 500 "hi" size=100 wrap=250 spacing=10')
    for space in ("pixel", "normalized"):
        mapped = _convert_norm1000_cmd_to_session_space(grid, model, space)
        params = _ink_payload(mapped, screen, space, model_frame=model)["params"]
        assert (params["nsize"], params["nwrap"], params["nspacing"]) == pytest.approx((0.1, 0.25, 0.01))


def test_placement_stays_on_screen_and_off_other_boxes():
    area = (1000, 600)
    assert ui_text.place(100, 100, 200, 50, area, []) == (100, 100)
    assert ui_text.place(950, -20, 200, 50, area, []) == (800, 0)
    assert ui_text.place(100, 100, 200, 50, area, [(90, 90, 400, 160)]) == (100, 32)  # nearest edge
    assert ui_text.place(300, 540, 200, 50, area, [(200, 530, 800, 590)]) == (300, 472)  # above the bar
    assert ui_text.place(10, 10, 990, 590, area, [(200, 530, 800, 590)]) == (10, 10)  # no free spot: keep the request


def test_every_entry_animation_settles():
    for anim in ("none", "fade", "pop", "slide", "shake"):
        assert ui_text.motion(anim, 0.7) == pytest.approx((1, 0, 0, 1)), anim
    assert 0.35 < ui_text.motion("pulse", 3.0)[3] <= 1


def _client(**extra):
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client._rich_ui, client.dpi_scale, client.screen_w, client.screen_h = False, 1.0, 1000, 500
    client._ink_items, client._text_layers, client._caption_ids, client._cursor_item_ids = [], [], [], []
    client._ink_layers = []
    client.executor = Mock()
    client.canvas = Mock()
    client.canvas.bbox.return_value = (0, 0, 100, 20)
    client.canvas.create_text.return_value, client.canvas.create_rectangle.return_value = 1, 2
    for key, value in extra.items():
        setattr(client, key, value)
    return client


class _Canvas:
    def __init__(self):
        self.items, self.last = [], 0

    def _create(self, *_args, **_kwargs):
        self.last += 1
        self.items.append(self.last)
        return self.last

    create_line = create_text = create_rectangle = _create

    def find_all(self):
        return tuple(self.items)

    def delete(self, cid):
        self.items = [item for item in self.items if item != cid]


def test_canvas_fallback_honors_color_background_and_size():
    client = _client()
    client._apply_ink({"shape": "label", "color": "navy", "params": {
        "text": "hi", "nx": 0.5, "ny": 0.5, "nsize": 0.2, "font": "Arial", "bg": False, "anchor": "center"}})
    args, kwargs = client.canvas.create_text.call_args
    assert args == (500, 250)
    assert (kwargs["fill"], kwargs["anchor"], kwargs["font"]) == ("#000080", "center", ("Arial", -100, "bold"))
    client.canvas.create_rectangle.assert_not_called()
    client._apply_ink({"shape": "label", "color": "navy", "params": {"text": "hi", "nx": 0, "ny": 0, "bg": True}})
    assert client.canvas.create_rectangle.call_args.kwargs["fill"] == "#F8FAFC"  # dark text gets a light plate


def test_stop_tells_the_brain_before_it_lets_go_of_a_held_key():
    calls = Mock()
    client = _client(_post_net=calls.post, executor=calls.executor, clear_ink=calls.clear_ink)
    client._on_stop_clicked()
    assert [call[0] for call in calls.mock_calls] == ["post", "executor.let_go", "clear_ink"]


def test_a_repeated_label_replaces_the_old_one(monkeypatch):
    class Layer:
        def __init__(self, *_args, ttl, **_kwargs):
            self.hwnd, self.ttl = 1, ttl

        def close(self):
            self.hwnd = None

    monkeypatch.setattr(miniskydive_win, "sys", Mock(platform="win32"))
    monkeypatch.setattr(miniskydive_win, "motion_enabled", lambda: True)
    monkeypatch.setattr(ui_text, "TextLayer", Layer)
    monkeypatch.setattr(ui_text, "render", lambda *_args: (Image.new("RGBA", (120, 40)), 10))
    client = _client(_rich_ui=True, root=Mock(), _bar_xy=(300, 450), _bar_w=400, _bar_h=40,
                     canvas=_Canvas(), _clear_rich_caption=Mock(), _post_net=Mock())

    def show(text, nx, ny, **data):
        client._apply_ink({"shape": "label", "params": {"text": text, "nx": nx, "ny": ny}, **data})
        return [(layer.text, box[:2]) for layer, box in client._text_layers if layer.hwnd]

    assert show("3", .1, .1) == [("3", (100, 50))]
    assert show("2", .1, .1) == [("2", (100, 50))]  # a countdown at one point
    assert show("2", .11, .12) == [("2", (110, 60))]  # said again while the user was still speaking
    assert len(show("2", .6, .6)) == 2  # the same callout on something else stays
    assert len(show("other", .12, .12)) == 3  # different text moves aside

    client.clear_ink()
    assert show("memo", .1, .1, ttl_ms=0) == [("memo", (100, 50))]
    shown = show("passing", .1, .1)
    assert shown[0] == ("memo", (100, 50)) and len(shown) == 2  # passing text moves aside for text that stays
    client._on_stop_clicked()
    client._apply_ink({"shape": "clear", "params": {"keep_pinned": True}})  # what a new request sends
    assert [layer.text for layer, _box in client._text_layers] == ["memo"]
    assert show("new memo", .1, .1, ttl_ms=0) == [("new memo", (100, 50))]
    client._apply_ink({"shape": "clear", "params": {}})
    assert client._text_layers == []


def test_drawings_stay_until_cleared_when_asked(monkeypatch):
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(miniskydive_win.time, "monotonic", clock)
    client = _client(_post_net=Mock(), ui_queue=queue.Queue(), stop_flag=threading.Event(), root=Mock(),
                     _caption_expiry=0.0, _cursor_expiry=0.0, _caption_win=None, _refresh_overlay_platform_mask=Mock())
    canvas = client.canvas = _Canvas()

    def draw(shape="pen", **data):
        client._apply_ink({"shape": shape, "params": {"text": "t", "nx": .5, "ny": .5, "bg": False,
                                                      "norm_points": [[0, 0], [1, 1]]}, **data})
        return max(canvas.items)

    def shown_at(seconds):
        clock.return_value = 100.0 + seconds
        client._ui_tick()
        return set(canvas.items)

    brief, minute, stays, text = draw(), draw(ttl_ms=60_000), draw(ttl_ms=0), draw("label", ttl_ms=0)
    assert shown_at(19) == {brief, minute, stays, text}  # strokes drawn together fade together ...
    assert shown_at(21) == {minute, stays, text}  # ... but the lasting ones do not hold them on screen
    assert shown_at(61) == {stays, text} == shown_at(1e6)

    draw()
    client._on_stop_clicked()
    assert set(canvas.items) == {stays, text}
    draw()
    client._apply_ink({"shape": "clear", "params": {"keep_pinned": True}})
    assert set(canvas.items) == {stays, text}
    client._apply_ink({"shape": "clear", "params": {}})
    assert not canvas.items and not client._ink_items


def test_a_broken_drawing_does_not_stop_the_ui_loop(capsys):
    client = _client(ui_queue=queue.Queue(), stop_flag=threading.Event(), root=Mock(), _caption_expiry=0.0,
                     _cursor_expiry=0.0, _caption_win=None, _refresh_overlay_platform_mask=Mock())
    client.ui_queue.put(("ink", {"shape": "label", "params": {"text": "hi", "nx": "left", "ny": 0}}))
    client._ui_tick()
    client.root.after.assert_called_once()
    assert "WIN-INK" in capsys.readouterr().out


def test_a_thought_never_hides_an_answer(monkeypatch):
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(miniskydive_win.time, "monotonic", clock)
    client = _client(ui_queue=queue.Queue(), stop_flag=threading.Event(), root=Mock(), _caption_expiry=0.0, _cursor_expiry=0.0,
                     _caption_win=None, _refresh_overlay_platform_mask=Mock(), show_thoughts=True, _caption_yields=False)

    def caption_after(kind, text):
        client.ui_queue.put((kind, text))
        client._ui_tick()
        return client.canvas.create_text.call_args.kwargs["text"]

    assert caption_after("thought", "Reading\nthe menu") == "💭 Reading the menu"
    assert caption_after("heard", "open it") == "🎙 open it"
    assert caption_after("thought", "생각" * 100) == "💭 " + ("생각" * 60)[:119] + "…"
    assert caption_after("say", "Done") == "Done" == caption_after("thought", "too late")
    clock.return_value += 8  # the answer has faded
    assert caption_after("thought", "next step") == "💭 next step"
    client.ui_language_pref = "ko"
    assert caption_after("step", ("click", "")) == "💭 next step"  # an action follows at once, and the thought is still being read
    clock.return_value += 4
    assert caption_after("step", ("click", "")) == "▶ 클릭"
    assert caption_after("step", ("press", "ctrl+s")) == "▶ 키 누르기 ctrl+s"
    assert caption_after("step", ("wait", "")) == "▶ 키 누르기 ctrl+s"  # tells nothing
    assert caption_after("say", "Saved") == "Saved" == caption_after("step", ("click", ""))
    clock.return_value += 8
    client.show_thoughts = False
    assert caption_after("thought", "hidden") == "Saved" == caption_after("step", ("click", ""))


def test_a_failed_event_does_not_stop_the_ui_loop():
    client = _client(ui_queue=queue.Queue(), stop_flag=threading.Event(), root=Mock(), _caption_expiry=0.0,
                     _cursor_expiry=0.0, _caption_win=None, _refresh_overlay_platform_mask=Mock())
    after_it = Mock()
    client.ui_queue.put(("ui_callback", Mock(side_effect=ValueError)))
    client.ui_queue.put(("ui_callback", after_it))
    with pytest.raises(ValueError):  # Tk logs it
        client._ui_tick()
    client.root.after.assert_called_once_with(40, client._ui_tick)
    client._ui_tick()
    after_it.assert_called_once()


@pytest.mark.skipif(sys.platform != "win32", reason="GDI draws the glyphs")
def test_renderer_fits_the_screen_and_draws_real_glyphs():
    area = (1280, 720)

    def box(text, px, **style):
        image, pad = ui_text.render(text, px, area, {"color": "#FFFFFF", **style})
        return image.width - 2 * pad, image.height - 2 * pad, image

    for style in ({}, {"rotate": 90}, {"bg": "#000000", "glow": "#FF0000", "outline": "#00FF00"}, {"spacing": 40}):
        w, h, _ = box("아주 긴 문장을 크게 " * 12, 400, **style)
        assert w <= area[0] + 2 and h <= area[1] + 2, style
    # Hangul in a Latin-only font: missing glyphs would all be the same box
    assert box("가", 60, font="Impact")[2].tobytes() != box("힣", 60, font="Impact")[2].tobytes()
    assert box("HELLO", 60, font="Impact")[0] != box("HELLO", 60, font="Consolas")[0]
    assert box("가나 abc", 40, spacing=20)[0] == pytest.approx(box("가나 abc", 40)[0] + 5 * 20, abs=6)
    left = box("a\nlong line", 40)[2].crop((0, 0, 60, 60)).getbbox()
    right = box("a\nlong line", 40, align="right")[2].crop((0, 0, 60, 60)).getbbox()
    assert left and not right
