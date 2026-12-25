"""Drawing tools: parsing, wire format, prompts and the Windows renderer."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skydive_agent.actions.parser import INK_TOOLS, parse_action_line
from skydive_agent.agent import build_system_prompt
from skydive_agent.api.skydive_session import _ink_payload, translate_command_to_skydive
from skydive_agent.llm.realtime_bridge import _convert_norm1000_cmd_to_session_space
from skydive_agent.types import ScreenFrame
from windows import miniskydive_win, ui_ink, ui_text

AREA = (1280, 720)
SQUARE = [(100, 100), (300, 100), (300, 300), (100, 300), (100, 100)]


def test_every_tool_is_a_plain_stroke_to_clients_that_do_not_know_it():
    assert set(ui_ink.TOOLS) == {*INK_TOOLS, "pen", "marker"}
    frame = ScreenFrame(jpeg_bytes=b"", width=1280, height=720)
    for tool, verb in INK_TOOLS.items():
        cmd = parse_action_line(f"{tool} 10 20 30 40 width=6 fill=Gold gradient=#112233 opacity=0.5 ttl=60000")
        assert cmd.verb == verb
        assert cmd.args == {"points": [[10, 20], [30, 40]], "tool": tool, "width": 6, "fill": "gold", "color": "gold",
                            "gradient": "#112233", "opacity": 0.5, "ttl": 60000}
        assert parse_action_line(translate_command_to_skydive(cmd, frame, coord_space="pixel")[0]).args == cmd.args
        assert parse_action_line(f"pen 10 20 30 40 tool={tool}").verb == verb
        as_json = parse_action_line(f'{{"verb": "{tool}", "points": [[1, 2], [3, 4]], "opacity": "7", "gradient": "?"}}')
        assert (as_json.verb, as_json.args) == (verb, {"tool": tool, "points": [[1, 2], [3, 4]], "opacity": 1})
    circle = parse_action_line("circle 100 100 50 tool=oil fill=sky")
    assert (circle.verb, circle.args["tool"], circle.args["color"]) == ("pen", "oil", "sky")


def test_a_bad_style_never_costs_the_stroke():
    for tail in ("tool=laser", "fill=blurple", "gradient=on", "opacity=lots"):
        assert parse_action_line(f"pen 1 2 3 4 {tail}").args == {"points": [[1, 2], [3, 4]]}, tail


def test_width_scales_with_the_display():
    cmd = parse_action_line("brush 0 0 640 360 width=36")
    model, screen = (ScreenFrame(jpeg_bytes=b"", width=w, height=h) for w, h in (AREA, (2560, 1440)))
    params = _ink_payload(cmd, screen, "pixel", model_frame=model)["params"]
    assert (params["tool"], params["width"], params["nwidth"]) == ("brush", 36, pytest.approx(0.05))
    # Realtime models use a 0..1000 grid whatever the session uses
    for space in ("pixel", "normalized"):
        mapped = _convert_norm1000_cmd_to_session_space(parse_action_line("brush 0 0 500 500 width=50"), model, space)
        assert _ink_payload(mapped, screen, space, model_frame=model)["params"]["nwidth"] == pytest.approx(0.05)


def test_only_the_windows_prompt_offers_the_tools():
    windows = build_system_prompt("windows")
    assert all(tool in windows for tool in INK_TOOLS)
    for target in ("macos", "linux", "android"):
        assert "airbrush" not in build_system_prompt(target)
    assert not any("__INK" in build_system_prompt(target) for target in ("windows", "macos", "linux", "android"))


def _alpha(points, **style):
    image, left, top = ui_ink.render(points, AREA, {"color": "#2563EB", **style})
    screen = np.zeros(AREA[::-1], np.uint8)
    screen[top:top + image.height, left:left + image.width] = np.asarray(image)[..., 3]
    return screen


def test_tools_look_different():
    line = [(100, 200), (400, 200), (700, 200)]
    seen = {tool: _alpha(line, tool=tool, width=30) for tool in ui_ink.TOOLS}
    assert len({ink.tobytes() for ink in seen.values()}) == len(seen) - 1 + (seen["marker"].max() != seen["highlighter"].max())
    assert seen["pen"][200, 400] == 255
    for tool in ("marker", "highlighter", "watercolor", "airbrush"):
        assert 60 < seen[tool][200, 400] < 215, tool  # what is underneath stays readable
    crossing = _alpha([(100, 200), (400, 200), (400, 100), (250, 100), (250, 300)], tool="highlighter", width=30)
    assert crossing.max() == seen["highlighter"].max()  # crossing itself does not darken it
    assert (seen["brush"][:, 690] > 0).sum() < (seen["brush"][:, 300] > 0).sum() / 2  # thins out


def test_shapes_keep_corners_curves_and_fill():
    square = _alpha(SQUARE, width=2, fill="#2563EB")
    assert square[200, 200] == square[104, 104] == square[296, 296] == 255
    assert not square[:, :96].any() and not square[:95].any()
    ring = [(400 + 100 * math.cos(i * math.pi / 4), 300 + 100 * math.sin(i * math.pi / 4)) for i in range(9)]
    path, closed = ui_ink._path(ring)
    assert closed and np.abs(np.hypot(*(path - (400, 300)).T) - 100).max() < 1  # eight points make a round circle
    hill, _ = ui_ink._path([(240, 470), (380, 360), (520, 470), (520, 520), (240, 520), (240, 470)])
    assert hill[:, 0].min() > 239 and hill[:, 0].max() < 521  # a short side next to a long one does not bulge
    assert (_alpha(SQUARE[:-1], width=2, fill="#2563EB") == square).all()  # `fill` closes the shape
    for points in ([(5, 5), (5, 5)], [(0, 0), (1280, 720)], [(1280, 720), (1280, 720)]):
        for tool in ui_ink.TOOLS:
            image, left, top = ui_ink.render(points, AREA, {"tool": tool, "color": "#FFFFFF", "fill": "#000000"})
            assert 0 <= left and left + image.width <= AREA[0] + 1 and top + image.height <= AREA[1] + 1, tool


def _client(monkeypatch, layer):
    monkeypatch.setattr(miniskydive_win, "sys", Mock(platform="win32"))
    monkeypatch.setattr(miniskydive_win, "motion_enabled", lambda: True)
    monkeypatch.setattr(ui_text, "TextLayer", layer)
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client._rich_ui, client.screen_w, client.screen_h, client.root, client.canvas = True, *AREA, Mock(), MagicMock()
    client._ink_items, client._ink_layers, client._text_layers = [], [], []
    client._caption_ids, client._cursor_item_ids, client._clear_rich_caption = [], [], Mock()
    return client


def _stroke(tool, ttl_ms, **params):
    return {"shape": "pen", "color": "sky", "ttl_ms": ttl_ms, "params": {
        "tool": tool, "norm_points": [[.1, .1], [.2, .2]], "nwidth": .01, **params}}


def test_a_picture_stays_together_until_cleared(monkeypatch):
    class Layer:
        def __init__(self, _root, _image, _x, _y, *, opacity, ttl, below, **_kwargs):
            self.hwnd, self.born, self.opacity, self.ttl = 1, miniskydive_win.time.monotonic(), opacity, ttl
            self.below = below

        def close(self):
            self.hwnd = None

    client = _client(monkeypatch, Layer)
    client._apply_ink(_stroke("oil", 30_000, opacity=.4))
    client._apply_ink(_stroke("pen", 5_000))
    client._apply_ink(_stroke("neon", 0))  # ttl=forever
    client._apply_ink(_stroke("pencil", 60_000))
    first, brief, stays, second = client._ink_layers
    assert first.opacity == .4 and first.ttl == pytest.approx(60, abs=1) and second.ttl == pytest.approx(60, abs=1)
    assert first.below is second.below is client.root.glass_surface.hwnd  # the bar stays in front
    assert brief.ttl == pytest.approx(20, abs=1) and stays.ttl == math.inf  # neither held by the picture nor cut short
    client.canvas.create_line.assert_not_called()
    client.clear_ink(keep_pinned=True)
    assert client._ink_layers == [stays] and stays.hwnd and first.hwnd is None
    client.clear_ink()
    assert not client._ink_layers and stays.hwnd is second.hwnd is None


def test_a_long_picture_needs_few_windows(monkeypatch):
    class Layer(ui_text.TextLayer):
        def __init__(self, root, image, x, y, *, opacity, ttl, **_kwargs):
            self.root, self.image, self.x, self.y, self.opacity, self.ttl = root, image, x, y, opacity, ttl
            self.hwnd, self.job, self.dib, self.scale, self.anim = 1, None, None, 1, "none"
            self.born = miniskydive_win.time.monotonic()

        def _show(self, *_args):
            pass

        def close(self):
            self.hwnd = None

    client = _client(monkeypatch, Layer)
    colors, expected = ["#EF4444", "#22C55E", "#3B82F6"], Image.new("RGBA", AREA)
    real_render = ui_ink.render

    def render(*args):
        image, left, top = real_render(*args)
        opaque = image.copy()
        opaque.putalpha(image.getchannel("A").point(lambda a: round(a * .5)))
        expected.alpha_composite(opaque, (left, top))
        return image, left, top

    monkeypatch.setattr(ui_ink, "render", render)
    client._apply_ink(_stroke("pen", 0))  # ttl=forever
    expected = Image.new("RGBA", AREA)
    for i in range(60):
        client._apply_ink({**_stroke("marker", 30_000 + i, opacity=.5), "color": colors[i % 3]})
        assert len(client._ink_layers) <= 12
    shown = Image.new("RGBA", AREA)
    for layer in client._ink_layers[1:]:
        image = layer.image.copy()
        image.putalpha(image.getchannel("A").point(lambda a, share=layer.opacity: round(a * share)))
        shown.alpha_composite(image, (layer.x, layer.y))
    assert np.abs(np.asarray(shown, int) - np.asarray(expected, int)).max() <= 2  # same picture, same order
    client.clear_ink(keep_pinned=True)
    assert [layer.ttl for layer in client._ink_layers] == [math.inf]


def test_a_stroke_falls_back_to_the_canvas(monkeypatch):
    client = _client(monkeypatch, Mock(side_effect=OSError))
    client._apply_ink(_stroke("oil", 5_000, fill="gold"))
    client.canvas.create_polygon.assert_called_once()
    client.canvas.create_line.assert_called_once()
