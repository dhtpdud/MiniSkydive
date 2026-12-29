"""The agent sees the monitor with the floating bar, and another one when it asks for it. All can be clicked and drawn on."""
import asyncio
import ctypes
import io
import json
import queue
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from skydive_agent.actions import windows_executor as win
from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.actions.windows_executor import WindowsMonitor, get_windows_monitors  # the real one, before conftest.py replaces it
from skydive_agent.agent import manager, runtime
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.agent_screen.shared import UsersRoom
from skydive_agent.agent_screen.worker import Window
from skydive_agent.api import skydive_session, task_crew
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.types import ActionResult, ScreenFrame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "windows"))
import miniskydive_win  # noqa: E402
import ui_text  # noqa: E402

from test_agent_team import _cmd  # noqa: E402
from test_runtime_and_watch import _WorkLeftLLM  # noqa: E402
from test_task_crew import GAMES, OMOK, _Users, _white, _World  # noqa: E402

# An upright one on the right that reaches higher and lower than the primary one
WIDE = WindowsMonitor((0, 0, 2560, 1440), (0, 0, 2560, 1380))
TALL = WindowsMonitor((2560, -217, 1440, 2560), (2560, -217, 4000, 2283))
DESKTOP = (0, -217, 4000, 2560)


@pytest.fixture
def two(monkeypatch):
    for module in (win, miniskydive_win):
        monkeypatch.setattr(module, "get_windows_monitors", lambda: [WIDE, TALL])
        monkeypatch.setattr(module, "get_windows_virtual_bounds", lambda: DESKTOP)


def test_monitors_are_listed_with_the_primary_first(monkeypatch):
    left = WindowsMonitor((-1920, 0, 1920, 1080), (-1920, 0, 0, 1040))
    handles = {1: TALL, 2: left, 3: WIDE}

    class User32:
        def EnumDisplayMonitors(self, _hdc, _clip, visit, _param):
            for handle in handles:
                visit(handle, 0, None, 0)

        def GetMonitorInfoW(self, handle, info):
            (x, y, w, h), work = handles[handle.value]
            info._obj.bounds, info._obj.work = wintypes.RECT(x, y, x + w, y + h), wintypes.RECT(*work)
            info._obj.flags = handles[handle.value] is WIDE
            return 1

    monkeypatch.setattr(win, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(win, "_DPI_INITIALIZED", True)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=User32()), raising=False)
    monkeypatch.setattr(ctypes, "WINFUNCTYPE", lambda *_types: lambda visit: visit, raising=False)
    assert get_windows_monitors() == [WIDE, left, TALL]


def test_the_floating_bar_is_not_the_window_the_user_works_in(two, monkeypatch):
    places = {1: WIDE, 2: TALL, 3: WIDE}  # the bar (unmarked), an app, the overlay of the bar's program (marked)

    class User32:
        front = 2

        def GetForegroundWindow(self):
            return self.front

        def GetClassNameW(self, _window, name, _size):
            name.value = "Progman" if self.front == 9 else "Window"

        def GetWindowThreadProcessId(self, window, pid):
            pid._obj.value = {1: 100, 3: 100}.get(window.value, 200)

        def GetPropW(self, window, _name):
            return window.value == 3

        def IsIconic(self, _window):
            return False

        def GetWindowRect(self, window, rect):
            x, y, w, h = places[window.value].bounds
            rect._obj.left, rect._obj.top, rect._obj.right, rect._obj.bottom = x + 9, y + 9, x + w - 9, y + h - 9
            return True

    monkeypatch.setattr(win, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=(user := User32())), raising=False)
    monkeypatch.setattr(win, "_windows_to_skip", lambda: [2, 3])  # 2: protected from capture by its own program
    assert win.windows_front_bounds() == TALL.bounds
    for user.front in (1, 3, 9):
        assert win.windows_front_bounds() is None


def _shot(monitor, color="black"):
    im = Image.new("RGB", (1280, 720) if monitor is WIDE else (720, 1280), color)
    im.save(buf := io.BytesIO(), "JPEG")
    return ScreenFrame(buf.getvalue(), *im.size, bounds=monitor.bounds)


def test_a_picture_shows_one_monitor(two, monkeypatch):
    assert win.windows_monitor_at(2559, 5) is WIDE and win.windows_monitor_at(2560, 5) is TALL
    assert win.windows_monitor_at(100, -200) is WIDE and win.windows_monitor_at(9000, 9000) is TALL
    colors = {WIDE.bounds: (200, 0, 0), TALL.bounds: (0, 200, 0)}
    monkeypatch.setattr(win, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(win, "_DPI_INITIALIZED", True)
    monkeypatch.setattr(win, "get_windows_primary_bounds", lambda: WIDE.bounds)
    monkeypatch.setattr(win, "_windows_to_skip", lambda: [1])
    monkeypatch.setattr(win, "_magnifier", lambda: SimpleNamespace(
        grab=lambda bounds, _skip: Image.new("RGB", bounds[2:], colors[bounds])))
    unplugged = (-1920, 0, 1920, 1080)
    for asked, shown, size in ((None, WIDE, (1280, 720)), (TALL.bounds, TALL, (720, 1280)), (unplugged, WIDE, (1280, 720))):
        shot = win.capture_windows_screen(max_edge=1280, jpeg_quality=95, bounds=asked)
        assert (shot.bounds, shot.width, shot.height) == (shown.bounds, *size)
        with Image.open(io.BytesIO(shot.jpeg_bytes)) as im:
            for at in ((2, 2), (size[0] - 3, size[1] - 3)):
                assert max(abs(a - b) for a, b in zip(im.getpixel(at), colors[shown.bounds])) < 12
    assert win.capture_windows_thumbnail(TALL.bounds).size == (360, 640)


def test_a_click_lands_on_the_monitor_in_the_picture(two, monkeypatch):
    hands = win.WindowsExecutor(coord_space="pixel")
    sent = []
    monkeypatch.setattr(win, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(win, "_DPI_INITIALIZED", True)
    monkeypatch.setattr(win, "get_windows_primary_bounds", lambda: WIDE.bounds)
    monkeypatch.setattr(win, "check_windows_uipi_target", lambda *_at: (True, ""))
    monkeypatch.setattr(hands, "_move_abs", lambda x, y: sent.append((x, y)))
    monkeypatch.setattr(hands, "_send_inputs", lambda _events: None)
    for frame, at, there in (
        (_shot(WIDE), "0 0", (0, 0)), (_shot(WIDE), "1280 720", (2559, 1439)), (_shot(TALL), "0 0", (2560, -217)),
        (_shot(TALL), "720 1280", (3999, 2342)), (_shot(TALL), "360 640", (3280, 1063)), (ScreenFrame(b"", 1280, 720), "640 360", (1280, 720))):
        sent.clear()
        assert asyncio.run(hands.execute(parse_action_line(f"click {at}"), frame)).ok
        assert max(abs(a - b) for a, b in zip(sent[0], there)) <= 2, (at, sent[0])
        assert win.windows_monitor_at(*sent[0]) is win.windows_monitor_at(*there)


def _task(tmp_path, monkeypatch, turns, bar, *, during=lambda _cmd: None):
    """A task whose app sends pictures of `bar[0]`. Returns what was done on which monitor, and what the model was told."""
    monkeypatch.setattr(runtime, "get_windows_monitors", lambda: [WIDE, TALL])

    async def run():
        done = []

        async def hands(cmd, frame):
            done.append((cmd.raw, frame.bounds))
            during(cmd)
            return ActionResult(command=cmd)

        def look(_seq):
            shot = _shot(TALL if (rt.looks_at or bar[0].bounds) == TALL.bounds else WIDE)
            return ScreenFrame(shot.jpeg_bytes, shot.width, shot.height, bounds=shot.bounds)

        cfg = AppConfig(vad=VADConfig(backend="energy"), context=ContextConfig(runs_dir=str(tmp_path), prefill_on_rollover=False),
                        agent=AgentConfig(dry_run=False, post_action_settle_ms=0))
        rt = SkyDiveRuntime(cfg, llm=(llm := _WorkLeftLLM(turns)), asr=MockASR(), executor=CallbackExecutor(hands),
                            history=HistoryStore(tmp_path, session_id="monitors"), frame_provider=look)
        rt.front_bounds = lambda: TALL.bounds
        llm.rt = rt
        await rt.submit_text("메모장을 확인해줘", wait=True)
        assert rt.looks_at is None
        llm.turns, llm.left = iter(["click 5 6\n"]), True
        first = len(llm.prompts)
        await rt.submit_text("이제 이거 눌러줘", wait=True)
        await rt.aclose()
        return done, llm, first

    return asyncio.run(run())


def test_the_agent_looks_at_another_monitor_when_it_asks(tmp_path, monkeypatch):
    bar = [WIDE]
    turns = ["click 1 2\n", "monitor 2\nclick 9 9\n", "click 3 4\n", "monitor 3\n"]
    done, llm, first = _task(tmp_path, monkeypatch, turns, bar)
    clicks = [d for d in done if d[0].startswith("click")]
    # The click after `monitor` was chosen without seeing that monitor. The next request begins at the bar again
    assert clicks == [("click 1 2", WIDE.bounds), ("click 3 4", TALL.bounds), ("click 5 6", WIDE.bounds)]
    assert "shows only monitor 1 (primary). The user also has monitor 2 right of it." in llm.prompts[0]
    assert "The active window is on monitor 2: `monitor 2` shows it." in llm.prompts[0]
    assert "shows only monitor 2." in llm.prompts[2] and "720x1280" in llm.prompts[2] and "active window" not in llm.prompts[2]
    assert "shows only monitor 1" in llm.prompts[first]
    assert "there is no monitor 3" in "\n".join(llm.prompts + llm.asked)


def test_the_view_stays_when_the_bar_is_carried_away(tmp_path, monkeypatch):
    bar = [WIDE]
    done, llm, first = _task(tmp_path, monkeypatch, ["click 1 2\n", "click 3 4\n"], bar, during=lambda _cmd: bar.__setitem__(0, TALL))
    assert [d for d in done if d[0].startswith("click")] == [
        ("click 1 2", WIDE.bounds), ("click 3 4", WIDE.bounds), ("click 5 6", TALL.bounds)]
    assert "shows only monitor 2. The user also has monitor 1 (primary) left of it." in llm.prompts[first]


def test_live_pictures_of_another_monitor_do_not_reach_the_task(tmp_path):
    rt = SkyDiveRuntime(AppConfig(vad=VADConfig(backend="energy")), llm=object(), asr=MockASR(),
                        history=HistoryStore(tmp_path, session_id="live"))
    rt.looks_at = TALL.bounds
    rt.push_live_stream_update(frame=_shot(WIDE), change_ratio=.5)
    assert not rt._live_stream_frames
    rt.push_live_stream_update(frame=_shot(TALL), change_ratio=.5)
    assert len(rt._live_stream_frames) == 1


def test_what_the_app_is_sent_names_the_monitor(two, tmp_path, monkeypatch):
    """Its latest picture is of the monitor with the bar, while the task works on the other one."""
    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"), context=ContextConfig(runs_dir=str(tmp_path)))
        session = SkydiveAppSession(None, SkyDiveRuntime(cfg, llm=SimpleNamespace(), asr=MockASR()))
        session.mode, session.client_capabilities, sent = "drive", {"virtual_cursor"}, []
        session.runtime.cfg.agent.dry_run = False

        async def emit(kind, **data):
            sent.append((kind, json.loads(json.dumps(data))))
            if kind == "computer.commands":
                session._resolve(data["cmds"][0]["cmd_id"], {"ok": True})

        monkeypatch.setattr(session, "emit", emit)
        monkeypatch.setattr(session, "_resolved_target", lambda: "windows")
        await session.handle_json(json.dumps({"type": "media.monitor", "data": {"bounds": WIDE.bounds}}))
        await session.handle_binary(miniskydive_win.MEDIA_HEADER.pack(1, 0, 1) + _shot(WIDE).jpeg_bytes)
        assert session.latest_app_frame.bounds == WIDE.bounds

        async def shown(line, frame):
            sent.clear()
            assert (await session._wire_executor.execute(parse_action_line(line), frame)).ok
            return {kind: data for kind, data in sent}

        tall = _shot(TALL)
        got = await shown("click 360 640", tall)
        (item,) = got["computer.commands"]["cmds"]
        assert item["line"] == "click 360 640" and item["shown"] == {"width": 720, "height": 1280, "bounds": list(TALL.bounds)}
        assert got["cursor.move"]["bounds"] == list(TALL.bounds) and (got["cursor.move"]["nx"], got["cursor.move"]["ny"]) == (.5, .5)
        params = (await shown('label 360 640 "여기"', tall))["ink.draw"]["params"]
        assert params["bounds"] == list(TALL.bounds) and (params["frame_w"], params["frame_h"]) == (720, 1280)
        (item,) = (await shown("click 320 180", replace(_shot(WIDE), width=640, height=360)))["computer.commands"]["cmds"]
        assert item["line"] == "click 640 360" and item["shown"]["bounds"] == list(WIDE.bounds)

        # The bar's monitor comes from the app, any other one is captured here
        taken = []
        monkeypatch.setattr(skydive_session, "sys", SimpleNamespace(platform="win32"))
        monkeypatch.setattr(session, "_capture_local_target", lambda **how: taken.append(how["bounds"]) or _shot(TALL))
        monkeypatch.setattr(session, "_capture_fresh_frame", AsyncMock(return_value=_shot(WIDE)))
        assert (await session.look(1, None)).bounds == (await session.look(1, WIDE.bounds)).bounds == WIDE.bounds and not taken
        assert session._provide_latest_frame(1, WIDE.bounds).bounds == WIDE.bounds and not taken
        assert (await session.look(1, TALL.bounds)).bounds == TALL.bounds and taken == [TALL.bounds]

        async def read():
            await asyncio.sleep(0.05)
            taken.append("controls")

        # After the list of controls: it would leave no time to find the passwords, as both ask Windows through one thread
        session.runtime._reading = asyncio.create_task(read())
        await session.look(1, TALL.bounds)
        assert taken[1:] == ["controls", TALL.bounds]

    asyncio.run(run())


def test_the_app_says_which_monitor_comes_next():
    async def run():
        sent = []
        frames = miniskydive_win._FramePublisher(SimpleNamespace(send=AsyncMock(side_effect=sent.append)), 0.0)
        for monitor in (WIDE, WIDE, TALL):
            await frames.publish(_shot(monitor), "media.frame.meta")
        kinds = [json.loads(x)["type"] if isinstance(x, str) else "picture" for x in sent]
        usual = ["picture", "media.frame.meta"]
        assert kinds == ["media.monitor", *usual, *usual, "media.monitor", *usual]
        assert json.loads(sent[5])["data"]["bounds"] == list(TALL.bounds)

    asyncio.run(run())


def test_the_task_manager_can_use_any_monitor():
    async def run():
        desk = _Users()
        desk.areas = lambda: [WIDE.work, TALL.work]
        handle = desk.new("game", rect=(0, 0, 1280, 1380))
        room = UsersRoom(desk, "pixel")
        (shown,) = await room.windows()
        assert (shown["place"], shown["where"], shown["monitor"]) == ([0, 0, 50, 100], "at the left", 1)
        assert await room.place(shown["window"], [0, 50, 100, 50], 2) == "[0, 50, 100, 50], at the lower part of monitor 2"
        assert desk.open[0] == Window(handle, 1, 0, (2560, 1033, 4000, 2283))
        assert (await room.windows())[0]["monitor"] == 2
        with pytest.raises(ValueError, match="no monitor 3"):
            await room.place(shown["window"], [0, 0, 100, 100], 3)

    asyncio.run(run())


def test_windows_of_others_are_grey_where_they_are_in_the_picture(monkeypatch):
    monkeypatch.setattr(win, "get_windows_monitors", lambda: [WIDE, TALL])
    desk = _Users()
    room = UsersRoom(desk, "pixel")
    room.leads = {"a", "b"}
    room._owner = {desk.new("theirs", rect=TALL.work): "b", desk.new("mine", rect=(0, 0, 1280, 1380)): "a"}
    assert (room.front("a"), room.front("b")) == (WIDE.bounds, TALL.bounds)
    for monitor, grey in ((TALL, {(1, 1): True, (718, 1248): True, (1, 1260): False}), (WIDE, {(5, 5): False, (900, 5): False})):
        seen = room.view("a", replace(_shot(monitor, "white"), seq=7))
        assert (seen.bounds, seen.seq) == (monitor.bounds, 7)
        with Image.open(io.BytesIO(seen.jpeg_bytes)) as im:
            assert {at: im.getpixel(at)[0] < 240 for at in grey} == grey
    theirs = next(h for h, a in room._owner.items() if a == "b")
    assert room._hit(_cmd("click", x=5, y=5), _shot(TALL)) == {theirs} and room._hit(_cmd("click", x=5, y=5), _shot(WIDE)) != {theirs}


def _bar(monkeypatch):
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.root, client.canvas, client.overlay_win, client._position_cards = Mock(), Mock(), Mock(), Mock()
    client._rich_ui, client._motion, client._dragging, client.dpi_scale = True, False, False, 1.0
    client._area, client._bar_w, client._bar_h, client._folded_w, client._shown_w = WIDE.work, 560, 58, 120, 120
    client._bar_xy, client._dock_x = (1000, 1300), 1000
    client.root.winfo_x.side_effect, client.root.winfo_y.side_effect = lambda: client._bar_xy[0], lambda: client._bar_xy[1]
    client._monitors, client.stop_flag = [WIDE, TALL], threading.Event()
    client.screen_x, client.screen_y, client.screen_w, client.screen_h = DESKTOP
    client._text_layers, client._ink_items, client._ink_layers, client.ui_queue = [], [], [], queue.Queue()
    return client


def test_the_bar_is_carried_to_another_monitor_like_any_window(two, monkeypatch):
    client = _bar(monkeypatch)
    click = Mock()

    def drag(*way):
        client._on_drag_start(SimpleNamespace(x_root=client._bar_xy[0] + 40, y_root=client._bar_xy[1] + 10))
        for x, y in way:
            client._on_drag_move(SimpleNamespace(x_root=x, y_root=y))
            assert client._bar_xy == (x - 40, y - 10)  # it stays in the hand, over the edge too
        client._on_drag_end(click)

    drag((2500, 900), (2570, 700), (3000, -100))
    assert client._bar_xy == (2960, -110) and client._area == TALL.work
    client.root.geometry.assert_called_with("+2960+-110")
    drag((3990, -210))
    assert client._bar_xy == (3880, -217)  # let go half outside, it comes back into view
    drag((3000, 2280))
    assert client._bar_xy == (2960, 2225)
    drag((2600, 1300), (60, 1435))
    assert client._bar_xy == (20, 1322) and client._area == WIDE.work  # above the taskbar
    drag((41, 1434))
    assert not click.called
    at = client._bar_xy
    client._on_drag_start(SimpleNamespace(x_root=100, y_root=1330))
    client._on_drag_move(SimpleNamespace(x_root=101, y_root=1331))  # a click with a trembling hand
    client._on_drag_end(click)
    click.assert_called_once()
    assert client._bar_xy == at


def test_the_bar_returns_when_its_monitor_is_unplugged(two, monkeypatch):
    client = _bar(monkeypatch)
    client._watch_monitors()
    client.overlay_win.geometry.assert_not_called()
    client._area, client._bar_xy, client._dock_x = TALL.work, (3700, -100), 3700
    for module in (win, miniskydive_win):
        monkeypatch.setattr(module, "get_windows_monitors", lambda: [WIDE])
        monkeypatch.setattr(module, "get_windows_virtual_bounds", lambda: WIDE.bounds)
    client._watch_monitors()
    client.overlay_win.geometry.assert_called_once_with("2560x1440+0+0")
    assert client._bar_xy == (2440, 0) and (client.screen_y, client.screen_h) == (0, 1440)
    assert client.root.after.call_count == 2


def test_labels_and_strokes_land_on_the_monitor_they_are_for(two, monkeypatch):
    client = _bar(monkeypatch)
    shown = []

    class Layer:
        def __init__(self, _root, image, x, y, **_options):
            shown.append((x, y, image.width, image.height))
            self.hwnd, self.born, self.ttl = 1, 0.0, 10.0

    monkeypatch.setattr(miniskydive_win, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(miniskydive_win, "motion_enabled", lambda: False)
    monkeypatch.setattr(ui_text, "TextLayer", Layer)
    client._join_old_ink = Mock()
    client._apply_ink({"shape": "label", "params": {"text": "여기", "nx": .95, "ny": .01, "bounds": list(TALL.bounds)}})
    x, y, w, h = shown.pop()
    assert 2560 < x < x + w <= 4000 + 40 and -217 - 40 <= y < -150  # with the soft edge around it
    client._apply_ink({"shape": "label", "params": {"text": "여기", "nx": 1, "ny": 1, "bounds": list(WIDE.bounds)}})
    x, y, w, h = shown.pop()
    assert x + w <= 2560 + 40 and y + h <= 1440 + 40
    client._apply_ink({"shape": "pen", "params": {"norm_points": [[.2, .1], [.4, .1]], "bounds": list(TALL.bounds)}})
    x, y, w, h = shown.pop()
    assert 2820 < x < 2850 and 285 < w < 330 and y < -217 + 256 < y + h
    client.canvas.create_line.assert_not_called()


LEFT, RIGHT = WindowsMonitor((0, 0, 400, 300), (0, 0, 400, 300)), WindowsMonitor((400, 0, 400, 300), (400, 0, 800, 300))


class _TwoMonitors(_World):
    """The user's desktop goes on to a second monitor. The floating bar stays on the first one."""

    def __init__(self, tmp_path, monkeypatch):
        self.orders = {}  # by the title of a task: what its lead does next instead of playing
        for module in (win, runtime, manager):
            monkeypatch.setattr(module, "get_windows_monitors", lambda: [LEFT, RIGHT])
        monkeypatch.setattr(task_crew, "windows_front_bounds", lambda: None)
        monkeypatch.setattr(skydive_session, "sys", SimpleNamespace(platform="win32"))
        super().__init__(tmp_path, monkeypatch)
        self.desk.areas = lambda: [LEFT.work, RIGHT.work]

    latest_app_frame = property(lambda self: self.shot(LEFT.bounds), lambda self, _: None)

    def shot(self, bounds):
        screen = Image.new("RGB", (800, 300), "black")
        for x in reversed(self.desk.windows()):
            screen.paste("white", x.rect)
        x, y, w, h = bounds
        screen.crop((x, y, x + w, y + h)).save(out := io.BytesIO(), "JPEG")
        return ScreenFrame(out.getvalue(), w, h, bounds=bounds)

    def _capture_local_target(self, *, bounds=None, **_how):
        return self.shot(bounds or LEFT.bounds)

    async def _carry_out(self, item):
        if item["line"].startswith("click"):
            x, y = map(int, item["line"].split()[1:3])
            item = {**item, "line": f"click {x + item['shown']['bounds'][0]} {y + item['shown']['bounds'][1]}"}
        await super()._carry_out(item)

    async def act(self, llm, text, messages):
        title = next((self.crew.task_of(lead).title for lead in self.crew._leads if lead.name == llm.name and self.crew.task_of(lead)), "")
        if order := self.orders.pop(title, None):
            yield order
        elif title:
            spot = _white(messages)
            yield f"click {spot[0]} {spot[1]}" if spot else "wait 50"
        else:
            async for line in super().act(llm, text, messages):
                yield line


def test_each_task_sees_the_monitor_with_its_own_window(tmp_path, monkeypatch):
    async def run():
        world = _TwoMonitors(tmp_path, monkeypatch)
        world.answers = {GAMES: [[
            {"op": "open", "what": "Word", "as": "word"},
            {"op": "place", "window": "word", "at": [0, 0, 100, 100], "monitor": 1},
            {"op": "open", "what": OMOK, "as": "omok"},
            {"op": "place", "window": "omok", "at": [0, 0, 100, 100], "monitor": 2},
            {"op": "start", "title": "워드", "job": "워드 작업", "window": "word"},
            {"op": "start", "title": "오목", "job": "오목 플레이", "window": "omok"},
        ]]}
        await world.say("그리스 여행 코스 짜줘")
        await world.until(lambda: "조사를 맡겼어요" in world.said() and world._active_task_id is None)
        await world.say(GAMES)
        await world.until(lambda: world.played("Word") > 2 and world.played(OMOK) > 2)
        assert world.desk.rect("Word") == LEFT.work and world.desk.rect(OMOK) == RIGHT.work
        assert "each sees the one with its own window" in world.managers[0][2]
        leads = {world.crew.task_of(lead).title: lead for lead in world.crew._leads}

        def told(title, since=0):
            return "\n".join(text for name, text in world.asked[since:] if name == leads[title].name)

        def view(title):
            return leads[title].runtime.looks_at

        # Neither of them had to ask for it
        assert "shows only monitor 1" in told("워드") and "shows only monitor 2" not in told("워드")
        assert "shows only monitor 2" in told("오목") and "shows only monitor 1" not in told("오목")

        # It may look at the other one, which the first task does not notice, and goes on there until it looks back
        since, clicks = len(world.asked), world.played("Word")
        world.orders["오목"] = "monitor 1"
        await world.until(lambda: view("오목") == LEFT.bounds and world.played("Word") > clicks + 2)
        assert "shows only monitor 1" in told("오목", since) and "The active window is on monitor 2" in told("오목", since)
        assert view("워드") == LEFT.bounds and leads["오목"].runtime.looks_away
        began = time.monotonic()
        world.orders["오목"] = "monitor 2"
        await world.until(lambda: world.played(OMOK, began) > 1)
        assert view("오목") == RIGHT.bounds and not leads["오목"].runtime.looks_away

        # The view follows the window
        names = {x["title"]: x["window"] for x in await world.crew.room.windows()}
        await world.crew.room.place(names["Word"], [0, 0, 50, 100], 1)
        await world.crew.room.place(names[OMOK], [50, 0, 50, 100], 1)
        began = time.monotonic()
        await world.until(lambda: world.played(OMOK, began) > 1)
        assert view("오목") == LEFT.bounds
        assert not [d for k, d in world.sent if k == "error"]
        await world.close()

    asyncio.run(run())
