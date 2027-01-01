"""A backend whose event loop stands still keeps its websocket open: the Windows bar has to notice by itself, and only then."""
from __future__ import annotations

import asyncio
import io
import logging
import math
import queue
import socket
import sys
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skydive_agent import cli
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from windows import miniskydive_win, ui_theme


@pytest.fixture
def backend(tmp_path):
    """The real server on a free port, and its loop."""
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = cfg.context.restore_recent_memory = False
    cfg.agent.device_target = "windows"
    app = create_app(runtime=SkyDiveRuntime(cfg, llm=SimpleNamespace(last_usage={}, aclose=lambda: asyncio.sleep(0)), asr=MockASR(),
                                            history=HistoryStore(tmp_path, session_id="silent")))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server, loop = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")), asyncio.new_event_loop()
    thread = threading.Thread(target=lambda: loop.run_until_complete(server.serve()), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started
    yield SimpleNamespace(port=port, loop=loop)
    server.should_exit = True
    thread.join(10)
    loop.close()


def _client(port=0):
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.ws_url = f"ws://127.0.0.1:{port}/v1/session"
    client.ui_queue, client.stop_flag, client.out_queue = queue.Queue(), threading.Event(), object()
    client.p, client.ui_language_pref = ui_theme.get_palette("light"), "ko"
    client._rich_ui = client.live_on = client._reachable = client._backend_working = True
    client.status_label, client.tasks_history = "Working", [{"state": "active"}]
    client._settings_win = client._reply_win = None
    client._redraw_rich_bar = Mock()

    def show(_text, *, is_warning):
        client._reply_win, client._reply_expiry = object(), 8.0

    client._show_reply_card = Mock(side_effect=show)
    client._clear_reply = Mock(side_effect=lambda: setattr(client, "_reply_win", None))
    return client


def _watch(client, monkeypatch, every, within):
    monkeypatch.setattr(miniskydive_win, "_ASK_EVERY_S", every)
    monkeypatch.setattr(miniskydive_win, "_ANSWER_WITHIN_S", within)
    thread = threading.Thread(target=client._watch_backend, daemon=True)
    thread.start()
    return thread


def test_a_backend_that_hangs_is_shown_until_it_answers_again(backend, monkeypatch):
    client, go_on = _client(backend.port), threading.Event()
    watch = _watch(client, monkeypatch, 0.1, 0.5)
    bar = lambda: client._status_visual(client.status_label)  # noqa: E731
    try:
        with pytest.raises(queue.Empty):
            client.ui_queue.get(timeout=0.5)
        assert bar()[0] == "실행 중"

        backend.loop.call_soon_threadsafe(go_on.wait)
        kind, silent = client.ui_queue.get(timeout=5)
        assert (kind, silent) == ("silent", True)
        client._show_silence(silent)
        assert bar() == ("응답 없음", client.p["rose"], False, False)
        client.status_label = "Reconnecting"  # the websocket may give up meanwhile
        assert bar()[0] == "응답 없음"
        assert "다시 실행" in client._show_reply_card.call_args.args[0] and client._reply_expiry == math.inf
        assert not client._reachable
        with pytest.raises(queue.Empty):  # said once
            client.ui_queue.get(timeout=1.5)

        go_on.set()
        kind, silent = client.ui_queue.get(timeout=5)
        assert (kind, silent) == ("silent", False)
        client.status_label = "Working"
        client._show_silence(silent)
        assert bar()[0] == "실행 중" and client._reachable and client._reply_win is None
    finally:
        go_on.set()
        client.stop_flag.set()
        watch.join(5)


def test_a_slow_backend_is_not_reported(backend, monkeypatch):
    """It stands still again and again, each time for longer than one answer may take, but it goes on in between."""
    client, asked = _client(backend.port), queue.Queue()
    opener = miniskydive_win._NO_PROXY_OPENER

    def ask(url, timeout):
        try:
            answer = io.BytesIO(opener.open(url, timeout=timeout).read())  # it can also stand still in the middle of an answer
        except Exception as exc:
            asked.put(type(exc))
            raise
        asked.put(None)
        return answer

    monkeypatch.setattr(miniskydive_win, "_NO_PROXY_OPENER", SimpleNamespace(open=ask))
    watch = _watch(client, monkeypatch, 0.1, 1.0)
    try:
        assert asked.get(timeout=5) is None
        for _ in range(2):
            backend.loop.call_soon_threadsafe(time.sleep, 1.3)
            while (missed := asked.get(timeout=5)) is None:  # answered before it stood still
                pass
            assert missed is TimeoutError
            assert asked.get(timeout=5) is None
        assert client.ui_queue.empty()
    finally:
        client.stop_flag.set()
        watch.join(5)


def test_what_counts_as_silence(monkeypatch):
    late, late_to_connect = TimeoutError(), urllib.error.URLError(TimeoutError())
    gone = urllib.error.URLError(ConnectionRefusedError())
    client, answered = _client(), Mock()
    answers = [None, late, None,  # the PC slept while one was on its way
               gone, gone, gone, None,  # not started yet, or it has ended: the bar says "reconnecting"
               late, late_to_connect, late, gone, None]  # it hangs, and is ended and started again

    def ask(_url, timeout):
        answer = answers.pop(0)
        if not answers:
            client.stop_flag.set()
        if answer:
            raise answer
        return answered

    monkeypatch.setattr(miniskydive_win, "_NO_PROXY_OPENER", SimpleNamespace(open=ask))
    watch = _watch(client, monkeypatch, 0, 1)
    watch.join(5)
    assert not answers and list(client.ui_queue.queue) == [("silent", True), ("silent", False)]
    answered.read.assert_called()  # closed unread, it is cut off, and the backend may never quit


def test_the_questions_of_the_bar_do_not_fill_the_log(monkeypatch, capsys):
    log = logging.getLogger("uvicorn.access")
    for name in ("filters", "handlers"):
        monkeypatch.setattr(log, name, [])
    monkeypatch.setattr(log, "propagate", log.propagate)
    monkeypatch.setattr(log, "level", log.level)
    monkeypatch.setattr("skydive_agent.api.server.create_app", lambda _cfg: None)

    def run(app, **server):
        uvicorn.Config(app, **server)  # sets up the log
        for method, path in (("GET", "/v1/config"), ("POST", "/v1/config"), ("GET", "/health")):
            log.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5", method, path, "1.1", 200)

    monkeypatch.setattr(uvicorn, "run", run)
    cli.main(["serve", "--port", "1"])
    out = capsys.readouterr().out
    assert "GET /v1/config" not in out and "POST /v1/config" in out and "GET /health" in out


def test_the_server_ends_although_python_waits_for_a_lost_connection(monkeypatch):
    """Seen on 2027-01-01: the app was closed, and its backend stayed in `Server.wait_closed`."""
    ended = []

    async def app(scope, receive, send):
        assert scope["type"] == "lifespan"
        for step in ("startup", "shutdown"):
            await receive()
            await send({"type": f"lifespan.{step}.complete"})
        ended.append(True)  # here the agents and their screen are stopped

    async def for_ever(_server):
        await asyncio.Event().wait()

    async def serve(given):
        assert 0 < given["timeout_graceful_shutdown"] <= 5
        server = uvicorn.Server(uvicorn.Config(app, **{**given, "port": 0, "timeout_graceful_shutdown": 0.1, "log_config": None}))
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        server.should_exit = True
        await asyncio.wait_for(serving, 5)

    monkeypatch.setattr("skydive_agent.api.server.create_app", lambda _cfg: None)
    monkeypatch.setattr(asyncio.base_events.Server, "wait_closed", for_ever)
    monkeypatch.setattr(uvicorn, "run", lambda _app, **given: asyncio.run(serve(given)))
    cli.main(["serve"])
    assert ended
