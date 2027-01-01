"""What the PC itself plays reaches the running task, with its time and the screen then, and is never taken for the user."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api import played_sound
from skydive_agent.api.played_sound import PICTURE, SOUND, PlayedSpeech
from skydive_agent.api.server import create_app
from skydive_agent.api.skydive_session import MEDIA_HEADER
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, ASRConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore, read_lines
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame, format_ts

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RATE = 16000
T = 1_800_000_000.0
MONITOR = (0, 0, 640, 360)
VAD = VADConfig(backend="energy", start_ms=90, hangover_ms=300)


def _picture(shade: int, ts: float = T, bounds=MONITOR) -> ScreenFrame:
    out = io.BytesIO()
    Image.new("RGB", (640, 360), (shade, shade, shade)).save(out, "JPEG")
    return ScreenFrame(out.getvalue(), 640, 360, ts=ts, bounds=bounds)


def _sound(*parts: tuple[float, bool]) -> bytes:
    """Seconds of a loud tone (True) or of silence, one after the other."""
    return b"".join((8000 * loud * np.sin(np.arange(round(s * RATE)) / 5)).astype(np.int16).tobytes() for s, loud in parts)


def _shade(frame: ScreenFrame) -> int:
    with Image.open(io.BytesIO(frame.jpeg_bytes)) as image:
        return image.convert("L").getpixel((600, 300))


def test_every_sentence_has_the_moment_it_began():
    speech = PlayedSpeech(VAD)
    sound = _sound((1.0, False), (0.6, True), (0.7, False), (0.5, True), (0.6, False))
    over = []
    for at in range(0, len(sound), 320):  # 10 ms at a time, as Windows delivers it
        over += speech.hear(T + at / 2 / RATE, sound[at:at + 320])
    assert [began - T for began, _pcm in over] == pytest.approx([1.0, 2.3], abs=0.033)
    # After a pause in which the output reported nothing at all, the times count anew
    later = [began for at in range(0, len(sound), 320) for began, _ in speech.hear(T + 60 + at / 2 / RATE, sound[at:at + 320])]
    assert [began - T for began in later] == pytest.approx([61.0, 62.3], abs=0.033)


def test_speech_without_a_pause_is_read_in_parts():
    speech = PlayedSpeech(VAD)
    over = speech.hear(T, _sound((25.0, True)))
    assert [round(began - T) for began, _pcm in over] == [0, 10]


def test_the_picture_that_was_shown_when_the_word_began():
    speech = PlayedSpeech(VAD)
    for i, at in enumerate((0.0, 0.7, 1.5, 2.1, 2.9, 3.6)):
        speech.see(_picture(i * 40, T + at))
    assert [p.ts - T for p in speech.around(T + 1.499)] == pytest.approx([0.0, 0.7, 1.5, 2.1])
    assert [p.ts - T for p in speech.around(T + 1.501)] == pytest.approx([0.0, 0.7, 1.5, 2.1, 2.9])
    assert [p.ts - T for p in speech.around(T - 1)] == pytest.approx([0.0, 0.7])  # nothing is known about that moment
    # The steps of an animation are not what "the one before" means
    for i in range(5):
        speech.see(_picture(i * 40 + 20, T + 4.3 + i * 0.1))
    assert [p.ts - T for p in speech.around(T + 4.9)] == pytest.approx([2.9, 3.6, 4.7])


class _LLM:
    """`turns`: what the acting model answers, step by step. Keeps the text and the pictures of every question."""

    last_ttft_ms, last_usage, on_thought = 1.0, {}, None

    def __init__(self, turns, before=lambda _step: None):
        self.turns, self.before, self.texts, self.shades = list(turns), before, [], []

    async def stream_fast_action(self, messages):
        content = messages[-1]["content"]
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        self.texts.append("".join(p.get("text", "") for p in parts))
        pictures = [base64.b64decode(p["image_url"]["url"].split(",", 1)[1]) for p in parts if p["type"] == "image_url"]
        self.shades.append([_shade(ScreenFrame(p, 1, 1)) for p in pictures])
        self.before(len(self.texts))
        yield self.turns.pop(0) if self.turns else 'done "ok"\n'

    async def reflect_low_thinking(self, messages):
        return LLMCallResult(content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}), elapsed_ms=1.0)


def _runtime(tmp_path, llm, **agent) -> SkyDiveRuntime:
    cfg = AppConfig(vad=VAD, context=ContextConfig(runs_dir=str(tmp_path), prefill_on_rollover=False),
                    agent=AgentConfig(dry_run=True, post_action_settle_ms=0, **agent))
    return SkyDiveRuntime(cfg, llm=llm, asr=MockASR("That one!"), history=HistoryStore(tmp_path, session_id="played"),
                          frame_provider=lambda seq: _picture(250))


def test_the_next_step_reads_it_once_with_the_screen_then_and_now(tmp_path):
    shown = [_picture(40 * i, T + 0.7 * i) for i in range(4)]

    def before(step):
        if step == 1:
            rt.hear_played("That one!", T + 0.9, shown)
            rt.hear_played("The one before that.", T + 1.45, shown)

    llm = _LLM(["click 5 5\n", "click 6 6\n"], before)
    rt = _runtime(tmp_path, llm)
    asyncio.run(rt.submit_text("play the game", wait=True))
    first, second, third = llm.texts[:3]
    assert "That one!" not in first and "That one!" not in third
    assert f'- began at {format_ts(T + 0.9)}: "That one!" (on the screen at that moment: image 2)' in second
    assert '"The one before that." (on the screen at that moment: image 3)' in second
    assert "NOT the user" in second
    assert "That one!" not in re.search(r"^Goal: .*$", second, re.M)[0]  # it does not become part of the request
    assert llm.shades[1] == pytest.approx([0, 40, 80, 120, 250], abs=3)  # the screen now is the last one
    kept = [line for line in read_lines(rt.history.history_path) if "That one!" in line]
    assert kept and all("[USER" not in line for line in kept)


def test_what_is_said_ends_a_wait_but_a_movement_no_longer_does(tmp_path):
    def before(step):
        if step == 1:
            rt.hear_played("Ready?", T, [])
        if step == 2:  # it waits for the next words
            loop = asyncio.get_running_loop()
            loop.call_later(0.1, lambda: rt.push_live_stream_update(frame=_picture(90), change_ratio=0.5))
            loop.call_later(0.5, lambda: rt.hear_played("Now!", T + 1, []))
            began.append(time.monotonic())
        if step == 3:
            began.append(time.monotonic())

    began: list[float] = []
    llm = _LLM(["wait 100\n", "wait 2500\n"], before)
    rt = _runtime(tmp_path, llm)
    asyncio.run(rt.submit_text("play the game", wait=True))
    assert '"Now!"' in llm.texts[2]
    assert 0.45 < began[1] - began[0] < 1.2


@pytest.mark.parametrize(("longest_burst", "asked_at"), [(24, 13), (8, 12)])
def test_who_listens_is_not_taken_for_stuck(tmp_path, longest_burst, asked_at):
    """Otherwise the planner thinks for many seconds in the middle of the game. But a film that talks all the time must not keep it away for good."""
    llm = _LLM(["wait 50\n"] * 12, lambda step: rt.hear_played(f"word {step}", T + step, []))
    rt = _runtime(tmp_path, llm, fast_burst_max_steps=longest_burst)
    planned = []
    llm.reflect_low_thinking = lambda messages, real=llm.reflect_low_thinking: planned.append(len(llm.texts)) or real(messages)
    asyncio.run(rt.submit_text("play the game", wait=True))
    assert planned == [asked_at]  # 13: only once it was done


def test_it_keeps_no_finished_task_going_and_nobody_reads_it_afterwards(tmp_path):
    llm = _LLM(['done "ok"\n'], lambda step: step == 1 and rt.hear_played("Level two!", T, []))
    rt = _runtime(tmp_path, llm)
    assert not rt.reads_played
    asyncio.run(rt.submit_text("play the game", wait=True))
    assert len(llm.texts) == 1 and not rt.reads_played
    asyncio.run(rt.submit_text("something else", wait=True))
    assert "Level two!" not in "".join(llm.texts)


def test_pictures_of_another_monitor_are_left_out(tmp_path):
    llm = _LLM(["click 5 5\n"], lambda step: step == 1 and rt.hear_played("That one!", T, [_picture(40, T, (640, 0, 640, 360))]))
    rt = _runtime(tmp_path, llm)
    asyncio.run(rt.submit_text("play the game", wait=True))
    assert '"That one!"\n' in llm.texts[1] and "image 1" not in llm.texts[1]


@pytest.mark.parametrize(("free", "fixed", "said"), [
    ("That one!", "답1.", "That one! / 답1."),  # the PC speaks another language than the user
    ("凑合。", "저거.", "凑合。 / 저거."),
    ("That one!", "that one", "That one!"),
    (".", "", ""),  # music
])
def test_both_readings_are_given_where_they_differ(monkeypatch, free, fixed, said):
    made = []
    monkeypatch.setattr(played_sound, "make_asr", lambda cfg: made.append(cfg) or MockASR(free))
    cfg = AppConfig(asr=ASRConfig(language="ko"))
    words = played_sound._Words(SimpleNamespace(runtime=SimpleNamespace(cfg=cfg, asr=MockASR(fixed))))
    assert asyncio.run(words.read(b"")) == said
    assert [c.language for c in made] == [""] and cfg.asr.language == "ko"


def test_from_the_app_to_the_running_task(tmp_path):
    """Over the real connections: asked for while a task runs, heard, and read by the task. The user has said nothing."""
    go_on = threading.Event()
    llm = _LLM(["wait 50\n"] * 400)
    rt = _runtime(tmp_path, llm)
    plain = llm.stream_fast_action

    async def paced(messages):
        await asyncio.sleep(0.02)
        if go_on.is_set():
            llm.turns.clear()
        async for line in plain(messages):
            yield line

    llm.stream_fast_action = paced
    with TestClient(create_app(runtime=rt)) as client, client.websocket_connect("/v1/session") as app:
        with client.websocket_connect("/v1/played?pid=1") as stranger, pytest.raises(Exception):
            stranger.receive_json()
        app.send_json({"type": "session.create", "data": {"mode": "dry-run", "live": True, "pid": 4711}})
        app.send_json({"type": "input.text.append", "data": {"text": "play the game"}})
        while app.receive_json()["type"] != "task.updated":
            pass
        with client.websocket_connect("/v1/played?pid=4711") as played:
            assert played.receive_json() == {"listen": True}
            now = time.time()
            played.send_json({"bounds": MONITOR})
            for i in range(3):
                played.send_bytes(MEDIA_HEADER.pack(PICTURE, now + 0.7 * i, 0) + _picture(40 * i).jpeg_bytes)
            played.send_bytes(MEDIA_HEADER.pack(SOUND, now, 0) + _sound((1.0, False), (0.6, True), (0.5, False)))
            deadline = time.monotonic() + 10
            while not (told := [t for t in llm.texts if "That one!" in t]) and time.monotonic() < deadline:
                time.sleep(0.02)
            app.send_json({"type": "live.stop", "data": {}})
            assert played.receive_json() == {"listen": False}  # muted: nothing is listened to
        go_on.set()
        session = client.app.state.sessions.apps()[0]
        assert len(told) == 1 and "on the screen at that moment: image 2" in told[0]
        assert session._last_partial_text == "" and not session._voice_goal and not session.runtime.vad.in_speech


windows_only = pytest.mark.skipif(sys.platform != "win32", reason="the client needs Windows")


@windows_only
def test_silence_follows_when_the_output_stops_reporting():
    """Windows delivers nothing while no program plays, and without silence the last sentence would never be over."""
    from windows import played_sound as client

    source = client.PlayedSound.__new__(client.PlayedSound)
    heard = []
    source._stop, source._loud_at, source._epoch = threading.Event(), -60.0, 1000.0
    source._on_sound = lambda at, pcm: heard.append((at, pcm))
    began = int(time.perf_counter() * 1e7)
    packets = [[(began, _sound((0.1, True)))]]

    class Output:
        def read(self):
            return packets.pop() if packets else []

    threading.Timer(1.6, source._stop.set).start()
    source._pass_on(Output(), lambda: True)
    assert heard[0][0] == pytest.approx(1000 + began / 1e7) and source._loud_at > 0
    at = heard[0][0]
    for when, pcm in heard:  # without a gap
        assert when == pytest.approx(at, abs=1e-3)
        at += len(pcm) / 2 / RATE
    assert not any(any(pcm) for _at, pcm in heard[1:]) and 1.0 < at - heard[0][0] < 1.4  # and not for ever


@windows_only
def test_only_another_picture_is_delivered_with_the_time_it_came():
    from windows import played_sound as client

    began = time.perf_counter()
    seen = []

    def look():
        return _picture(40 * int((time.perf_counter() - began) / 0.35), ts=0.0)

    source = client.PlayedSound.__new__(client.PlayedSound)
    source._stop, source._loud_at, source._epoch, source._look = threading.Event(), began, 0.0, look
    source._on_picture = lambda at, picture: seen.append((at - began, _shade(picture)))
    threading.Timer(1.3, source._stop.set).start()
    source._watch()
    assert [shade for _at, shade in seen] == pytest.approx([0, 40, 80, 120], abs=3)
    assert all(-0.01 <= at - 0.35 * i < 0.2 for i, (at, _shade_) in enumerate(seen))
