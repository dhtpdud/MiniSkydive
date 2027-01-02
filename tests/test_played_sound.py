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
from skydive_agent.agent.team import AgentTeam
from skydive_agent.agent_screen import AgentScreen, worker
from skydive_agent.api import played_sound
from skydive_agent.api.played_sound import PICTURE, SOUND, PlayedSpeech
from skydive_agent.api.server import create_app
from skydive_agent.api.skydive_session import MEDIA_HEADER
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, ASRConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore, read_lines
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.agent_screen.browser import HiddenBrowser
from skydive_agent.types import ScreenFrame, format_ts

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LISTEN = worker.Room.listen  # the real one, which `conftest.py` takes away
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
        return image.convert("L").getpixel((image.width - 40, image.height - 60))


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


def test_a_sentence_is_read_already_while_it_goes_on():
    """In the order in which it is told: after how many seconds what was heard of the sentence that began then."""
    class Ears:
        def get_ready(self):
            pass

        async def read(self, pcm):
            return f"{len(pcm) / 2 / RATE:.1f}"

    async def run():
        speech, told, now = PlayedSpeech(VAD), [], 0.0
        sound = _sound((1.0, False), (1.2, True), (0.6, False))
        for at in range(0, len(sound), 320):
            now = at / 2 / RATE
            async for said, began, _pictures in played_sound.sentences(
                    speech, Ears(), T + now, sound[at:at + 320], lambda said, began: told.append((now, began - T, float(said)))):
                told.append(("over", began - T, float(said)))
            await asyncio.sleep(0)
        return told

    *early, (over, began, _) = asyncio.run(run())
    assert over == "over" and len(early) >= 5 and {round(b, 3) for _, b, _ in early} == {round(began, 3)}
    assert early[0][0] < 1.6 and all(0 < now - began < said + 0.2 for now, began, said in early)


def test_speech_without_a_pause_is_read_in_parts():
    speech = PlayedSpeech(VAD)
    over = speech.hear(T, _sound((25.0, True)))
    assert [round(began - T) for began, _pcm in over] == [0, 10]


def test_the_picture_that_was_shown_when_the_word_began():
    speech = PlayedSpeech(VAD)
    for i, at in enumerate((0.0, 0.7, 1.5, 2.1, 2.9, 3.6)):
        speech.see(T + at, _picture(i * 40).jpeg_bytes)
    assert [p.ts - T for p in speech.around(T + 1.499)] == pytest.approx([0.0, 0.7, 1.5, 2.1])
    assert [p.ts - T for p in speech.around(T + 1.501)] == pytest.approx([0.0, 0.7, 1.5, 2.1, 2.9])
    assert [p.ts - T for p in speech.around(T - 1)] == pytest.approx([0.0, 0.7])  # nothing is known about that moment
    # The steps of an animation are not what "the one before" means
    for i in range(5):
        speech.see(T + 4.3 + i * 0.1, _picture(i * 40 + 20).jpeg_bytes)
    assert [p.ts - T for p in speech.around(T + 4.9)] == pytest.approx([2.9, 3.6, 4.7])


def test_who_speaks_is_in_the_picture_however_small_they_come_up():
    def screen(face: bool) -> bytes:
        image = Image.new("RGB", (1280, 720), (20, 60, 70))
        if face:
            image.paste((230, 200, 180), (610, 190, 660, 235))
        out = io.BytesIO()
        image.save(out, "JPEG")
        return out.getvalue()

    speech, shown = PlayedSpeech(VAD), {at: screen(at == 5.1) for at in (0.0, 5.1, 7.2)}
    speech.see(T - 3, _picture(200).jpeg_bytes)
    for at, jpeg in shown.items():
        speech.see(T + at, jpeg)
    for began, face in ((4.0, 0.0), (5.0, 5.1), (5.2, 5.1), (9.0, 7.2)):  # the name of a caller comes up a moment after the first word
        before, then = speech.around(T + began)
        assert then.jpeg_bytes == shown[face] and then.ts <= T + began and before.ts == T - 3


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

    def stream_deep_action(self, messages):  # solo: one model does it all
        return self.stream_fast_action(messages)

    async def reflect_low_thinking(self, messages):
        return LLMCallResult(content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}), elapsed_ms=1.0)


def _runtime(tmp_path, llm, **agent) -> SkyDiveRuntime:
    cfg = AppConfig(vad=VAD, context=ContextConfig(runs_dir=str(tmp_path), prefill_on_rollover=False),
                    agent=AgentConfig(dry_run=True, post_action_settle_ms=0, **agent))
    return SkyDiveRuntime(cfg, llm=llm, asr=MockASR("That one!"), history=HistoryStore(tmp_path, session_id="played"),
                          frame_provider=lambda seq: _picture(250))


@pytest.mark.parametrize("mode", ["normal", "deep"])
def test_the_next_step_reads_it_once_with_the_screen_then_and_now(tmp_path, mode):
    shown = [_picture(40 * i, T + 0.7 * i) for i in range(4)]

    def before(step):
        if step == 1:
            rt.hear_played("That one!", T + 0.9, shown)
            rt.hear_played("The one before that.", T + 1.45, shown)

    llm = _LLM(["click 5 5\n", "click 6 6\n"], before)
    rt = _runtime(tmp_path, llm, mode=mode)
    asyncio.run(rt.submit_text("play the game", wait=True))
    first, second, third = llm.texts[:3]
    assert "That one!" not in first and "That one!" not in third
    assert f'- began at {format_ts(T + 0.9)}: "That one!" (on the screen at that moment: image 2)' in second
    assert '"The one before that." (on the screen at that moment: image 3)' in second
    assert "NOT the user" in second and "images right after this text" in second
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


def test_what_is_said_meanwhile_holds_back_the_rest_of_a_reply(tmp_path):
    def before(step):
        if step == 1:
            asyncio.get_running_loop().call_later(0.1, lambda: rt.hear_played("No, stop!", T, []))

    llm = _LLM(["click 5 5\nwait 2000\nclick 6 6\n"], before)
    rt = _runtime(tmp_path, llm, mode="deep")
    asyncio.run(rt.submit_text("play the game", wait=True))
    done = str([m["content"] for m in rt.memory.messages() if m["role"] == "assistant"])
    assert '"No, stop!"' in llm.texts[1] and "`click 6 6` and the lines after it were NOT carried out: something has been said" in done


@pytest.mark.parametrize("to_it", [False, True], ids=["played", "said by the user"])
def test_words_older_than_what_it_does_neither_stop_it_halfway_nor_hide_what_comes_of_it(tmp_path, to_it):
    """It had read them on the screen already, or it reads them next. What the user says is heeded at once."""
    asked: list[float] = []

    def before(step):
        asked.append(time.monotonic())
        if step == 1:
            rt.hear("Not that!") if to_it else rt.hear_played("Move the sun to the left.", T, [])

    llm = _LLM(["click 5 5\nwait 300\nclick 6 6\nwait 2500\n"], before)
    rt = _runtime(tmp_path, llm, mode="deep")
    asyncio.run(rt.submit_text("do what your partner says", wait=True))
    done = str([m["content"] for m in rt.memory.messages() if m["role"] == "assistant"])
    assert ("NOT carried out: something has been said" in done) == to_it
    assert asked[1] - asked[0] < 0.3 if to_it else '"Move the sun to the left."' in llm.texts[1] and 1.25 < asked[1] - asked[0] < 1.8


def test_where_the_screen_is_watched_all_the_time_older_words_do_not_make_it_wait_for_rest(tmp_path):
    """What comes up later than that is noticed while the model is at work."""
    asked: list[float] = []

    def before(step):
        asked.append(time.time())
        if step == 1:
            rt.hear_played("Move the sun to the left.", T, [])

    llm = _LLM(["click 5 5\nwait 300\nclick 6 6\nwait 2500\n"], before)
    rt = _runtime(tmp_path, llm, mode="deep")
    rt._turned_at, rt._turned = lambda: asked[0] + 0.5 if asked and time.time() >= asked[0] + 0.5 else 0.0, lambda look, settled: None
    asyncio.run(rt.submit_text("do what your partner says", wait=True))
    assert '"Move the sun to the left."' in llm.texts[1] and 0.65 < asked[1] - asked[0] < 1.0


def test_who_acts_is_told_that_somebody_is_just_speaking(tmp_path):
    llm = _LLM(["click 5 5\n"])
    rt = _runtime(tmp_path, llm, mode="deep")
    rt.played_goes_on = lambda: len(llm.texts) == 0
    asyncio.run(rt.submit_text("play the game", wait=True))
    assert ["is speaking on this computer just now" in text for text in llm.texts] == [True, False]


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
    words = played_sound.Words(SimpleNamespace(cfg=cfg, asr=MockASR(fixed)))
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


class _Ears:
    """In place of `windows.played_sound.PlayedSound`."""

    def __init__(self, on_sound, on_picture, look, *, closely):
        assert closely  # a wait ends early there, so what comes up later must be seen at once
        self.on_sound, self.on_picture, self.look, self.closed = on_sound, on_picture, look, False

    def close(self):
        self.closed = True


@pytest.mark.parametrize("mode", ["normal", "deep"])
def test_a_helper_reads_what_is_said_on_the_ais_own_screen(tmp_path, monkeypatch, mode):
    """From the sound inside that session to the helper's next question, over the real connection between the two."""
    from test_agent_team import _Desk, _Hands

    monkeypatch.setitem(sys.modules, "windows.played_sound", SimpleNamespace(PlayedSound=_Ears))
    monkeypatch.setattr(worker.Room, "listen", LISTEN)
    monkeypatch.setattr("skydive_agent.agent.team._SETTLE_MS", 0)

    def play(ears):
        began = time.time() - 2.1
        for i in range(3):
            ears.on_picture(began + 0.7 * i, _picture(40 * i))
        ears.on_sound(began, _sound((1.0, False), (0.6, True), (0.5, False)))

    async def run():
        import uvicorn
        from starlette.applications import Starlette
        from starlette.routing import WebSocketRoute

        desk = _Desk()
        room = worker.Room(desk, _Hands(desk))
        screen = AgentScreen(0, lambda: None)
        screen._token = "t"
        server = uvicorn.Server(uvicorn.Config(Starlette(routes=[WebSocketRoute("/w", screen.serve)]), port=0, log_level="error"))
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        inside = asyncio.create_task(worker.serve(f"ws://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/w?token=t", room))
        while not screen.ready:
            await asyncio.sleep(0.01)

        heard = []

        def before(step):
            if step == 1:
                assert not room._ears  # nobody listens before a program is open there
            elif room._ears and not heard:
                heard.append(next(iter(room._ears.values())))
                threading.Thread(target=play, args=(heard[0],)).start()  # from a thread, as in reality

        llm = _LLM(['open_app "game"\n'] + ["wait 2500\n"] * 4, before)
        rt, reports = _runtime(tmp_path, llm, mode=mode), asyncio.Queue()
        rt.cfg.agent.dry_run = False
        monkeypatch.setattr(AgentTeam, "apps", True)
        team = rt.agents = AgentTeam(screen, HiddenBrowser(), rt, lambda *report: reports.put(report))
        await team.order("play", ["play the game"])
        _, report = await asyncio.wait_for(reports.get(), 20)
        assert "(completed)" in report
        told = [(text, shades) for text, shades in zip(llm.texts, llm.shades) if '"That one!"' in text]
        assert len(told) == 1 and "(on the screen at that moment: image 2)" in told[0][0] and "NOT the user" in told[0][0]
        assert told[0][1][:3] == pytest.approx([0, 40, 80], abs=3)
        # What passed while it waited, and last the picture that it took itself: the others are smaller, so a place read off them would be wrong
        assert "Motion sequence attached" in told[0][0] and told[0][1][3:] == pytest.approx([0, 40, 80, 255], abs=3)
        for _ in range(100):
            if heard[0].closed:
                break
            await asyncio.sleep(0.02)
        assert heard[0].closed and not screen._ears and not room._ears
        assert _shade(heard[0].look()) > 200  # it looks without a turn at the mouse
        room.listen(next(iter(room._gone)), True)
        assert not room._ears  # one that has left does not listen again
        inside.cancel()
        server.should_exit = True
        await asyncio.gather(inside, serving, return_exceptions=True)
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), 50))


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
@pytest.mark.parametrize("silent", [False, True])
def test_only_another_picture_is_delivered_with_the_time_it_came(silent):
    """`silent`: on the AI's own screen also while nothing plays."""
    from windows import played_sound as client

    began = time.perf_counter()
    seen = []

    def look():
        return _picture(40 * int((time.perf_counter() - began) / 0.35), ts=0.0)

    source = client.PlayedSound.__new__(client.PlayedSound)
    source._stop, source._loud_at, source._epoch, source._look = threading.Event(), began - 600 * silent, 0.0, look
    source._closely = silent
    source._on_picture = lambda at, picture: seen.append((at - began, _shade(picture)))
    threading.Timer(1.3, source._stop.set).start()
    source._watch()
    assert [shade for _at, shade in seen] == pytest.approx([0, 40, 80, 120], abs=3)
    assert all(-0.01 <= at - 0.35 * i < 0.2 for i, (at, _shade_) in enumerate(seen))


def test_nobody_speaks_any_more_once_no_sound_comes(monkeypatch):
    """Headphones pulled out in the middle of a word: what listens gets nothing more, not even silence."""
    speech = PlayedSpeech(VAD)
    speech.hear(T, _sound((0.5, False), (0.8, True)))
    assert speech.goes_on
    now = time.monotonic()
    monkeypatch.setattr(played_sound.time, "monotonic", lambda: now + 1.5)
    assert not speech.goes_on


def test_words_from_before_the_last_command_do_not_end_a_wait_for_a_place(tmp_path):
    """They are read with the next picture. Words that come while it waits do end it, and that is no success."""
    asked: list[float] = []

    def before(step):
        asked.append(time.monotonic())
        if step == 1:
            rt.hear_played("Move the sun to the left.", T, [])
        if step == 2:
            asyncio.get_running_loop().call_later(0.2, lambda: rt.hear_played("Stop!", T, []))

    llm = _LLM(["click 5 5\nwait 700 300 300\n", "wait 5000 300 300\n"], before)
    rt = _runtime(tmp_path, llm, mode="deep")

    async def glance(mode="L"):
        return Image.new("L", (320, 180), 90).convert(mode)

    rt._glance = glance
    asyncio.run(rt.submit_text("do what your partner says", wait=True))
    assert asked[1] - asked[0] > 0.65 and asked[2] - asked[1] < 1.5
    assert "ended early: something has been said, and nothing has come there yet" in llm.texts[2]


@pytest.mark.parametrize(("end", "replies"), [
    ('done "ok"', 1),
    ('say "Saved."\ndone "ok"', 2),  # it may have to say something else now, but is not asked that again and again
])
def test_a_task_that_is_done_is_not_held_up_by_what_is_played(tmp_path, end, replies):
    def before(step):
        asyncio.get_running_loop().call_later(0.1, lambda: rt.hear_played("And now the news.", T + step, []))

    said, llm = [], _LLM([f"click 5 5\nwait 1500\n{end}\n"] * 6, before)
    rt = _runtime(tmp_path, llm, mode="deep")
    rt.on_event(lambda ev: said.append(ev.data["text"]) if ev.type == "assistant.reply" else None)
    assert asyncio.run(rt.submit_text("close the window", wait=True))["status"] == "completed"
    assert len(llm.texts) == replies and said == ["Saved."] * (replies > 1)


def test_what_it_waited_for_has_not_come_because_somebody_sings(tmp_path):
    def before(step):
        asyncio.get_running_loop().call_later(0.2, lambda: rt.hear_played("And now the news.", T + step, []))

    llm = _LLM(['wait 3000 300 300 green\ndone "It is green now"\n'], before)
    rt = _runtime(tmp_path, llm, mode="deep")

    async def glance(mode="L"):
        return Image.new("L", (320, 180), 90).convert(mode)

    rt._glance = glance
    asyncio.run(rt.submit_text("tell me when it is green", wait=True))
    assert len(llm.texts) == 2
