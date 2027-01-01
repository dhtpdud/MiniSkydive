"""What the user's computer plays, for the tasks that run: the words, when each sentence began, and the screen around that moment.

The app sends it on a connection of its own (`windows/played_sound.py`), so nothing of it can be taken for the user, who speaks
into the microphone and is heard by the app session. What plays on the AI's own screen comes from the worker there
(`agent_screen/worker.py`) and is read by the helper at work in it (`agent/team.py`).
"""
from __future__ import annotations

import asyncio
import io
import json
import math
import time
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, AsyncIterator

from PIL import Image
from starlette.websockets import WebSocket

from ..audio.asr import make_asr
from ..audio.vad import make_vad
from ..config import VADConfig
from ..types import ScreenFrame, format_ts
from .skydive_session import MEDIA_HEADER

if TYPE_CHECKING:
    from ..agent.runtime import SkyDiveRuntime
    from ..audio.asr import FastASR
    from .skydive_session import SkydiveAppSession

PICTURE, SOUND = 1, 2  # as on the connection of the app session
_RATE = 16000
_WINDOW = 1024  # bytes: as much as the voice detection looks at at once, so that it never has a rest waiting
_WINDOW_S = _WINDOW / 2 / _RATE
_LONGEST_S = 10.0  # a film or a song may go on without a pause: then it is read in parts
_KEPT_S = 30.0
_STILL_S = 0.25  # what was on the screen for less is a step of an animation, and nobody means that
_NEAR = 2  # so many pictures before and after the one that is meant: "the one before that"


class PlayedSpeech:
    """Cuts what is played into sentences, and keeps what was on the screen meanwhile."""

    def __init__(self, cfg: VADConfig) -> None:
        self._vad = make_vad(replace(cfg, sample_rate=_RATE, streaming_partial=False))
        self._noticed_s = math.ceil(cfg.start_ms / 1000 / _WINDOW_S) * _WINDOW_S  # so long speech goes on before it counts as such
        self._rest = bytearray()
        self._began = 0.0
        self._pictures: deque[ScreenFrame] = deque()

    @property
    def goes_on(self) -> bool:
        """Whether somebody is speaking just now."""
        return self._vad.in_speech

    def reset(self) -> None:
        self._vad.reset()
        self._rest.clear()
        self._pictures.clear()

    def see(self, at: float, jpeg: bytes, bounds: tuple[int, int, int, int] | None = None) -> None:
        """The screen, or the monitor with these bounds, looks like this from `at` on."""
        with Image.open(io.BytesIO(jpeg)) as image:
            picture = ScreenFrame(jpeg, *image.size, ts=at, bounds=bounds)
        self._pictures.append(picture)
        while len(self._pictures) > 1 and self._pictures[1].ts < picture.ts - _KEPT_S:
            self._pictures.popleft()

    def hear(self, at: float, pcm: bytes) -> list[tuple[float, bytes]]:
        """This was played from `at` on. Returns the sentences that are over now: when each began, and its sound."""
        self._rest += pcm
        end = at + len(pcm) / 2 / _RATE
        over = []
        while len(self._rest) >= _WINDOW:
            window = bytes(self._rest[:_WINDOW])
            del self._rest[:_WINDOW]
            now = end - len(self._rest) / 2 / _RATE
            events = self._vad.feed(window)
            if any(ev.kind == "speech_start" for ev in events):
                self._began = now - self._noticed_s
            if self._vad.in_speech and now - self._began > _LONGEST_S:
                events += self._vad.flush()
            over += [(self._began, ev.pcm) for ev in events if ev.kind == "speech_end"]
        return over

    def around(self, moment: float) -> list[ScreenFrame]:
        """What was on the screen at that moment, with the pictures before and after it, oldest first."""
        shown = list(self._pictures)
        then = sum(picture.ts <= moment for picture in shown) - 1  # -1: the first one came later
        still = [i for i, picture in enumerate(shown) if i == len(shown) - 1 or shown[i + 1].ts - picture.ts >= _STILL_S]
        near = [*[i for i in still if i < then][-_NEAR:], *([then] if then >= 0 else []), *[i for i in still if i > then][:_NEAR]]
        return [shown[i] for i in near]


class Words:
    """Recognizes what is played, which may be in any language, unlike what the user says.

    Left free, the recognizer takes a short Korean word for Chinese; held to Korean, it writes "That one!" as Korean syllables as soon
    as there is music behind it. So where the two differ, whoever reads it gets both.
    """

    def __init__(self, runtime: SkyDiveRuntime) -> None:
        self._runtime = runtime
        self._free, self._cfg = None, None
        self._loading: asyncio.Task[None] | None = None

    def _ears(self) -> list[FastASR]:
        cfg = self._runtime.cfg.asr
        if not cfg.language:
            return [self._runtime.asr]
        if self._cfg != (free := replace(cfg, language="")):  # the first time, or the settings have changed
            self._free, self._cfg = make_asr(free), free
        return [self._free, self._runtime.asr]

    def get_ready(self) -> None:
        """Load what is needed while the first sentence is still spoken: that takes a second, and a quarter of a GB for good."""
        if self._loading is None and hasattr(ear := self._ears()[0], "prewarm"):
            self._loading = asyncio.create_task(ear.prewarm())
            self._loading.add_done_callback(lambda done: done.cancelled() or done.exception())  # `read` meets it again and tells

    async def read(self, pcm: bytes) -> str:
        heard = await asyncio.gather(*(ear.transcribe(pcm, _RATE) for ear in self._ears()))
        readings = {"".join(filter(str.isalnum, said)).casefold(): said for ev in reversed(heard) if (said := ev.text.strip())}
        readings.pop("", None)  # music is often heard as a lone full stop
        return " / ".join(reversed(readings.values()))


async def sentences(speech: PlayedSpeech, words: Words, at: float, pcm: bytes) -> AsyncIterator[tuple[str, float, list[ScreenFrame]]]:
    """This was played from `at` on. What was said in the sentences that are over now, when each began, and the screen around then."""
    for began, sound in speech.hear(at, pcm):
        started = time.perf_counter()
        try:
            said = await words.read(sound)
        except Exception as exc:
            print(f"[PLAYED] Not recognized: {exc}", flush=True)
            continue
        if said:
            pictures = speech.around(began)
            took = (time.perf_counter() - started) * 1000
            print(f"[PLAYED] {format_ts(began)} {took:.0f}ms -> {len(said)} characters, {len(pictures)} pictures", flush=True)
            yield said, began, pictures
    if speech.goes_on:
        words.get_ready()


async def serve(ws: WebSocket, session: SkydiveAppSession) -> None:
    """Ask the app for what it plays as long as a task runs, and let that task read it."""
    speech = await asyncio.to_thread(PlayedSpeech, session.runtime.cfg.vad)
    words = Words(session.runtime)
    bounds: tuple[int, int, int, int] | None = None

    async def ask() -> None:
        asked = False
        while True:
            if asked != (wanted := session.live_on and session.crew.reads_played):  # muted, it hears nothing at all
                asked = wanted
                if asked:
                    speech.reset()
                await ws.send_text(json.dumps({"listen": asked}))
            await asyncio.sleep(0.1)

    asking = asyncio.create_task(ask())
    try:
        while (msg := await ws.receive())["type"] != "websocket.disconnect":
            if text := msg.get("text"):  # the monitor of the pictures from now on
                bounds = tuple(json.loads(text)["bounds"])
                continue
            raw = msg.get("bytes") or b""
            if len(raw) < MEDIA_HEADER.size:
                continue
            kind, at, _seq = MEDIA_HEADER.unpack_from(raw)
            payload = raw[MEDIA_HEADER.size:]
            if not math.isfinite(at):
                continue
            if kind == PICTURE:
                speech.see(at, payload, bounds)
            elif kind == SOUND and len(payload) % 2 == 0:
                async for said, began, pictures in sentences(speech, words, at, payload):
                    await session.crew.hear_played(said, began, pictures)
    finally:
        asking.cancel()
        await asyncio.gather(asking, return_exceptions=True)
