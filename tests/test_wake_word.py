"""Wake word gate, idle timeout and enrolled-voice check on the open-microphone path of /v1/session."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.testclient import TestClient

from skydive_agent import config
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.api.skydive_session import MEDIA_HEADER, SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.audio.wake import SpeakerVerifier, split_wake_word
from skydive_agent.config import AgentConfig, AppConfig, VADConfig, VoiceConfig, load_config
from skydive_agent.context.history_store import HistoryStore

WORDS = ["헤이 스카이", "hey sky"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("헤이스카이.", ("", "")),
        ("헤이, 스카이! 크롬 열어 줘.", ("", "크롬 열어 줘.")),
        ("헤이스카이크롬 열어줘", ("", "크롬 열어줘")),
        ("헤이 스카이야 메모장 열어 줘.", ("", "메모장 열어 줘.")),
        ("음 헤이 스카이 멈춰", ("음", "멈춰")),
        ("Hey, Sky. Open Chrome", ("", "Open Chrome")),
        ("hey skype", None),
        ("해외 스카이 채널 틀어 줘.", None),
        ("스카이다이빙 영상 봤어.", None),
        ("", None),
    ],
)
def test_split_wake_word(text, expected):
    assert split_wake_word(text, WORDS) == expected


def test_blank_wake_words_never_match_and_a_plain_string_is_one_word(tmp_path):
    assert split_wake_word("아무 말", ["", " ,"]) is None
    path = tmp_path / "config.toml"
    path.write_text('[voice]\nwake_enabled = true\nwake_words = "자비스"\n', encoding="utf-8")
    assert load_config(path).voice.wake_words == ["자비스"]


@pytest.mark.parametrize(
    ("ui", "region", "apple", "lang", "expected"),
    [
        (0x412, 0x412, '(\n    "ko-KR"\n)', "ko_KR.UTF-8", "ko"),
        (0x409, 0x412, '(\n    "en-KR",\n    "ko-KR"\n)', "ko", "ko"),  # English display, Korean user
        (0x409, 0x409, '(\n    "en-KR"\n)', "en_US.UTF-8", ""),
        (0x411, 0x411, '(\n    "ja-JP"\n)', "kok_IN", ""),  # Konkani is not Korean
        (0x804, 0x804, "", "", ""),
    ],
)
def test_speech_language_follows_the_user(monkeypatch, tmp_path, ui, region, apple, lang, expected):
    kernel32 = SimpleNamespace(GetUserDefaultUILanguage=lambda: ui, GetUserDefaultLCID=lambda: region)
    monkeypatch.setattr(config.ctypes, "windll", SimpleNamespace(kernel32=kernel32), raising=False)
    monkeypatch.setattr(config.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(stdout=apple))
    for name in ("LC_ALL", "LC_CTYPE", "LC_MESSAGES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANG", lang)
    path = tmp_path / "config.toml"
    for platform in ("win32", "darwin", "linux"):
        monkeypatch.setattr(config.sys, "platform", platform)
        path.write_text('[asr]\nlanguage = "system"\n', encoding="utf-8")
        assert load_config(path).asr.language == expected, platform
        path.write_text('[asr]\nlanguage = "ja"\n', encoding="utf-8")
        assert load_config(path).asr.language == "ja"


@pytest.mark.parametrize(("language", "shown"), [("ko", "헤이 스카이"), ("", "hey sky")])
def test_clients_are_told_the_wake_word_in_the_users_language(tmp_path, language, shown):
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path)
    cfg.asr.language = language
    rt = SkyDiveRuntime(cfg, llm=object(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="cfg"))
    words = TestClient(create_app(runtime=rt)).get("/v1/config").json()["voice"]["wake_words"]
    assert words[0] == shown and sorted(words) == sorted(cfg.voice.wake_words)


class _WS:
    def __init__(self):
        self.sent: list[dict] = []

    async def send_text(self, raw):
        self.sent.append(json.loads(raw))

    def of(self, kind):
        return [m["data"] for m in self.sent if m["type"] == kind]


def _session(tmp_path, *, wake=True, **agent):
    cfg = AppConfig(
        vad=VADConfig(backend="energy", hangover_ms=90),
        voice=VoiceConfig(wake_enabled=wake, wake_words=WORDS, idle_timeout_s=30.0),
        agent=AgentConfig(dry_run=True, **agent),
    )
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=object(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="wake"))
    session = SkydiveAppSession(_WS(), rt)
    started: list[str] = []

    async def submit_text(goal, *, source, wait):
        started.append(goal)

    session.runtime.submit_text = submit_text
    return session, started


async def _say(session, text, seconds=0.3):
    """Stream one utterance (tone, then silence) that the ASR hears as `text`."""
    session.runtime.asr.text = text
    t = np.arange(int(24000 * seconds)) / 24000
    speech = (np.sin(2 * np.pi * 220 * t) * 12000).astype(np.int16).tobytes()
    for pcm in (speech, bytes(24000 * 2 * 3 // 10)):
        await session.handle_binary(MEDIA_HEADER.pack(2, 1.0, 1) + pcm)
    while pending := [t for t in session._asr_tasks if t is not session._enroll_task]:
        await asyncio.gather(*pending)
        await asyncio.sleep(0)


def test_wakes_on_wake_word_keeps_listening_while_working_then_sleeps(tmp_path):
    async def run():
        session, started = _session(tmp_path)
        ws = session.ws
        await session.handle_json(json.dumps({"type": "live.start", "data": {}}))
        assert ws.of("computer.label.updated")[-1] == {"label": "Idle"}
        ws.sent.clear()

        # Asleep: nothing reacts and nothing overheard leaves the brain
        await _say(session, "크롬 열어줘")
        assert started == [] and ws.sent == []

        # Wake word and command in one breath
        await _say(session, "헤이 스카이, 크롬 열어줘")
        assert started == ["크롬 열어줘"] and session.status_label == "Working"

        # Working: no wake word needed, and a long task does not time out
        session._awake_until = 0.0
        await session._sleep_if_idle()
        assert session._awake
        await _say(session, "멈춰")
        assert started == ["크롬 열어줘", "멈춰"]

        # Done: still awake until the timeout (counted from the end, however short the task), then asleep again
        session._awake_until = 0.0
        await session._close_active_tasks("done")
        await session._settle_label()
        await session._sleep_if_idle()
        assert session._awake and session.status_label == "Listening"
        session._awake_until = 0.0
        await session._sleep_if_idle()
        assert not session._awake and session.status_label == "Idle"
        await _say(session, "메모장 열어줘")
        assert len(started) == 2

        # The bare wake word only wakes; the next utterance is the command
        await _say(session, "헤이 스카이")
        assert len(started) == 2 and session._awake and session.status_label == "Listening"
        await _say(session, "메모장에 헤이 스카이라고 적어줘")
        assert started[2:] == ["메모장에 헤이 스카이라고 적어줘"]

    asyncio.run(run())


def test_screen_watch_waits_for_wake_word_unless_user_asked_for_a_watch(tmp_path):
    async def run():
        session, _ = _session(tmp_path, proactive_screen_watch=True)
        watched = []

        async def submit_screen_watch(frame, **_kw):
            watched.append(frame)

        session.runtime.submit_screen_watch = submit_screen_watch
        frame = SimpleNamespace(width=100, height=100)
        meta = {"seq": 1, "change_ratio": 0.9}
        await session._maybe_trigger_screen_watch(meta, frame_override=frame)
        assert watched == []
        session.runtime._active_watch_items.append("tell me when the build finishes")
        await session._maybe_trigger_screen_watch(meta, frame_override=frame)
        assert watched == [frame]

    asyncio.run(run())


def test_push_to_talk_and_disabled_wake_word_need_no_wake_word(tmp_path):
    async def run():
        session, started = _session(tmp_path)
        session.live_on = False
        await _say(session, "크롬 열어줘")
        await session.handle_json(json.dumps({"type": "input.audio.end", "data": {}}))
        await asyncio.gather(*session._asr_tasks)
        assert started == ["크롬 열어줘"]

        session, started = _session(tmp_path, wake=False)
        assert session.status_label == "Listening"
        await _say(session, "크롬 열어줘")
        assert started == ["크롬 열어줘"]

    asyncio.run(run())


def test_realtime_provider_hears_nothing_before_the_wake_word(tmp_path):
    async def run():
        session, _ = _session(tmp_path)
        session.runtime.cfg.llm.dialect = "openai_realtime"
        streamed, texts = [], []

        async def push_audio_24k(pcm):
            streamed.append(pcm)

        async def submit_text(text):
            texts.append(text)

        bridge = SimpleNamespace(push_audio_24k=push_audio_24k, submit_text=submit_text)
        session._ensure_realtime_bridge = lambda: bridge
        await _say(session, "크롬 열어줘")
        assert streamed == [] and texts == []
        await _say(session, "헤이 스카이 크롬 열어줘")
        assert streamed == [] and texts == ["크롬 열어줘"]
        await session.handle_binary(MEDIA_HEADER.pack(2, 1.0, 1) + bytes(960))
        assert len(streamed) == 1

    asyncio.run(run())


def test_other_voices_neither_wake_nor_interrupt_nor_act_early(tmp_path):
    async def run():
        session, started = _session(tmp_path)
        early = []

        async def submit_partial_speech(text, wait):
            early.append(text)
            return {}

        session.runtime.submit_partial_speech = submit_partial_speech
        session.speaker._profile = np.ones(1, dtype=np.float32)
        session.speaker.score = lambda _pcm: 0.2
        await _say(session, "헤이 스카이 크롬 열어줘")
        assert started == [] and not session._awake

        session.speaker.score = lambda _pcm: 0.8
        await _say(session, "헤이 스카이 크롬 열어줘")
        assert started == ["크롬 열어줘"]

        session.speaker.score = lambda _pcm: 0.2
        session.runtime._state = "running"
        await _say(session, "유튜브에서 음악 틀어줘", seconds=0.9)
        assert started == ["크롬 열어줘"] and early == []
        assert session.runtime._resume_event.is_set() and session.status_label == "Working"

    asyncio.run(run())


def test_enrollment_stores_one_consistent_voice(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYDIVE_VOICE_PROFILE", str(tmp_path / "me" / "voice.npy"))
    verifier = SpeakerVerifier(VoiceConfig(speaker_threshold=0.6))
    voices = {b"a": np.array([1.0, 0.0]), b"b": np.array([0.8, 0.6]), b"other": np.array([-1.0, 0.0]), b"short": None}
    monkeypatch.setattr(SpeakerVerifier, "_embed", lambda _self, pcm: voices[pcm])

    assert not verifier.enroll([b"a", b"other"]) and not verifier.enroll([b"a", b"short"]) and not verifier.enrolled
    assert verifier.enroll([b"a", b"b"])
    reloaded = SpeakerVerifier(verifier.cfg)
    assert reloaded.enrolled and reloaded.score(b"a") > 0.9 and reloaded.score(b"other") < 0 and reloaded.score(b"short") == 0
    reloaded.delete()
    assert not reloaded.enrolled and not SpeakerVerifier(verifier.cfg).enrolled


def test_enrollment_takes_the_next_five_long_utterances_without_acting(tmp_path):
    async def run():
        session, started = _session(tmp_path)
        taken = []
        session.speaker.prepare = lambda: None
        session.speaker.enroll = lambda samples: taken.extend(samples) or True
        await session.handle_json(json.dumps({"type": "voice.enroll", "data": {"action": "start"}}))
        while session._enroll is None:
            await asyncio.sleep(0.01)
        for seconds in (0.4, 1.5, 1.5, 1.5, 1.5, 1.5):  # the first one is too short to count
            await _say(session, "헤이 스카이 크롬 열어줘", seconds)
            await asyncio.sleep(0)
        await session._enroll_task
        states = [(s["status"], s.get("step")) for s in session.ws.of("voice.enroll.state")]
        assert states == [
            ("preparing", None), *(("listening", step) for step in (1, 1, 2, 3, 4, 5)), ("saved", None),
        ]
        assert len(taken) == 5 and started == [] and session._enroll is None

        # Starting while speech holds a task paused resumes it; stopping reports the end of the enrollment
        session._awake = True
        session.runtime._state = "running"
        session.runtime.set_soft_pause(True)
        await session.handle_json(json.dumps({"type": "voice.enroll", "data": {}}))
        while session._enroll is None:
            await asyncio.sleep(0.01)
        assert session.runtime._resume_event.is_set()
        session._discard_pending_speech()
        await session._enroll_task
        assert session.ws.of("voice.enroll.state")[-1] == {"status": "failed", "enrolled": False}
        assert session._enroll is None

    asyncio.run(run())
