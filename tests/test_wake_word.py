"""Wake word gate, idle timeout and enrolled-voice check on the open-microphone path of /v1/session."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.testclient import TestClient

from skydive_agent import config
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.runtime import _FAST_OUTPUT, SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.api.skydive_session import MEDIA_HEADER, SkydiveAppSession
from skydive_agent.audio.asr import ASREvent, MockASR
from skydive_agent.audio.wake import SpeakerVerifier, split_wake_word
from skydive_agent.config import AgentConfig, AppConfig, VADConfig, VoiceConfig, load_config
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.llm.realtime_bridge import build_realtime_system_prompt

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


@pytest.mark.parametrize("words", [["스카이?", *WORDS], [*WORDS, "스카이?"]], ids=["short first", "short last"])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("헤이 스카이, 멈춰", ("", "멈춰")),
        ("스카이, 멈춰", ("", "멈춰")),
        ("스카이, 메모장에 헤이 스카이라고 적어 줘", ("", "메모장에 헤이 스카이라고 적어 줘")),
    ],
)
def test_the_order_of_the_wake_words_does_not_matter(words, text, expected):
    assert split_wake_word(text, words) == expected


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


def test_wake_settings_can_be_changed_and_bad_values_are_ignored(tmp_path):
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=object(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="cfg"))
    client = TestClient(create_app(runtime=rt))

    def post(**voice):
        got = client.post("/v1/config", json={"voice": voice}).json()["voice"]
        return got["wake_enabled"], got["wake_words"], got["idle_timeout_s"]

    assert client.get("/v1/config").json()["voice"]["auto_standby"] is True
    assert client.post("/v1/config", json={"voice": {"auto_standby": False}}).json()["voice"]["auto_standby"] is False
    assert client.post("/v1/config", json={"voice": {"auto_standby": "yes"}}).json()["voice"]["auto_standby"] is False

    assert post(wake_enabled=True, wake_words=[" 자비스 ", "", "?!", 3], idle_timeout_s=60) == (True, ["자비스"], 60.0)
    assert post(wake_enabled="no", wake_words=[" ,"], idle_timeout_s="soon") == (True, ["자비스"], 60.0)
    assert post(wake_words="자비스", idle_timeout_s=0) == (True, ["자비스"], 5.0)
    assert post(wake_enabled=False) == (False, ["자비스"], 5.0)


class _WS:
    def __init__(self):
        self.sent: list[dict] = []

    async def send_text(self, raw):
        self.sent.append(json.loads(raw))

    def of(self, kind):
        return [m["data"] for m in self.sent if m["type"] == kind]


def _session(tmp_path, *, wake=True, early_action_on_partial=False, **agent):
    cfg = AppConfig(
        vad=VADConfig(backend="energy", hangover_ms=90),
        voice=VoiceConfig(wake_enabled=wake, wake_words=WORDS, idle_timeout_s=30.0),
        agent=AgentConfig(dry_run=True, early_action_on_partial=early_action_on_partial, **agent),
    )
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=object(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="wake"))
    session = SkydiveAppSession(_WS(), rt)
    session._frame_ready.set()  # do not wait for a screenshot
    started: list[str] = []

    async def submit_text(goal, *, source, wait, continued=False):
        started.append(goal)

    session.runtime.submit_text = submit_text
    return session, started


async def _say(session, text, seconds=0.3):
    """Stream one utterance (tone, then silence) that the ASR hears as `text`."""
    session.runtime.asr.text = text
    t = np.arange(int(24000 * seconds)) / 24000
    speech = (np.sin(2 * np.pi * 220 * t) * 12000).astype(np.int16).tobytes()
    pcm = speech + bytes(24000 * 2 * 3 // 10)
    for i in range(0, len(pcm), 1920):
        await session.handle_binary(MEDIA_HEADER.pack(2, 1.0, 1) + pcm[i : i + 1920])
        if session._partial_asr_task is not None:
            await asyncio.wait({session._partial_asr_task})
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


def test_wake_settings_apply_to_the_running_session(tmp_path):
    async def run():
        session, started = _session(tmp_path)
        voice = session.runtime.cfg.voice
        await session.handle_json(json.dumps({"type": "live.start", "data": {}}))

        async def configure(**values):
            for key, value in values.items():
                setattr(voice, key, value)
            await session.notify_config_updated()

        await configure(wake_words=["자비스"])  # still asleep, now waiting for the new word
        await _say(session, "헤이 스카이, 크롬 열어줘")
        assert started == [] and session.status_label == "Idle"

        await configure(wake_enabled=False)
        assert session.status_label == "Listening"
        await _say(session, "크롬 열어줘")
        assert started == ["크롬 열어줘"]
        await session._close_active_tasks("done")
        session._awake_until = 0.0
        await session._sleep_if_idle()
        assert session._awake  # never sleeps while no wake word is needed

        await configure(wake_enabled=True)
        await session._sleep_if_idle()
        assert not session._awake and session.status_label == "Idle"

        session.live_on = False
        await session.set_label("Paused")
        await configure(wake_enabled=False)
        assert session.status_label == "Paused"

    asyncio.run(run())


def test_switching_the_wake_word_on_and_off_reaches_a_connected_client(tmp_path, monkeypatch):
    cfg = AppConfig(vad=VADConfig(backend="energy"), voice=VoiceConfig(wake_enabled=False),
                    agent=AgentConfig(dry_run=True))
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=object(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="ws"))
    labels = []
    set_label = SkydiveAppSession.set_label

    async def recorded(self, label, detail=None):
        labels.append(label)
        await set_label(self, label, detail)

    monkeypatch.setattr(SkydiveAppSession, "set_label", recorded)
    with TestClient(create_app(runtime=rt)) as client, client.websocket_connect("/v1/session") as ws:

        def expect(label):
            deadline = time.monotonic() + 5
            while labels[-1:] != [label] and time.monotonic() < deadline:
                time.sleep(0.02)
            assert labels[-1:] == [label]

        ws.send_json({"type": "live.start", "data": {}})
        expect("Listening")
        for on in (True, False, True):
            client.post("/v1/config", json={"voice": {"wake_enabled": on}})
            expect("Idle" if on else "Listening")


def test_a_sentence_spoken_with_pauses_is_one_command(tmp_path):
    parts = ["그럼 카톡 열어서.", "저.", "음.", "전병준이라는 친구한테.", "네 자기소개 한번 해볼래."]
    whole = "그럼 카톡 열어서 저 전병준이라는 친구한테 네 자기소개 한번 해볼래."
    prompts = []

    class LLM:
        last_usage, last_ttft_ms = {}, 1.0

        async def stream_fast_action(self, messages):
            prompts.append(json.dumps(messages, ensure_ascii=False))
            if len(prompts) == 1:
                yield 'open_app "KakaoTalk"\n'
            await asyncio.sleep(30)
            yield "noop\n"

    async def run():
        session, _ = _session(tmp_path, wake=False)
        del session.runtime.submit_text  # the real one
        session.runtime.llm = LLM()
        for part, heard in zip(parts, (1, 2, 2, 3, 4)):  # the filler starts nothing
            await _say(session, part)
            async with asyncio.timeout(5):
                while len(prompts) < heard:  # let the model start on this part before the next one
                    await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
        # One entry in the activity list, extended as the sentence goes on and never reported as stopped
        updates = session.ws.of("task.updated")
        assert {u["task_id"] for u in updates} == {"1"} and {u["state"] for u in updates} == {"active"}
        assert updates[-1]["title"] == whole
        # The model gets the whole request and what it already did for it
        assert whole in prompts[-1] and "do NOT repeat actions already executed" in prompts[-1]
        assert "open_app" in prompts[-1] and "do NOT repeat" not in prompts[0]
        await session.runtime.aclose()

    asyncio.run(run())


def test_only_speech_that_follows_closely_continues_a_command(tmp_path):
    async def run():
        session, started = _session(tmp_path, wake=False)
        await _say(session, "크롬 열어줘.")
        for stop in ("멈춰.", "아니, 취소해줘.", "Stop it!", "停下。"):
            await _say(session, stop)
            assert started[-1] == stop  # ends the command before it instead of extending it
        await _say(session, "크롬 열어줘.")
        session._voice_ended_at -= 3.0
        await _say(session, "메모장 열어줘.")
        assert started[-1] == "메모장 열어줘."
        assert len({u["task_id"] for u in session.ws.of("task.updated")}) == 7

        # Typing or stopping in between ends the sentence as well
        await session._start_task("계산기 열어줘", source="text")
        await _say(session, "창 닫아줘.")
        assert started[-1] == "창 닫아줘."
        session._discard_pending_speech()
        await _say(session, "취소 버튼 눌러줘.")
        assert started[-1] == "취소 버튼 눌러줘."
        await _say(session, "취소 버튼도 눌러줘.")
        assert started[-1] == "취소 버튼 눌러줘 취소 버튼도 눌러줘."

        # Talk that never pauses for long is a conversation, not one endless sentence
        session._voice_began_at -= 20.0
        await _say(session, "어제 드라마 봤어?")
        assert started[-1] == "어제 드라마 봤어?"

        # ... unless its first part was taken for one that breaks off: then the rest may take its time, once
        session._voice_ended_at -= 3.0
        await _say(session, "내가 내년 4월쯤에")
        session._voice_began_at, session._voice_ended_at = session._voice_began_at - 20.0, session._voice_ended_at - 4.0
        session.runtime.awaits_rest = True
        await _say(session, "여행 코스를 짜줄래?")
        assert started[-1] == "내가 내년 4월쯤에 여행 코스를 짜줄래?" and not session.runtime.awaits_rest
        session.runtime.awaits_rest = True  # the user has stopped it while it was waiting
        session._voice_ended_at -= 10.0
        await _say(session, "메모장 열어줘")
        session._voice_ended_at -= 4.0
        await _say(session, "계산기 열어줘")
        assert started[-2:] == ["메모장 열어줘", "계산기 열어줘"]
        session._voice_ended_at -= 4.0
        await _say(session, "메모장 열어줘.")
        assert started[-1] == "메모장 열어줘."

    asyncio.run(run())


def test_early_action_sees_the_whole_sentence_so_far(tmp_path):
    async def run():
        session, _ = _session(tmp_path, wake=False, early_action_on_partial=True)
        early = []

        async def submit_partial_speech(text, *, wait, allow_instant_match):
            early.append((text, allow_instant_match))
            return {}

        session.runtime.submit_partial_speech = submit_partial_speech
        await _say(session, "전병준이라는 친구한테.", seconds=0.9)
        await _say(session, "네 자기소개 한번 해볼래.", seconds=0.9)
        await asyncio.sleep(0)
        assert early[0] == ("전병준이라는 친구한테.", True)
        assert early[-1] == ("전병준이라는 친구한테 네 자기소개 한번 해볼래.", False)

    asyncio.run(run())


def test_a_short_command_opens_its_app_before_the_model_is_asked(tmp_path):
    async def run():
        session, started = _session(tmp_path, wake=False, early_action_on_partial=True)
        session._resolved_target = lambda: "windows"
        opened = []

        async def submit_partial_speech(text):
            opened.append((text, list(started)))
            if text == "크롬 열어줘.":
                session._voice_goal = ""  # Esc
            return {}

        session.runtime.submit_partial_speech = submit_partial_speech
        await _say(session, "계산기 열고.")
        assert opened == [("계산기 열고.", [])] and started == ["계산기 열고."]
        # The rest of the command does not open it again, and other requests go straight to the model
        await _say(session, "일 더하기 이.")
        assert started[-1] == "계산기 열고 일 더하기 이."
        session._voice_goal = ""
        await _say(session, "크롬에서 뉴스 열어줘.")
        assert started[-1] == "크롬에서 뉴스 열어줘." and len(opened) == 1
        # Stopped while it opened: nothing more is done
        session._voice_goal = ""
        await _say(session, "크롬 열어줘.")
        assert len(opened) == 2 and len(started) == 3
        # A running task may be about something else on the screen
        session.runtime._state, session.runtime.hear = "running", lambda text: False
        await _say(session, "메모장 열어줘.")
        assert len(opened) == 2 and started[-1] == "메모장 열어줘."

    asyncio.run(run())


class _HearsTwice:
    """An ASR that hears `partly` while the user speaks and `whole` once the silence after it is there."""

    name = "local:fake"

    def __init__(self, partly, whole):
        self.partly, self.whole, self.calls = partly, whole, 0

    async def transcribe(self, pcm, rate):
        self.calls += 1
        return ASREvent(text=self.partly if any(pcm[-320:]) else self.whole, is_final=True, elapsed_ms=1.0)


def _early_session(tmp_path, partly, whole):
    """Asleep, with early actions on. The third value collects what the model would get while the user speaks."""
    session, started = _session(tmp_path, early_action_on_partial=True)
    session.runtime.asr = _HearsTwice(partly, whole)
    session.status_label = "Idle"
    early = []

    async def submit_partial_speech(text, *, wait=False, allow_instant_match=True):
        assert started == []  # still speaking, or about to start
        early.append((text, allow_instant_match))
        return {}

    session.runtime.submit_partial_speech = submit_partial_speech
    return session, started, early


def test_wake_word_and_command_in_one_breath_act_before_the_end(tmp_path):
    async def run():
        session, started, early = _early_session(tmp_path, "헤이 스카이, 인터넷 열고.", "헤이 스카이, 인터넷 열고 검색해줘.")
        session._voice_goal, session._voice_ended_at = "유튜브 틀어줘", time.monotonic()  # just before it went to sleep
        session._voice_began_at = session._voice_ended_at
        await _say(session, None, seconds=0.9)
        # Neither the wake word nor the command before it. The second is the end: opened already, so nothing more happens
        assert early == [("인터넷 열고.", True), ("인터넷 열고 검색해줘.", True)]
        assert started == ["인터넷 열고 검색해줘."] and session._awake
        ws = session.ws
        assert [a["active"] for a in ws.of("live.activity")] == [True, False]
        assert [u["label"] for u in ws.of("computer.label.updated")] == ["Listening", "Working"]
        assert [(t["text"], t["final"]) for t in ws.of("live.transcript")] == [
            ("인터넷 열고.", False), ("인터넷 열고 검색해줘.", True)
        ]

    asyncio.run(run())


@pytest.mark.parametrize("whole", ["해외 스카이 채널 봤어?", ""])
def test_a_wake_word_only_misheard_while_speaking_does_not_wake(tmp_path, whole):
    async def run():
        session, started, early = _early_session(tmp_path, "헤이 스카이 채널 봤어", whole)
        await _say(session, None, seconds=0.9)
        assert len(early) == 1 and started == [] and not session._awake
        assert [a["active"] for a in session.ws.of("live.activity")] == [True, False]
        assert session.status_label == "Idle"
        # Nor does it make the next utterance one
        session.runtime.asr = _HearsTwice("크롬 열어줘", "크롬 열어줘")
        session.ws.sent.clear()
        await _say(session, None, seconds=0.9)
        assert len(early) == 1 and started == [] and session.ws.sent == []

    asyncio.run(run())


def test_the_bare_wake_word_starts_nothing_early(tmp_path):
    async def run():
        session, started, early = _early_session(tmp_path, "헤이 스카이.", "헤이 스카이.")
        await _say(session, None, seconds=0.9)
        assert early == [] and started == [] and session._awake and session.status_label == "Listening"

    asyncio.run(run())


@pytest.mark.parametrize(
    ("asr", "realtime", "most"),
    [("local:fake", False, 17), ("http:fake", False, 1), ("ws:fake", False, 1), ("local:fake", True, 1)],
    ids=["local", "http", "ws", "realtime"],
)
def test_overheard_speech_stays_unnoticed_and_is_not_recognized_over_and_over(tmp_path, asr, realtime, most):
    async def run():
        session, started, early = _early_session(tmp_path, "어제 그 드라마 봤어", "어제 그 드라마 봤어?")
        session.runtime.asr.name = asr
        session._realtime_active = lambda: realtime
        await _say(session, None, seconds=6.0)
        assert early == [] and started == [] and session.ws.sent == [] and not session._awake
        assert (1 if most == 1 else 10) <= session.runtime.asr.calls <= most

    asyncio.run(run())


class _ScriptedLLM:
    """Plays one scripted reply per fast step; the reflector always calls the goal complete."""

    last_usage, last_ttft_ms = {}, 1.0

    def __init__(self, *replies):
        self.replies, self.reflections, self.prompts = list(replies), 0, []
        self.on_reflect, self.completed = lambda: None, True
        self.gate = asyncio.Event()  # every "<gate>" in a reply waits for its own `gate.set()`

    async def stream_fast_action(self, messages):
        self.prompts.append(messages[-1]["content"])
        for line in self.replies.pop(0).splitlines():
            if line == "<gate>":
                await self.gate.wait()
                self.gate.clear()
            else:
                yield line + "\n"

    async def reflect_low_thinking(self, messages):
        self.reflections += 1
        self.on_reflect()
        return LLMCallResult(
            json.dumps({"task_completed": self.completed, "should_continue": False, "next_action_plan": ""})
        )


def _scripted_session(tmp_path, *replies, wake=True):
    session, _ = _session(tmp_path, wake=wake)
    del session.runtime.submit_text  # the real one
    session.runtime.llm = session.runtime.reflector.llm = _ScriptedLLM(*replies)
    session.status_label = "Listening"
    session._awake = True
    return session, session.runtime.llm


async def _until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


def test_nobody_talks_into_a_sentence_that_breaks_off(tmp_path, monkeypatch):
    async def run():
        monkeypatch.setattr("skydive_agent.agent.runtime._REST_S", 0.3)
        session, llm = _scripted_session(tmp_path, "wait rest", 'say "코스예요"\ndone "ok"', "wait rest", 'say "무엇을 열까요?"\ndone "asked"')
        speaking = False
        session.runtime.hears_user = lambda: speaking
        await _say(session, "내가 내년 4월쯤에")
        await _until(lambda: session.runtime.awaits_rest)
        speaking = True  # for longer than it would wait in silence, and something moves on the screen
        session.runtime.push_live_stream_update(frame=session.runtime._latest_frame, change_ratio=0.5)
        await asyncio.sleep(0.6)
        assert len(llm.prompts) == 1
        session._voice_ended_at -= 3.0
        await _say(session, "여행 코스를 짜줄래?")
        await _until(lambda: session._active_task_id is None)
        assert "내가 내년 4월쯤에 여행 코스를 짜줄래?" in str(llm.prompts[1])
        speaking = False
        session._voice_ended_at -= 3.0
        await _say(session, "인터넷 들어가서")
        await _until(lambda: session._active_task_id is None)  # nothing follows, so it asks
        assert len(llm.prompts) == 4 and not session.runtime.awaits_rest
        await session.runtime.aclose()

    asyncio.run(run())


def test_it_keeps_working_while_people_talk(tmp_path):
    async def run():
        session, llm = _scripted_session(
            tmp_path, '<gate>\nopen_app "chrome"', '<gate>\nopen_url "https://a.b"', 'done "opened"'
        )
        await _say(session, "크롬에서 뉴스 열어줘")
        session._voice_ended_at -= 3.0  # what follows is not the rest of that sentence
        session.ws.sent.clear()
        t = np.arange(24000) / 24000
        talking = (np.sin(2 * np.pi * 220 * t) * 12000).astype(np.int16).tobytes()
        await session.handle_binary(MEDIA_HEADER.pack(2, 1.0, 1) + talking)
        llm.gate.set()
        await _until(lambda: len(llm.prompts) == 2)  # acted and went on in the middle of that talk
        assert session.runtime.vad.in_speech and session.status_label == "Working"
        assert session.ws.of("live.activity") == []  # clients would show "Hearing" instead of the work

        await _say(session, "어제 그 드라마 봤어?")
        await _say(session, "어제 헤이 스카이 광고 봤어?")  # talks about it, not to it
        llm.gate.set()
        await _until(lambda: session._active_task_id is None)
        assert [(u["task_id"], u["state"]) for u in session.ws.of("task.updated")] == [("1", "done")]
        heard = str(llm.prompts[2])
        assert "크롬에서 뉴스 열어줘" in heard and "어제 그 드라마 봤어?" in heard and "어제 헤이 스카이 광고 봤어?" in heard
        assert "Otherwise ignore it" in heard
        await session.runtime.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "said",
    [["멈춰"], ["헤이 스카이 메모장 열어줘"], ["음 헤이 스카이 메모장 열어줘"], ["헤이 스카이", "메모장 열어줘"]],
    ids=["stop", "called", "called after a filler", "called first"],
)
@pytest.mark.parametrize("words", [WORDS, ["스카이", *WORDS]], ids=["", "with a short wake word first"])
def test_what_is_surely_meant_for_it_ends_the_running_task_at_once(tmp_path, said, words):
    async def run():
        session, llm = _scripted_session(tmp_path, "<gate>", "<gate>")
        session.runtime.cfg.voice.wake_words = words
        await _say(session, "크롬 열어줘")
        session._voice_ended_at -= 3.0
        for text in said:
            await _say(session, text)
        updates = session.ws.of("task.updated")
        assert [u["state"] for u in updates if u["task_id"] == "1"] == ["active", "stopped"]
        assert updates[-1]["title"] == said[-1].rpartition("헤이 스카이 ")[2] and updates[-1]["state"] == "active"
        await session.runtime.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("replies", "reflections", "completed"),
    [(["noop"], 1, True), (["noop"], 1, False), (['open_app "notepad"', 'done "both"'], 2, True)],
    ids=["chatter", "chatter, not completed", "request"],
)
def test_what_is_said_while_it_checks_its_work_is_still_heard(tmp_path, replies, reflections, completed):
    async def run():
        session, llm = _scripted_session(tmp_path, 'open_app "chrome"', 'done "opened"', *replies)

        def on_reflect():
            llm.on_reflect = lambda: None
            assert session.runtime.hear("메모장도 열어줘")
            for i in range(20):  # a busy screen must not push it out
                session.runtime.push_live_stream_update(frame=session._provide_latest_frame(i), change_ratio=0.5)

        llm.on_reflect, llm.completed = on_reflect, completed
        await _say(session, "크롬 열어줘")
        await _until(lambda: session._active_task_id is None)
        assert "메모장도 열어줘" in str(llm.prompts[2]) and llm.replies == [] and llm.reflections == reflections
        assert session.ws.of("task.updated")[-1]["state"] == ("done" if completed else "stopped")
        assert not session.runtime.hear("메모장도 열어줘")  # nothing runs any more: it is a new request
        await session.runtime.aclose()

    asyncio.run(run())


def test_the_sound_of_a_video_it_started_is_not_taken_for_the_user(tmp_path):
    async def run():
        session, llm = _scripted_session(
            tmp_path, 'standby\nopen_url "https://youtu.be/x"', '<gate>\ndone "playing"', 'standby\ndone "resting"'
        )
        await _say(session, "고양이 영상 틀어줘")
        await _until(lambda: len(llm.replies) == 1)  # the video plays, the task is not over yet
        assert not session._awake and session.status_label == "Working"
        await _say(session, "여러분 안녕하세요 구독 눌러주세요")  # the video
        assert session._active_task_id == "1"
        llm.gate.set()
        await _until(lambda: session._active_task_id is None)
        await _until(lambda: session.status_label == "Idle")
        assert [u["state"] for u in session.ws.of("task.updated")] == ["active", "done"]
        assert {t["text"] for t in session.ws.of("live.transcript")} == {"고양이 영상 틀어줘"}

        await _say(session, "헤이 스카이 이제 그만 봐도 돼")
        await _until(lambda: session._active_task_id is None and session.status_label == "Idle")
        assert llm.replies == [] and not session._awake
        await session.runtime.aclose()

    asyncio.run(run())


def test_after_a_typed_request_it_listens_like_after_the_wake_word(tmp_path):
    async def run():
        session, llm = _scripted_session(tmp_path, '<gate>\nopen_url "https://a.b"', 'done "played"')
        session._awake = False  # nobody has called it yet
        await session.handle_json(json.dumps({"type": "input.text.append", "data": {"text": "테트리스 해줘"}}))
        await _until(lambda: llm.prompts)
        await _say(session, "오른쪽에 next 보이지? 그걸 보고 플레이해")
        assert [t["text"] for t in session.ws.of("live.transcript") if t["final"]] == ["오른쪽에 next 보이지? 그걸 보고 플레이해"]
        llm.gate.set()
        await _until(lambda: session._active_task_id is None)
        assert "오른쪽에 next 보이지?" in str(llm.prompts[1])
        await session.runtime.aclose()

    asyncio.run(run())


def test_told_to_rest_it_is_on_standby_at_once(tmp_path):
    async def run():
        session, llm = _scripted_session(tmp_path, 'standby\ndone "resting"')
        await _say(session, "오늘은 됐어 좀 쉬고 있어")
        await _until(lambda: session._active_task_id is None and session.status_label == "Idle")
        assert not session._awake and llm.reflections == 0
        assert session.ws.of("task.updated")[-1]["state"] == "done"

        # `standby` without `done` or an action is not the end of a request to play something
        session, llm = _scripted_session(tmp_path, "standby", 'open_url "https://youtu.be/x"', 'done "playing"')
        await _say(session, "고양이 영상 틀어줘")
        await _until(lambda: session._active_task_id is None)
        assert llm.replies == [] and llm.reflections == 1
        await session.runtime.aclose()

    asyncio.run(run())


def test_with_auto_standby_off_only_being_told_to_rest_puts_it_on_standby(tmp_path):
    async def run():
        session, llm = _scripted_session(
            tmp_path, 'standby\nopen_url "https://youtu.be/x"', 'done "playing"',
            'standby\nsay "고양이예요"\ndone "answered"', 'standby\ndone "resting"',
        )
        session.runtime.cfg.voice.auto_standby = False
        await _say(session, "고양이 영상 틀어줘")
        await _until(lambda: session._active_task_id is None and session.status_label == "Listening")
        assert session._awake and len(llm.replies) == 2
        await _say(session, "이 영상 뭐야")  # media is playing, so the model says `standby` here too
        await _until(lambda: session._active_task_id is None and session.status_label == "Listening")
        assert session._awake and len(llm.replies) == 1
        await _say(session, "이제 좀 쉬어")
        await _until(lambda: session._active_task_id is None and session.status_label == "Idle")
        assert not session._awake
        await session.runtime.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("auto_standby, done", [(True, "volume down"), (False, "resting")])
def test_standby_while_a_video_talks(tmp_path, auto_standby, done):
    async def run():
        session, llm = _scripted_session(tmp_path, f'<gate>\nstandby\ndone "{done}"')
        session.runtime.cfg.voice.auto_standby = auto_standby
        await _say(session, "소리 좀 어떻게 해줘")
        t = np.arange(24000) / 24000
        talking = (np.sin(2 * np.pi * 220 * t) * 12000).astype(np.int16).tobytes()
        await session.handle_binary(MEDIA_HEADER.pack(2, 1.0, 1) + talking)
        assert session.runtime.vad.in_speech
        llm.gate.set()
        await _until(lambda: session._active_task_id is None)
        assert not session._awake and session.ws.of("live.activity")[-1]["active"] is False
        await session.runtime.aclose()

    asyncio.run(run())


def test_standby_does_not_cut_off_the_rest_of_the_users_sentence(tmp_path):
    async def run():
        session, llm = _scripted_session(tmp_path, "<gate>\nstandby", '<gate>\ndone "x"', '<gate>\ndone "y"')
        await _say(session, "고양이 영상")
        t = np.arange(12000) / 24000
        talking = (np.sin(2 * np.pi * 220 * t) * 12000).astype(np.int16).tobytes()
        await session.handle_binary(MEDIA_HEADER.pack(2, 1.0, 1) + talking)  # the user goes on speaking
        await asyncio.sleep(0.02)  # the clock of Python 3.12 on Windows moves in steps of 16 ms
        llm.gate.set()
        await _until(lambda: not session._awake)
        await _say(session, "말고 강아지 영상 틀어줘")
        updates = session.ws.of("task.updated")
        assert updates[-1]["title"] == "고양이 영상 말고 강아지 영상 틀어줘" and {u["task_id"] for u in updates} == {"1"}
        await _say(session, "여러분 안녕하세요")  # began after standby
        assert session.ws.of("live.transcript")[-1]["text"] == "말고 강아지 영상 틀어줘"
        await session.runtime.aclose()

    asyncio.run(run())


def test_without_a_wake_word_standby_changes_nothing(tmp_path):
    async def run():
        session, _ = _scripted_session(tmp_path, 'standby\ndone "resting"', wake=False)
        await _say(session, "좀 쉬어")
        await _until(lambda: session._active_task_id is None)
        assert session._awake  # nothing could wake it again
        await session.runtime.aclose()

    asyncio.run(run())


def test_realtime_mode_shows_that_it_is_on_standby(tmp_path):
    async def run():
        session, _ = _session(tmp_path)
        bridge = session._ensure_realtime_bridge()
        session._awake = True
        await bridge._set_label("Listening", None)
        assert session.status_label == "Listening"
        await bridge._execute_action(parse_action_line("standby"), None)
        await bridge._set_label("Listening", None)
        assert not session._awake and session.status_label == "Idle"

    asyncio.run(run())


def test_the_ai_gets_ready_as_soon_as_the_user_speaks(tmp_path):
    async def run():
        session, started = _session(tmp_path, wake=False)
        ready = []

        class LLM:
            async def get_ready(self, messages, *, deep):
                ready.append((messages[0]["role"], deep, len(started)))
                raise OSError("no such program")  # the request will say so

        session.runtime.llm = LLM()
        await _say(session, "open it")
        assert ready == [("system", False, 0)] and started == ["open it"]

    asyncio.run(run())


def test_the_model_is_told_about_standby_in_every_mode():
    for prompt in (*(build_system_prompt(t) for t in ("macos", "windows", "linux", "android")), _FAST_OUTPUT,
                   build_realtime_system_prompt()):
        assert "`standby`" in prompt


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

        async def submit_text(text, title=None):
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
        session, started = _session(tmp_path, early_action_on_partial=True)
        early = []

        async def submit_partial_speech(text, **_kw):
            early.append(text)
            return {}

        session.runtime.submit_partial_speech = submit_partial_speech
        session.speaker._profile = np.ones(1, dtype=np.float32)
        session.speaker.score = lambda _pcm: 0.2
        await _say(session, "헤이 스카이 크롬 열어줘", seconds=0.9)
        assert started == [] and early == [] and not session._awake

        session.speaker.score = lambda _pcm: 0.8
        await _say(session, "헤이 스카이 크롬 열어줘", seconds=0.9)
        assert started == ["크롬 열어줘"] and early == ["크롬 열어줘"] * 2  # before the end, and at it
        early.clear()

        # Other voices get no early action either; the same words from the enrolled voice do
        session.speaker.score = lambda _pcm: 0.2
        await _say(session, "유튜브에서 음악 틀어줘", seconds=0.9)
        assert started == ["크롬 열어줘"] and early == []
        session.speaker.score = lambda _pcm: 0.8
        await _say(session, "유튜브에서 음악 틀어줘", seconds=0.9)
        assert len(started) == 2 and early

        session.speaker.score = lambda _pcm: 0.2
        session.runtime._state = "running"
        await _say(session, "메모장 열어줘", seconds=0.9)
        assert len(started) == 2
        assert session.status_label == "Working"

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

        # Stopping reports the end of the enrollment
        await session.handle_json(json.dumps({"type": "voice.enroll", "data": {}}))
        while session._enroll is None:
            await asyncio.sleep(0.01)
        session._discard_pending_speech()
        await session._enroll_task
        assert session.ws.of("voice.enroll.state")[-1] == {"status": "failed", "enrolled": False}
        assert session._enroll is None

    asyncio.run(run())
