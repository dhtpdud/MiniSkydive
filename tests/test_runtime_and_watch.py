from __future__ import annotations


# === test_streaming_dispatch.py ===
import asyncio
import json
import time
from pathlib import Path

from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore, read_lines
from skydive_agent.llm.client import CUT_OFF, LLMCallResult
from skydive_agent.types import ActionResult


def test_fast_actions_execute_while_stream_is_still_generating(tmp_path):
    marks: dict[str, float] = {}

    class SlowSecondLineLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            yield "click 100 200\n"
            await asyncio.sleep(0.12)
            marks["second_line_yielded"] = time.perf_counter()
            yield 'type "streamed"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": "",
                    "reason": "done",
                    "confidence": 0.99,
                }),
                elapsed_ms=5.0,
            )

        async def aclose(self):
            return None

    async def exec_cb(cmd, frame):
        if cmd.verb == "click":
            marks["first_cmd_executed"] = time.perf_counter()
        return ActionResult(command=cmd, ok=True, simulated=True)

    rt = SkyDiveRuntime(
        AppConfig(vad=VADConfig(backend="energy")),
        llm=SlowSecondLineLLM(),
        asr=MockASR(),
        executor=CallbackExecutor(exec_cb),
        history=HistoryStore(tmp_path, session_id="stream-test"),
    )
    res = asyncio.run(rt.submit_text("test streaming dispatch", wait=True))
    assert res["status"] == "completed"
    assert len(res["steps"][0]["actions"]) == 2
    # Proves command #1 executed BEFORE command #2 finished streaming from the model!
    assert marks["first_cmd_executed"] < marks["second_line_yielded"]


def test_drawing_primitives_stroke_circle_and_mouse_hold() -> None:
    from skydive_agent.actions.parser import parse_action_line

    c1 = parse_action_line("stroke 500 400 540 350 580 400 540 450 500 400")
    assert c1 is not None and c1.verb == "stroke"
    assert c1.args["points"] == [[500, 400], [540, 350], [580, 400], [540, 450], [500, 400]]

    c2 = parse_action_line("stroke (100,200) (150,250) (200,200)")
    assert c2 is not None and c2.verb == "stroke"
    assert c2.args["points"] == [[100, 200], [150, 250], [200, 200]]

    c3 = parse_action_line("circle 735 450 45 40")
    assert c3 is not None and c3.verb == "circle"
    assert c3.args == {"cx": 735, "cy": 450, "r": 45, "segments": 40}

    c4 = parse_action_line("mouse_down 300 300")
    c5 = parse_action_line("mouse_up 400 400")
    assert c4 is not None and c4.verb == "mouse_down" and c4.args == {"x": 300, "y": 300}
    assert c5 is not None and c5.verb == "mouse_up" and c5.args == {"x": 400, "y": 400}

    c6 = parse_action_line("ellipse 735 275 34 62 60")
    assert c6 is not None and c6.verb == "ellipse"
    assert c6.args == {"cx": 735, "cy": 275, "rx": 34, "ry": 62, "angle": 60.0, "segments": 36}

    from skydive_agent.actions.executor import _catmull_rom_smooth

    smoothed = _catmull_rom_smooth([(0.0, 0.0), (50.0, 50.0), (100.0, 0.0)])
    assert len(smoothed) > 6 and smoothed[0] == (0.0, 0.0) and smoothed[-1] == (100.0, 0.0)


def test_annotate_pointer_marker_mirrors_overlay_ink_strokes() -> None:
    """Post-action verification frames must mirror desktop overlay ink strokes (`circle`, `ellipse`, `stroke`)."""
    import io
    from PIL import Image
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.types import ScreenFrame

    buf = io.BytesIO()
    Image.new("RGB", (600, 400), (20, 24, 32)).save(buf, format="JPEG", quality=80)
    base = ScreenFrame(jpeg_bytes=buf.getvalue(), width=600, height=400, seq=1)

    cmds = [
        parse_action_line("circle 300 180 30"),
        parse_action_line("ellipse 300 110 20 45 0"),
        parse_action_line("stroke 300 210 300 340"),
    ]
    results = [ActionResult(command=c, ok=True) for c in cmds if c is not None]
    annotated, pt = SkyDiveRuntime._annotate_pointer_marker(base, results, coord_space="pixel")
    assert annotated is not None and pt is None
    assert annotated.jpeg_bytes != base.jpeg_bytes


# === test_proactive_watch.py ===
import asyncio
import copy
import io
import json
import time

import pytest
from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


def _jpeg(w: int = 800, h: int = 500, color=(20, 30, 50)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="JPEG", quality=60)
    return buf.getvalue()


def test_proactive_watch_noop_skips_reflector_and_preserves_100_percent_prefix_for_voice(tmp_path):
    calls: list[tuple[str, list[dict]]] = []

    class WatchNoopThenVoiceLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 3.0
            self.n = 0

        async def stream_fast_action(self, messages):
            calls.append(("fast", copy.deepcopy(messages)))
            self.n += 1
            if self.n == 1:
                yield "noop\n"
            else:
                yield 'say "I saw the error in your previous screen."\n'
                yield 'done "answered"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append(("reflect", copy.deepcopy(messages)))
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": "",
                }),
                elapsed_ms=4.0,
            )

        async def aclose(self):
            return None

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            proactive_screen_watch=True,
            watch_min_interval_s=0.05,
            watch_min_change_ratio=0.02,
            watch_post_action_cooldown_s=2.0,
        ),
    )
    cfg.context.runs_dir = str(tmp_path)
    llm = WatchNoopThenVoiceLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), history=HistoryStore(tmp_path, session_id="watch-noop"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({
                "type": "session.create",
                "id": "c1",
                "ts": 0.0,
                "data": {"client": "Skydive-Agent.app/0.2", "displays": [], "modes": ["drive"], "mode": "drive", "drive_consent": True},
            })
            ws.receive_json()
            ws.receive_json()

            # 1. Heartbeat (changed_rect=[]) & tiny 10x10 cursor blink (<2%) -> MUST NOT trigger fast model
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + _jpeg())
            ws.send_json({"type": "media.frame.meta", "id": "m1", "ts": 0.1, "data": {"seq": 1, "width": 800, "height": 500, "display": 1, "scale": 2.0, "changed_rect": []}})
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.2, 2) + _jpeg())
            ws.send_json({"type": "media.frame.meta", "id": "m2", "ts": 0.2, "data": {"seq": 2, "width": 800, "height": 500, "display": 1, "scale": 2.0, "changed_rect": [10, 10, 10, 10]}})
            time.sleep(0.08)
            assert len(calls) == 0

            # 2. Meaningful 25% screen change -> triggers fast model, gets `noop`, skips slow reflector!
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.3, 3) + _jpeg(color=(60, 20, 20)))
            ws.send_json({"type": "media.frame.meta", "id": "m3", "ts": 0.3, "data": {"seq": 3, "width": 800, "height": 500, "display": 1, "scale": 2.0, "changed_rect": [0, 0, 400, 250]}})
            for _ in range(30):
                if len(calls) >= 1:
                    break
                time.sleep(0.02)
            time.sleep(0.08)
            assert [k for k, _ in calls] == ["fast"]  # Slow reflector was NOT called for `noop`!

            # 3. User now asks a question -> silent watch(noop) did NOT pollute rolling memory (Design 3),
            #    while the committed KV-cache prefix stays 100% byte-for-byte intact!
            assert rt.memory.stats()["kept_turns"] == 0
            ws.send_json({"type": "input.text.append", "id": "t1", "ts": 0.5, "data": {"text": "What error did I just see?"}})
            said = []
            for _ in range(25):
                ev = ws.receive_json()
                if ev["type"] == "say":
                    said.append(ev["data"]["text"])
                if ev["type"] == "computer.commands":
                    for c in ev["data"]["cmds"]:
                        ws.send_json({
                            "type": "computer.command.results",
                            "id": "ack_" + c["cmd_id"],
                            "ts": 0.6,
                            "data": {"results": [{"cmd_id": c["cmd_id"], "ok": True, "at": 0.6}]},
                        })
                if ev["type"] == "task.updated" and ev["data"]["state"] == "done":
                    break

            assert said == ["I saw the error in your previous screen."]
            # Smart mode: pure `say` + `done` completes in fast mode without slow thinking!
            assert [k for k, _ in calls] == ["fast", "fast"]
            # Committed KV prefix before ephemeral watch(noop) is 100% preserved & zero noop bloat!
            assert calls[1][1][0] == calls[0][1][0]
            assert len(calls[1][1]) == 2


def test_proactive_watch_action_escalates_to_reflector_and_respects_cooldown_and_voice_bargein(tmp_path):
    calls: list[tuple[str, list[dict]]] = []

    class ProactiveActAndBargeInLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 2.0
            self.watch_started = asyncio.Event()
            self.n = 0

        async def stream_fast_action(self, messages):
            calls.append(("fast", copy.deepcopy(messages)))
            self.n += 1
            if self.n == 1:
                # Proactive watch decides to pop up a message -> must escalate to slow reflector
                yield 'say "Build finished!"\n'
            elif self.n == 2:
                # Second proactive watch hangs mid-stream and gets interrupted by user voice/text!
                self.watch_started.set()
                await asyncio.sleep(5.0)
                yield "noop\n"
            else:
                yield 'say "Got your voice command"\n'
                yield 'done "ok"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append(("reflect", copy.deepcopy(messages)))
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": "",
                }),
                elapsed_ms=3.0,
            )

        async def aclose(self):
            return None

    async def _run():
        llm = ProactiveActAndBargeInLLM()
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            agent=AgentConfig(
                dry_run=True,
                proactive_screen_watch=True,
                watch_min_interval_s=0.05,
                watch_post_action_cooldown_s=5.0,
            ),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=llm,
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="watch-act"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=_jpeg(), width=800, height=500, seq=seq),
        )
        # 1. Proactive watch emits `say` -> completes cleanly & sets last_action_finished_at cooldown!
        res1 = await rt.submit_screen_watch(ScreenFrame(jpeg_bytes=_jpeg(), width=800, height=500, seq=1), change_ratio=0.3, wait=True)
        assert res1["status"] == "completed"
        assert [k for k, _ in calls] == ["fast"]
        assert rt.last_action_finished_at > 0

        # 2. Mid-watch voice/text barge-in interrupts cleanly & preserves 100% KV-cache prefix!
        await rt.submit_screen_watch(ScreenFrame(jpeg_bytes=_jpeg(), width=800, height=500, seq=2), change_ratio=0.3, wait=False)
        await asyncio.wait_for(llm.watch_started.wait(), timeout=2.0)
        res3 = await rt.submit_text("actually open terminal", wait=True)
        assert res3["status"] == "completed"

        # calls: watch1_fast(committed) -> watch2_fast(ephemeral interrupted, dropped cleanly) -> user_fast
        assert [k for k, _ in calls] == ["fast", "fast", "fast"]
        # Both watch2 and user_fast share 100% of the committed prefix from watch1 (`[sys, watch1_user, watch1_reply]`)
        assert calls[1][1][: len(calls[0][1])] == calls[0][1]
        assert calls[2][1][: len(calls[0][1])] == calls[0][1]
        assert calls[2][1][:-1] == calls[1][1][:-1]
        await rt.aclose()

    asyncio.run(_run())


def test_local_diff_masks_floating_bar_and_always_reflect_skips_watch_say(tmp_path):
    from PIL import ImageDraw
    from skydive_agent.api.skydive_session import SkydiveAppSession

    # 1. Change strictly inside bottom-center Floating Bar zone must NOT self-trigger
    im1 = Image.new("RGB", (1470, 956), (24, 30, 42))
    b1 = io.BytesIO()
    im1.save(b1, format="JPEG", quality=70)
    g1, r1, _, _, ratio1 = SkydiveAppSession._estimate_frame_diff_rect(None, b1.getvalue())
    assert r1 == [0, 0, 0, 0] and ratio1 == 0.0

    im2 = im1.copy()
    d2 = ImageDraw.Draw(im2)
    d2.rectangle([450, 780, 1020, 930], fill=(240, 245, 255))
    b2 = io.BytesIO()
    im2.save(b2, format="JPEG", quality=70)
    g2, r2, _, _, ratio2 = SkydiveAppSession._estimate_frame_diff_rect(g1, b2.getvalue())
    assert r2 == [0, 0, 0, 0] and ratio2 == 0.0

    # 1b. Two tiny distant corner changes must produce <1% true_ratio (never a 70% false bounding-box ratio!)
    im_corners = im2.copy()
    dc = ImageDraw.Draw(im_corners)
    dc.rectangle([40, 50, 70, 80], fill=(250, 250, 250))
    dc.rectangle([1380, 860, 1410, 890], fill=(250, 250, 250))
    bc = io.BytesIO()
    im_corners.save(bc, format="JPEG", quality=70)
    _, _, _, _, corner_ratio = SkydiveAppSession._estimate_frame_diff_rect(g2, bc.getvalue())
    assert 0.0 < corner_ratio < 0.015

    # 2. Change in main content area MUST trigger changed_rect & substantial true_ratio
    im3 = im2.copy()
    d3 = ImageDraw.Draw(im3)
    d3.rectangle([200, 150, 900, 500], fill=(37, 99, 235))
    b3 = io.BytesIO()
    im3.save(b3, format="JPEG", quality=70)
    _, r3, fw, fh, ratio3 = SkydiveAppSession._estimate_frame_diff_rect(g2, b3.getvalue())
    assert fw == 1470 and fh == 956 and r3[2] > 500 and r3[3] > 250 and ratio3 > 0.12

    # 3. Even with reflect_mode="always", proactive_watch pure `say` finishes in fast mode without slow reflection
    calls: list[str] = []

    class WatchNarrateLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            calls.append("fast")
            yield 'say "画面切换到了蓝色视频窗口"\ndone "narrated"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append("reflect")
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    async def _check():
        cfg = AppConfig(agent=AgentConfig(dry_run=True, reflect_mode="always", proactive_screen_watch=True))
        rt = SkyDiveRuntime(
            cfg,
            llm=WatchNarrateLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="watch-always"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=b3.getvalue(), width=1470, height=956, seq=seq),
        )
        res = await rt.submit_screen_watch(ScreenFrame(jpeg_bytes=b3.getvalue(), width=1470, height=956, seq=1), change_ratio=0.25, wait=True)
        assert res["status"] == "completed"
        assert calls == ["fast"]
        await rt.aclose()

    asyncio.run(_check())


def test_idle_watch_backoff_prevents_noop_bloat_and_resets_on_user_input(tmp_path):
    """Repeated idle `watch -> noop` checks back off to zero-LLM silent HistoryStore archiving,
    and immediately reset to full cadence as soon as the user speaks or types."""
    calls: list[str] = []

    class NoopWatchLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            calls.append("fast")
            last = str(messages[-1].get("content", ""))
            if "请实时输出画面的变化" in last:
                yield 'say "好的，我会实时播报"\ndone "ok"\n'
            else:
                yield "noop\n"

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            proactive_screen_watch=True,
            watch_min_interval_s=0.01,
            watch_min_change_ratio=0.02,
            watch_post_action_cooldown_s=0.0,
        ),
    )
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=NoopWatchLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="watch-backoff"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({
                "type": "session.create",
                "id": "c1",
                "ts": 0.0,
                "data": {"client": "MiniSkydive/0.2", "displays": [], "modes": ["drive"], "mode": "drive", "drive_consent": True},
            })
            ws.receive_json()
            ws.receive_json()

            # Simulate 6 rapid 10% changes: first 3 fire LLM, then backoff suppresses 10% changes (<15% / <6s)
            for seq in range(1, 7):
                ws.send_bytes(MEDIA_HEADER.pack(1, seq * 0.05, seq) + _jpeg(color=(10 * seq, 20, 40)))
                ws.send_json({"type": "media.frame.meta", "id": f"m{seq}", "ts": seq * 0.05, "data": {"seq": seq, "width": 800, "height": 500, "display": 1, "scale": 2.0, "change_ratio": 0.10}})
                time.sleep(0.05)

            assert len(calls) == 3

            # User sends a message -> resets backoff counter back to 0 immediately!
            ws.send_json({"type": "input.text.append", "id": "t1", "ts": 1.0, "data": {"text": "请实时输出画面的变化"}})
            for _ in range(25):
                ev = ws.receive_json()
                if ev["type"] == "computer.commands":
                    for c in ev["data"]["cmds"]:
                        ws.send_json({
                            "type": "computer.command.results",
                            "id": "ack_" + c["cmd_id"],
                            "ts": 1.05,
                            "data": {"results": [{"cmd_id": c["cmd_id"], "ok": True, "at": 1.05}]},
                        })
                if ev["type"] == "task.updated" and ev["data"]["state"] == "done":
                    break

            before = len(calls)
            ws.send_bytes(MEDIA_HEADER.pack(1, 1.2, 9) + _jpeg(color=(200, 40, 40)))
            ws.send_json({"type": "media.frame.meta", "id": "m9", "ts": 1.2, "data": {"seq": 9, "width": 800, "height": 500, "display": 1, "scale": 2.0, "change_ratio": 0.10}})
            for _ in range(30):
                if len(calls) > before:
                    break
                time.sleep(0.02)
            assert len(calls) > before


def test_idle_watch_noop_never_sticks_ui_label_on_action(tmp_path):
    """Background watch returning `noop` must NEVER flip the Floating Bar into Working/Action."""

    class OnlyNoopLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            yield "noop\n"

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            proactive_screen_watch=True,
            watch_min_interval_s=0.01,
            watch_min_change_ratio=0.02,
            watch_post_action_cooldown_s=0.0,
        ),
    )
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=OnlyNoopLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="label-state"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({
                "type": "session.create",
                "id": "c1",
                "ts": 0.0,
                "data": {"client": "MiniSkydive/0.2", "displays": [], "modes": ["drive"], "mode": "drive", "drive_consent": True},
            })
            ev1 = ws.receive_json()
            ev2 = ws.receive_json()
            assert ev1["type"] == "session.created"
            assert ev2["type"] == "computer.label.updated" and ev2["data"]["label"] == "Listening"

            # Trigger watch -> noop, then send single-Esc user stop, then live.stop:
            # NO `Working/Action` or `Paused` label may EVER be emitted!
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + _jpeg(color=(180, 40, 40)))
            ws.send_json({"type": "media.frame.meta", "id": "m1", "ts": 0.1, "data": {"seq": 1, "width": 800, "height": 500, "display": 1, "scale": 2.0, "change_ratio": 0.30}})
            time.sleep(0.15)
            ws.send_json({"type": "computer.input.nack", "id": "n1", "ts": 0.3, "data": {"scope": "user"}})
            ws.send_json({"type": "live.stop", "id": "lstop", "ts": 0.35, "data": {}})
            seen_labels: list[tuple[str, str | None]] = []
            for _ in range(10):
                ev = ws.receive_json()
                if ev["type"] == "computer.label.updated":
                    seen_labels.append((ev["data"]["label"], ev["data"].get("detail")))
                    if ev["data"]["label"] == "Idle":
                        break
            assert seen_labels == [("Idle", None)], f"Unexpected label transitions during watch noop / user stop: {seen_labels}"


def test_runtime_exception_closes_active_task_and_resets_label_to_listening(tmp_path):
    """If the LLM stream raises an error mid-task, activeTask MUST close and label MUST return to Listening."""

    class FailingLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            raise RuntimeError("transient connection reset")
            yield ""  # pragma: no cover

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True, proactive_screen_watch=False))
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=FailingLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="err-reset"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({
                "type": "session.create",
                "id": "c1",
                "ts": 0.0,
                "data": {"client": "MiniSkydive/0.2", "displays": [], "modes": ["drive"], "mode": "drive", "drive_consent": True},
            })
            assert ws.receive_json()["type"] == "session.created"
            assert ws.receive_json()["data"]["label"] == "Listening"
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + _jpeg(color=(40, 80, 120)))
            ws.send_json({"type": "input.text.append", "id": "t1", "ts": 0.2, "data": {"text": "上。"}})

            task_states: list[str] = []
            labels: list[str] = []
            saw_error = False
            for _ in range(15):
                ev = ws.receive_json()
                if ev["type"] == "task.updated":
                    task_states.append(ev["data"]["state"])
                elif ev["type"] == "computer.label.updated":
                    labels.append(ev["data"]["label"])
                elif ev["type"] == "error":
                    saw_error = True
                if saw_error and task_states and task_states[-1] == "stopped" and labels and labels[-1] == "Listening":
                    break

            assert saw_error, "Expected error event"
            assert task_states and task_states[-1] == "stopped", f"Active task leaked after error: {task_states}"
            assert labels and labels[-1] == "Listening", f"Label stayed stuck after error: {labels}"


def test_early_partial_noop_never_triggers_working_action_or_stop_button(tmp_path):
    """Speculative partial speech returning `noop` must NEVER flip the Floating Bar to Working/Action."""

    class OnlyNoopLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            yield "noop\n"

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True, early_action_on_partial=True))
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=OnlyNoopLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="early-noop-ui"))
    seen_events: list[str] = []

    async def _collect(ev):
        seen_events.append(ev.type)

    rt.on_event(_collect)
    import asyncio
    res = asyncio.run(rt.submit_partial_speech("让我们能玩来玩", wait=True))
    assert res["status"] == "early_noop"
    assert "task.started" not in seen_events, f"early_partial should not emit task.started: {seen_events}"


def test_single_esc_or_stop_prevents_watch_from_resurrecting_stopped_task(tmp_path):
    """After user stops a task via single-Esc / Stop button, screen changes must NOT trigger watch until next user input."""
    watch_calls: list[str] = []

    class TrackingLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            last_txt = str(messages[-1]["content"])
            if "proactive_screen_change" in last_txt:
                watch_calls.append(last_txt)
            yield 'wait 2000\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            proactive_screen_watch=True,
            watch_min_interval_s=0.01,
            watch_min_change_ratio=0.02,
            watch_post_action_cooldown_s=0.0,
        ),
    )
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=TrackingLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="esc-no-resurrect"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({"type": "session.create", "id": "c1", "ts": 0.0, "data": {"client": "MiniSkydive/1.0", "displays": [], "modes": ["drive"], "mode": "drive", "drive_consent": True}})
            ws.receive_json(); ws.receive_json()
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + _jpeg(color=(40, 40, 40)))
            ws.send_json({"type": "input.text.append", "id": "t1", "ts": 0.2, "data": {"text": "播放周杰伦的歌"}})
            time.sleep(0.08)
            # Single-Esc / Stop button (scope="user")
            ws.send_json({"type": "computer.input.nack", "id": "n1", "ts": 0.3, "data": {"scope": "user"}})
            time.sleep(0.1)
            # Now user switches windows / closes browser (big 70% screen change) -> watch MUST NOT fire!
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.5, 2) + _jpeg(color=(220, 220, 220)))
            ws.send_json({"type": "media.frame.meta", "id": "m2", "ts": 0.5, "data": {"seq": 2, "width": 800, "height": 500, "display": 1, "scale": 2.0, "change_ratio": 0.72}})
            time.sleep(0.25)
            assert len(watch_calls) == 0, f"Watch resurrected task after user Stop/Esc: {watch_calls}"


@pytest.mark.parametrize("history_available", [True, False])
def test_backed_off_watch_archives_without_running_llm(tmp_path, monkeypatch, capsys, history_available):
    from skydive_agent.api.skydive_session import SkydiveAppSession

    class NoLLM:
        async def stream_fast_action(self, *_args):
            raise AssertionError("archive-only watch must not call the model")
            yield

    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True, proactive_screen_watch=True))
    cfg.context.runs_dir = str(tmp_path)
    history = HistoryStore(tmp_path, session_id="backed-off")
    rt = SkyDiveRuntime(cfg, llm=NoLLM(), asr=MockASR(), history=history)
    session = SkydiveAppSession(None, rt)
    session.live_on = True
    session._consecutive_watch_noops = 6
    session._last_bg_archive_at = float("-inf")
    frame = ScreenFrame(jpeg_bytes=_jpeg(), width=800, height=500, seq=10, ts=0.1)

    if not history_available:
        def save_failed(_frame, *, label):
            assert label == "background_observe"
            raise OSError("synthetic disk failure")

        monkeypatch.setattr(session.runtime.history, "save_frame", save_failed)

    asyncio.run(session._maybe_trigger_screen_watch({"change_ratio": 0.4}, frame_override=frame))

    if not history_available:
        assert session.runtime._latest_frame is None
        assert "Could not archive background frame" in capsys.readouterr().out
        return

    assert session.runtime._latest_frame is not None
    assert session.runtime._latest_frame.seq == session.runtime._frame_seq
    events = read_lines(session.runtime.history.events_path)
    assert any(json.loads(line).get("label") == "background_observe" for line in events)


# === test_post_action_fresh_frame.py ===
"""Regression tests for stale post-action screenshots (pause/play toggle loop)."""
import asyncio
import base64
import io
import json
import time
from typing import Any, AsyncIterator

from PIL import Image, ImageDraw
from starlette.testclient import TestClient

from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def _fresh_jpeg(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 180), color).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _last_image_b64(messages: list[dict[str, Any]]) -> str:
    """Extract the last attached screenshot data-URL payload from the final user message."""
    content = messages[-1]["content"]
    assert isinstance(content, list), "expected multimodal user message with an image"
    for part in reversed(content):
        if isinstance(part, dict) and part.get("type") == "image_url":
            url = str(part["image_url"]["url"])
            return url.split(",", 1)[1]
    raise AssertionError("no image_url part attached")


def _prompt_text(messages: list[dict[str, Any]]) -> str:
    content = messages[-1]["content"]
    if isinstance(content, str):
        return content
    return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))


class _ToggleLLM:
    """Fast model emits one `press space` then finishes after seeing the updated screenshot."""

    def __init__(self) -> None:
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms = 1.0
        self.fast_messages: list[list[dict[str, Any]]] = []
        self.reflect_calls = 0

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.fast_messages.append(list(messages))
        if len(self.fast_messages) == 1:
            yield "press space\n"
        else:
            yield 'done "paused"\n'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        self.reflect_calls += 1
        return LLMCallResult(
            content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
            elapsed_ms=2.0,
        )

    async def aclose(self) -> None:
        return None


def test_post_action_capture_waits_for_fresh_frame_instead_of_reusing_stale_cache(tmp_path):
    old_jpg = _fresh_jpeg((20, 30, 40))
    new_jpg = _fresh_jpeg((230, 180, 40))
    old_ts = time.time() - 1.0
    release_at = {"t": 0.0}

    def provider(seq: int) -> ScreenFrame:
        # Simulates a cached ScreenCaptureKit "latest frame": the same old bytes/timestamp are returned
        # until the throttled stream catches up, after which a genuinely fresh frame becomes available.
        if release_at["t"] > 0 and time.monotonic() >= release_at["t"]:
            return ScreenFrame(jpeg_bytes=new_jpg, width=320, height=180, seq=seq, ts=time.time())
        return ScreenFrame(jpeg_bytes=old_jpg, width=320, height=180, seq=seq, ts=old_ts)

    async def execute(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        if cmd.verb == "press":
            # Action succeeded immediately, but the screen stream lags ~120ms behind it.
            release_at["t"] = time.monotonic() + 0.12
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0)

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.dry_run = False
    cfg.agent.post_action_settle_ms = 0
    cfg.agent.post_action_fresh_timeout_ms = 600
    llm = _ToggleLLM()
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=CallbackExecutor(execute),
        history=HistoryStore(tmp_path, session_id="fresh-wait"),
        frame_provider=provider,
    )

    t0 = time.monotonic()
    res = asyncio.run(rt.submit_text("暂停左边的视频", wait=True))
    elapsed = time.monotonic() - t0

    assert res["status"] == "completed"
    assert len(llm.fast_messages) == 2
    # The second fast step must see the fresh paused frame, never the stale pre-action frame.
    shown_b64 = _last_image_b64(llm.fast_messages[1])
    assert shown_b64 == base64.b64encode(new_jpg).decode("ascii")
    assert shown_b64 != base64.b64encode(old_jpg).decode("ascii")
    assert "could NOT be confirmed as fresh" not in _prompt_text(llm.fast_messages[1])
    # It waited for the fresh frame (>=120ms) without hitting the timeout fallback.
    assert elapsed >= 0.12
    assert elapsed < 1.5


def test_post_action_capture_timeout_fallback_warns_model_not_to_retry_toggle(tmp_path):
    old_jpg = _fresh_jpeg((15, 25, 35))
    old_ts = time.time() - 2.0

    def provider(seq: int) -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=old_jpg, width=320, height=180, seq=seq, ts=old_ts)

    async def execute(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0)

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.dry_run = False
    cfg.agent.post_action_settle_ms = 0
    cfg.agent.post_action_fresh_timeout_ms = 80
    llm = _ToggleLLM()
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=CallbackExecutor(execute),
        history=HistoryStore(tmp_path, session_id="fresh-timeout"),
        frame_provider=provider,
    )

    t0 = time.monotonic()
    res = asyncio.run(rt.submit_text("暂停左边的视频", wait=True))
    elapsed = time.monotonic() - t0

    assert res["status"] == "completed"
    assert len(llm.fast_messages) == 2
    second_prompt = _prompt_text(llm.fast_messages[1])
    # Fallback frame is still attached, but the model is explicitly warned that it may predate the action.
    assert "could NOT be confirmed as fresh" in second_prompt
    assert "press space" in second_prompt
    assert elapsed >= 0.08
    assert elapsed < 1.5


def test_app_session_requests_on_demand_fresh_frame_after_action(tmp_path):
    old_jpg = _fresh_jpeg((10, 10, 10))
    new_jpg = _fresh_jpeg((240, 230, 60))

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.agent.post_action_settle_ms = 0
    llm = _ToggleLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), history=HistoryStore(tmp_path, session_id="ff-base"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({
                "type": "session.create",
                "id": "c1",
                "ts": 0.0,
                "data": {
                    "client": "Skydive-Agent.app/0.3",
                    "displays": [{"id": 1, "width_pt": 1470, "height_pt": 956, "scale": 2.0, "origin": [0, 0]}],
                    "modes": ["drive", "dry-run"],
                    "mode": "drive",
                    "drive_consent": True,
                    "capabilities": ["fresh_frame"],
                },
            })
            assert ws.receive_json()["type"] == "session.created"
            assert ws.receive_json()["type"] == "computer.label.updated"

            # Initial cached ScreenCaptureKit frame (playing video).
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + old_jpg)
            ws.send_json({"type": "input.text.append", "id": "t1", "ts": 0.2, "data": {"text": "暂停左边的视频"}})

            fresh_request_seen = False
            for _ in range(80):
                ev = ws.receive_json()
                if ev["type"] == "computer.commands":
                    for c in ev["data"]["cmds"]:
                        ws.send_json({
                            "type": "computer.command.results",
                            "id": "ack_" + c["cmd_id"],
                            "ts": 0.3,
                            "data": {"results": [{"cmd_id": c["cmd_id"], "ok": True, "at": 0.3}]},
                        })
                elif ev["type"] == "media.frame.request":
                    fresh_request_seen = True
                    req_id = ev["data"]["request_id"]
                    # Advance past Windows 15.6ms wall-clock tick so fresh post-action capture timestamp > cutoff
                    time.sleep(0.02)
                    # App answers with a freshly captured paused frame.
                    ws.send_bytes(MEDIA_HEADER.pack(1, 0.4, 9) + new_jpg)
                    ws.send_json({
                        "type": "media.frame.result",
                        "id": "fr_result",
                        "ts": 0.41,
                        "data": {"request_id": req_id, "ok": True, "seq": 9},
                    })
                if ev["type"] == "task.updated" and ev["data"]["state"] == "done":
                    break

            assert fresh_request_seen
            assert len(llm.fast_messages) == 2
            shown_b64 = _last_image_b64(llm.fast_messages[1])
            assert shown_b64 == base64.b64encode(new_jpg).decode("ascii")
            assert "could NOT be confirmed as fresh" not in _prompt_text(llm.fast_messages[1])


def test_post_action_frame_preserved_when_newer_motion_frames_arrive(tmp_path):
    """When live motion frames stream in right after `pending_fast_frame`, both the immediate
    post-action frame AND newer motion frames must be attached in chronological order."""
    init_jpg = _fresh_jpeg((10, 20, 30))
    post_click_jpg = _fresh_jpeg((220, 180, 20))
    later_motion_jpg = _fresh_jpeg((40, 210, 90))

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.dry_run = False
    cfg.agent.auto_capture_screen = False
    cfg.agent.post_action_settle_ms = 0
    llm = _ToggleLLM()
    rt_holder: dict[str, SkyDiveRuntime] = {}

    def fresh_prov(seq: int) -> ScreenFrame:
        fr = ScreenFrame(jpeg_bytes=post_click_jpg, width=320, height=180, seq=seq, ts=time.time())
        # Simulate a fast animation frame arriving immediately after the post-action confirmation capture
        later = ScreenFrame(jpeg_bytes=later_motion_jpg, width=320, height=180, seq=seq + 100, ts=fr.ts + 0.05)
        rt_holder["rt"].push_live_stream_update(frame=later, change_ratio=0.25)
        return fr

    async def execute(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0)

    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=CallbackExecutor(execute),
        history=HistoryStore(tmp_path, session_id="motion-preserve"),
        fresh_frame_provider=fresh_prov,
    )
    rt_holder["rt"] = rt
    rt.update_frame(init_jpg, 320, 180)

    res = asyncio.run(rt.submit_text("点击开始", wait=True))
    assert res["status"] == "completed"
    assert len(llm.fast_messages) == 2
    img_parts = [p for p in llm.fast_messages[1][-1]["content"] if isinstance(p, dict) and p.get("type") == "image_url"]
    assert len(img_parts) == 2, f"Expected both post-click frame and newer motion frame, got {len(img_parts)}"
    assert "Motion sequence attached (2 chronological frames" in _prompt_text(llm.fast_messages[1])


_BLANK, _RESULT = (240, 240, 240), (20, 20, 20)
_HIGHLIGHT = "a button lights up"


def _after_action(monkeypatch, tmp_path, timeline: list[tuple[float, Any]], *, line: str = "click 100 100", moving: bool = False):
    """Run one GUI step with a 0.4 s maximum wait; `timeline` = (seconds after the action, screen from then on).

    Returns (whether the model was then shown `_RESULT`, seconds from the action to that screenshot).
    """
    acted_at = [0.0]
    shot_at = [0.0]
    looks = [0]

    def screen() -> Image.Image:
        looks[0] += 1
        state = [st for at, st in timeline if time.monotonic() - acted_at[0] >= at][-1]
        im = Image.new("RGB", (320, 180), _BLANK if state == _HIGHLIGHT else state)
        if state == _HIGHLIGHT:
            ImageDraw.Draw(im).rectangle((90, 95, 115, 105), fill=(40, 90, 220))
        # A real screen never holds completely still: a caret or spinner differs in every copy
        x = 8 * (looks[0] % 10)
        ImageDraw.Draw(im).rectangle((x, 4, x + 6, 10), fill=(130, 130, 130))
        return im

    def thumbnail(*_) -> Image.Image:
        im = screen().convert("L")
        time.sleep(0.02)
        return im

    def fresh(seq: int) -> ScreenFrame:
        shot_at[0] = time.monotonic()
        buf = io.BytesIO()
        screen().save(buf, format="JPEG", quality=75)
        return ScreenFrame(jpeg_bytes=buf.getvalue(), width=320, height=180, seq=seq, ts=time.time() + 0.02)

    async def execute(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        if cmd.verb != "done":
            for color in ((90, 0, 0), (0, 90, 0)) if moving else ():
                rt.push_live_stream_update(frame=ScreenFrame(_fresh_jpeg(color), 320, 180, seq=1), change_ratio=0.3)
            acted_at[0] = time.monotonic()
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0)

    class _OneActionLLM(_ToggleLLM):
        async def stream_fast_action(self, messages):
            self.fast_messages.append(list(messages))
            yield f"{line}\n" if len(self.fast_messages) == 1 else 'done "ok"\n'

    monkeypatch.setattr("skydive_agent.agent.runtime.capture_windows_thumbnail", thumbnail)
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.dry_run = False
    cfg.agent.device_target = "windows"
    cfg.agent.post_action_settle_ms = 400
    llm = _OneActionLLM()
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=CallbackExecutor(execute),
        history=HistoryStore(tmp_path, session_id="after-action"),
        fresh_frame_provider=fresh,
    )
    assert asyncio.run(rt.submit_text("open it", wait=True))["status"] == "completed"
    images = [part for part in llm.fast_messages[1][-1]["content"] if part.get("type") == "image_url"]
    with Image.open(io.BytesIO(base64.b64decode(images[0]["image_url"]["url"].split(",", 1)[1]))) as im:
        dark = im.convert("L").getpixel((300, 170)) < 80  # A corner, away from the red click marker
    return dark, shot_at[0] - acted_at[0]


def test_click_goes_on_as_soon_as_its_result_is_on_screen(monkeypatch, tmp_path):
    shown, waited = _after_action(monkeypatch, tmp_path, [(0.0, _BLANK), (0.05, _RESULT)])
    assert shown
    assert waited < 0.3


def test_click_highlight_alone_does_not_end_the_wait(monkeypatch, tmp_path):
    """The button lights up at once, its window opens later: the model must see the window."""
    shown, _ = _after_action(monkeypatch, tmp_path, [(0.0, _BLANK), (0.03, _HIGHLIGHT), (0.3, _RESULT)])
    assert shown


@pytest.mark.parametrize(
    "timeline, how",
    [
        ([(0.0, _BLANK)], {}),
        ([(0.0, _BLANK), (0.05, _RESULT)], {"line": "press enter"}),
        ([(0.0, _BLANK), (0.05, _RESULT)], {"moving": True}),
    ],
    ids=["nothing changed", "not a click", "video playing"],
)
def test_full_wait_when_a_change_cannot_tell(monkeypatch, tmp_path, timeline, how):
    _, waited = _after_action(monkeypatch, tmp_path, timeline, **how)
    assert 0.38 <= waited < 0.6


def _carry_out(monkeypatch, tmp_path, reply, *, changes=(), fails=(), after=0.05, cut=False, **agent):
    """What is done of `reply` (`cut`: which ran out of room), and how the model then sees that reply. A command in `changes` shows something else `after` seconds later."""
    shown: list[tuple[float, int]] = [(0.0, 240)]

    def thumbnail(*_) -> Image.Image:
        return Image.new("L", (320, 180), [shade for at, shade in shown if time.monotonic() >= at][-1])

    async def execute(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        ran.append(cmd.raw)
        if cmd.raw in changes:
            shown.append((time.monotonic() + after, 240 - 60 * len(shown)))
        return ActionResult(command=cmd, ok=cmd.raw not in fails, error="no" if cmd.raw in fails else None)

    class OneReplyLLM(_ToggleLLM):
        async def stream_fast_action(self, messages):
            self.fast_messages.append(list(messages))
            yield reply if len(self.fast_messages) == 1 else 'done "ok"\n'
            if cut and len(self.fast_messages) == 1:
                yield CUT_OFF

        stream_deep_action = stream_fast_action

    monkeypatch.setattr("skydive_agent.agent.runtime.capture_windows_thumbnail", thumbnail)
    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(
        **{"dry_run": False, "device_target": "windows", "post_action_settle_ms": 200, **agent}))
    ran: list[str] = []
    rt = SkyDiveRuntime(cfg, llm=(llm := OneReplyLLM()), asr=MockASR(), executor=CallbackExecutor(execute),
                        history=HistoryStore(tmp_path, session_id="reply"),
                        frame_provider=lambda seq: ScreenFrame(_total_steps_jpeg(), 800, 500, seq=seq))
    assert asyncio.run(rt.submit_text("fill it in", wait=True))["status"] == "completed"
    return ran[:-1], next(m["content"] for m in llm.fast_messages[1] if m["role"] == "assistant")


_FORM = ["click 10 10", 'type "Kim"', "click 10 50", "press tab", 'type "Seoul"']


def test_a_reply_of_several_commands_is_carried_out_in_order(monkeypatch, tmp_path):
    ran, seen = _carry_out(monkeypatch, tmp_path, "\n".join(_FORM))
    assert ran == _FORM and "NOT carried out" not in seen


@pytest.mark.parametrize("reply", [
    ["scroll 10 10 0 -500"] * 3,  # zooming, a long list
    ["press space", "press a", "press space"],  # a game
    ["click 10 10", 'rhythm 90 860 d=410 f=470'],  # the click starts the song
    ["click 10 10", "track"],
    ["click 10 10", "bridge"],
    ["click 10 10", "tune space"],
    ["click 10 10", 'cues a="a door opens" b="a lamp"'],
    ["stroke 10 10 90 90", "circle 50 50 20", "stroke 10 90 90 10"],
    ["mouse_down 10 10", "move 50 50", "move 90 90", "mouse_up 90 90"],
], ids=["scroll", "game", "rhythm", "shells", "bridges", "tune", "cues", "drawing", "held"])
def test_what_changes_the_screen_all_the_time_is_carried_out_to_its_end(monkeypatch, tmp_path, reply):
    ran, seen = _carry_out(monkeypatch, tmp_path, "\n".join(reply), changes=reply)
    assert ran == reply and "NOT carried out" not in seen


def test_the_mouse_button_is_let_go_whatever_failed(monkeypatch, tmp_path):
    ran, _ = _carry_out(monkeypatch, tmp_path, "mouse_down 10 10\nmove 50 50\nmove 90 90\nmouse_up 90 90\nclick 5 5", fails=["move 50 50"])
    assert ran == ["mouse_down 10 10", "move 50 50", "mouse_up 90 90"]


@pytest.mark.parametrize("after", [0.0, 0.05], ids=["at-once", "later"])
@pytest.mark.parametrize("reply, how, done", [
    (_FORM, {"fails": _FORM[:1]}, 1),
    (["click 10 10", 'say "Saved."', 'done "saved"'], {"fails": ["click 10 10"]}, 1),  # or the user is told that it worked
    (_FORM, {"changes": _FORM[:1]}, 1),  # a dialog has come up over the other fields
    (_FORM, {"changes": _FORM[1:2]}, 2),  # suggestions below the field
    (["click 10 10", "wait 60", "click 10 50"], {"changes": ["click 10 10"]}, 1),  # `wait` never gets to the executor
    (["scroll 10 10 0 500"] * 2 + ["click 10 50"], {"changes": ["scroll 10 10 0 500"]}, 2),
    (["click 10 10"] * 2, {"changes": ["click 10 10"]}, 1),  # another button may be there now
    (["hotkey ctrl+n", 'type "Kim"'], {"changes": ["hotkey ctrl+n"]}, 1),
    (['open_app "Notepad"', "wait 60", 'type "Kim"'], {}, 1),
], ids=["failed", "failed-say", "dialog", "suggestions", "wait", "scrolled", "same-click", "hotkey", "opened"])
def test_a_reply_ends_where_the_screen_is_no_longer_the_one_it_was_made_for(monkeypatch, tmp_path, reply, how, done, after):
    ran, seen = _carry_out(monkeypatch, tmp_path, "\n".join(reply), after=after, **how)
    real = [line for line in reply if not line.startswith("wait")]
    assert ran == real[:done]
    assert seen.startswith(reply[0]) and f"\n# `{real[done]}` and the lines after it were NOT carried out: " in seen


def test_a_reply_that_broke_off_earlier_is_not_gone_on_with_where_it_was_cut_off(monkeypatch, tmp_path):
    ran, seen = _carry_out(monkeypatch, tmp_path, "\n".join([*_FORM, "click 9"]), changes=_FORM[:1], cut=True)
    assert ran == _FORM[:1] and seen.startswith("\n".join(_FORM) + f"\n# `{_FORM[1]}` and the lines after it were NOT carried out: ")
    ran, seen = _carry_out(monkeypatch, tmp_path / "b", "\n".join([*_FORM, "click 9"]), cut=True)
    assert ran == _FORM and seen.startswith("\n".join(_FORM) + "\n# Your reply was too long") and "`click 9...` was NOT carried out" in seen


def test_deep_mode_still_waits_for_the_result_of_its_move(monkeypatch, tmp_path):
    t0 = time.monotonic()
    ran, seen = _carry_out(monkeypatch, tmp_path, "click 10 10\nwait 700\n", changes=["click 10 10"], mode="deep")
    assert ran == ["click 10 10"] and "NOT carried out" not in seen and time.monotonic() - t0 >= 0.7


def test_several_commands_at_once_only_on_windows():
    """Elsewhere nothing would notice between them that the screen has changed."""
    assert all("however many they are" in rule for rule in (_FAST_OUTPUT, _DEEP_OUTPUT))
    assert all("exactly one GUI command" in rule for rule in (_ONE_OUTPUT, _ONE_DEEP_OUTPUT))
    for target in ("macos", "windows", "linux", "android"):
        prompt = build_system_prompt(target)
        assert ("EXACTLY ONE** executable" in prompt, "ONE GUI command in a reply" in prompt, "What is hard to undo" in prompt) == (
            (False, False, True) if target == "windows" else (True, True, False))


def test_click_waits_in_full_when_the_screen_cannot_be_read(monkeypatch, tmp_path):
    def locked(_monitor) -> Image.Image:
        raise RuntimeError("desktop is locked")

    monkeypatch.setattr("skydive_agent.agent.runtime.capture_windows_thumbnail", locked)
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.post_action_settle_ms = 200
    rt = SkyDiveRuntime(cfg, llm=_ToggleLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="locked"))
    t0 = time.monotonic()
    asyncio.run(rt._wait_for_click_result())
    assert 0.18 <= time.monotonic() - t0 < 0.4


# === test_design2_design3_and_game.py ===
import asyncio
import copy
import io
import json
import time

from PIL import Image, ImageDraw

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


def _render_scene(w: int = 800, h: int = 500, bg=(20, 26, 38), box=None, box_color=(220, 40, 40)) -> bytes:
    im = Image.new("RGB", (w, h), bg)
    if box is not None:
        ImageDraw.Draw(im).rectangle(box, fill=box_color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=65)
    return buf.getvalue()


def test_design3_30_silent_watch_noops_never_pollute_or_evict_early_user_task(tmp_path):
    """30 consecutive silent `proactive_watch -> noop` polls under a tight 11K context budget must:
    1) add ZERO turns to rolling memory,
    2) trigger ZERO evictions (`prefix_epoch == 0`),
    3) preserve 100% KV-cache prefix hit and the user's earliest outer instruction verbatim.
    """
    calls: list[list[dict]] = []

    class SilentWatchLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            calls.append(copy.deepcopy(messages))
            last_txt = str(messages[-1].get("content", ""))
            if "下载完成时提醒我" in last_txt:
                yield 'say "好的，我会盯着下载进度。"\ndone "watching"\n'
            elif "你记得我刚才让你盯什么吗" in last_txt:
                yield 'say "记得，你在等下载完成提醒。"\ndone "recalled"\n'
            else:
                yield "noop\n"

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(
                content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
                elapsed_ms=2.0,
            )

        async def aclose(self):
            return None

    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            context=ContextConfig(max_tokens=12288, reserve_output_tokens=1024, runs_dir=str(tmp_path)),
            agent=AgentConfig(
                dry_run=True,
                reflect_mode="smart",
                proactive_screen_watch=True,
                watch_min_interval_s=0.0,
                watch_post_action_cooldown_s=0.0,
            ),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=SilentWatchLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="design3-noop-stress"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=_render_scene(), width=800, height=500, seq=seq),
        )
        # 1. User sets an early monitoring instruction
        r0 = await rt.submit_text("下载完成时提醒我", wait=True)
        assert r0["status"] == "completed"
        st_before = rt.memory.stats()
        assert st_before["kept_turns"] == 2
        assert st_before["prefix_epoch"] == 0
        committed_prefix = rt.memory.messages()

        # 2. 30 consecutive screen changes that produce `noop` (~30,000 tokens if polluted -> would evict 10K window!)
        for i in range(1, 31):
            fr = ScreenFrame(
                jpeg_bytes=_render_scene(bg=(20 + i, 26, 38), box=[100 + i * 5, 100, 220 + i * 5, 180]),
                width=800,
                height=500,
                seq=10 + i,
            )
            res = await rt.submit_screen_watch(fr, change_ratio=0.18, wait=True)
            assert res["status"] == "noop"

        st_after = rt.memory.stats()
        assert st_after["kept_turns"] == 2, f"Silent noops polluted memory: {st_after}"
        assert st_after["eviction_events"] == 0
        assert st_after["prefix_epoch"] == 0
        # Every single silent watch reused 100% of the exact committed prefix!
        for watch_msgs in calls[1:]:
            assert watch_msgs[: len(committed_prefix)] == committed_prefix

        # 3. User later asks a follow-up -> 100% KV prefix hit and original instruction still verbatim!
        r_end = await rt.submit_text("你记得我刚才让你盯什么吗", wait=True)
        assert r_end["status"] == "completed"
        assert calls[-1][: len(committed_prefix)] == committed_prefix
        assert any("下载完成时提醒我" in str(m.get("content", "")) for m in calls[-1])
        await rt.aclose()

    asyncio.run(_run())


def test_design3_early_partial_noops_never_pollute_memory(tmp_path):
    """Speculative `early_partial -> early_noop` probes must NOT append junk turns into memory."""

    class EarlyNoopLLM:
        last_usage = {}
        last_ttft_ms = 1.0

        async def stream_fast_action(self, messages):
            last_txt = str(messages[-1].get("content", ""))
            if "Trigger: partial_speech" in last_txt:
                yield "noop\n"
            else:
                yield 'say "好的"\ndone "ok"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=1.0)

        async def aclose(self):
            return None

    async def _run():
        cfg = AppConfig(
            agent=AgentConfig(dry_run=True, reflect_mode="smart", early_action_on_partial=True),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=EarlyNoopLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="design3-partial-noop"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=_render_scene(), width=800, height=500, seq=seq),
        )
        for p in ("帮我", "帮我看一下", "帮我看一下这个", "帮我看一下这个页面"):
            res = await rt.submit_partial_speech(p, wait=True)
            assert res["status"] == "early_noop"
        assert rt.memory.stats()["kept_turns"] == 0
        assert rt.memory.stats()["prefix_epoch"] == 0
        await rt.aclose()

    asyncio.run(_run())


def test_design2_nested_proactive_watches_system2_cleans_only_resolved_inner_task(tmp_path):
    """Nested monitoring test (Design 2):
    - Outer watch A: '下载完成时叫我'
    - Inner watch B: '如果出现红色报错弹窗也马上提醒我'
    When B triggers proactively:
      1) Fast emits `say` alert immediately,
      2) Low-think System 2 `cleanup_proactive_state` removes ONLY B and preserves outer watch A verbatim,
      3) Next screen watch prompt explicitly includes preserved outer watch A (and NOT B),
      4) When A later triggers, System 2 resolves A and clears active watches completely,
      5) 100% append-only KV prefix preserved (`prefix_epoch == 0`) throughout!
    """
    calls: list[tuple[str, list[dict]]] = []
    cleanup_events: list[dict] = []

    class NestedWatchLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 2.0
            self.cleanup_n = 0

        async def stream_fast_action(self, messages):
            calls.append(("fast", copy.deepcopy(messages)))
            last_txt = str(messages[-1].get("content", ""))
            if "下载完成时叫我" in last_txt:
                yield 'say "好的，下载完成我会叫你。"\ndone "outer_registered"\n'
            elif "红色报错弹窗" in last_txt:
                yield 'say "明白，出现红色报错弹窗也会立刻提醒。"\ndone "inner_registered"\n'
            elif "Trigger: proactive_screen_change" in last_txt:
                # Inspect frame seq / scene via active state or step counter
                if "Active pending watches/tasks" not in last_txt:
                    # First alert: inner red popup triggered (after 2 noops)
                    if len([c for c in calls if c[0] == "fast"]) <= 4:
                        yield "noop\n"
                    else:
                        yield 'say "注意：屏幕上出现了红色报错弹窗！"\ndone "alerted_popup"\n'
                else:
                    # After inner cleanup, outer watch A is explicitly preserved!
                    assert "下载完成时叫我" in last_txt
                    assert "红色报错弹窗" not in last_txt
                    # An alert placed on the screen counts as delivered, exactly like `say`
                    yield 'label 400 250 "下载已经全部完成了！" anchor=center size=60\ndone "alerted_download"\n'
            else:
                yield "noop\n"

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append(("reflect", copy.deepcopy(messages)))
            self.cleanup_n += 1
            if self.cleanup_n == 1:
                payload = {
                    "resolved_items": ["如果出现红色报错弹窗也马上提醒我"],
                    "remaining_active_watches": ["下载完成时叫我"],
                    "should_keep_watching": True,
                }
            else:
                payload = {
                    "resolved_items": ["下载完成时叫我"],
                    "remaining_active_watches": [],
                    "should_keep_watching": False,
                }
            return LLMCallResult(content=json.dumps(payload, ensure_ascii=False), elapsed_ms=3.5)

        async def aclose(self):
            return None

    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            agent=AgentConfig(
                dry_run=True,
                reflect_mode="smart",
                proactive_screen_watch=True,
                watch_min_interval_s=0.0,
                watch_post_action_cooldown_s=0.0,
            ),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=NestedWatchLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="design2-nested"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=_render_scene(), width=800, height=500, seq=seq),
        )

        async def _on_ev(ev):
            if ev.type == "reflection.state_cleanup":
                cleanup_events.append(ev.data)

        rt.on_event(_on_ev)

        # Register outer A + inner B
        await rt.submit_text("下载完成时叫我", wait=True)
        await rt.submit_text("如果出现红色报错弹窗也马上提醒我", wait=True)
        turns_before_noops = rt.memory.stats()["kept_turns"]
        assert turns_before_noops == 4

        # 2 silent noops -> ZERO memory pollution
        for idx in range(2):
            r = await rt.submit_screen_watch(
                ScreenFrame(jpeg_bytes=_render_scene(bg=(20 + idx, 30, 40)), width=800, height=500, seq=10 + idx),
                change_ratio=0.1,
                wait=True,
            )
            assert r["status"] == "noop"
        assert rt.memory.stats()["kept_turns"] == 4

        # Inner red popup triggers proactive alert -> System 2 cleans ONLY inner B, keeps outer A!
        r_inner = await rt.submit_screen_watch(
            ScreenFrame(jpeg_bytes=_render_scene(box=[200, 150, 600, 350], box_color=(230, 30, 30)), width=800, height=500, seq=20),
            change_ratio=0.35,
            wait=True,
        )
        assert r_inner["status"] == "completed"
        assert len(cleanup_events) == 1
        assert cleanup_events[0]["resolved_items"] == ["如果出现红色报错弹窗也马上提醒我"]
        assert cleanup_events[0]["remaining_active_watches"] == ["下载完成时叫我"]
        assert rt._active_watch_items == ["下载完成时叫我"]

        # Outer download completes -> triggers alert using preserved outer watch A -> System 2 clears all!
        r_outer = await rt.submit_screen_watch(
            ScreenFrame(jpeg_bytes=_render_scene(box=[100, 200, 700, 260], box_color=(30, 210, 80)), width=800, height=500, seq=21),
            change_ratio=0.25,
            wait=True,
        )
        assert r_outer["status"] == "completed"
        assert len(cleanup_events) == 2
        assert cleanup_events[1]["remaining_active_watches"] == []
        assert cleanup_events[1]["should_keep_watching"] is False
        assert rt._active_watch_items == []
        assert rt.memory.stats()["prefix_epoch"] == 0

        # Verify System 2 cleanup calls were strictly append-only (100% KV-cache prefix hit with preceding fast call!)
        reflect_indices = [i for i, (kind, _) in enumerate(calls) if kind == "reflect"]
        assert len(reflect_indices) == 2
        for ri in reflect_indices:
            prev_fast_msgs = calls[ri - 1][1]
            assert calls[ri][1][: len(prev_fast_msgs)] == prev_fast_msgs

        await rt.aclose()

    asyncio.run(_run())


def test_realtime_dynamic_game_fast_burst_motion_and_interrupt(tmp_path):
    """Simulate a real-time interactive visual target-catching game:
    - Target moves horizontally across live frames while the agent tracks & clicks it in a fast burst,
    - Verifies multi-frame motion grounding (`Motion sequence attached`),
    - Verifies ZERO System 2 interruption mid-burst while clicking moving targets,
    - Verifies final visual verification on win screen + instant user stop cleans watch state.
    """
    target_positions = [(180, 250), (340, 250), (520, 250), (660, 250)]
    hits: list[tuple[int, int]] = []
    calls: list[tuple[str, int]] = []

    class GameWorld:
        def __init__(self):
            self.idx = 0

        def frame(self, seq: int) -> ScreenFrame:
            tx, ty = target_positions[min(self.idx, len(target_positions) - 1)]
            won = len(hits) >= 3
            bg = (16, 80, 42) if won else (15, 23, 42)
            box = [tx - 30, ty - 30, tx + 30, ty + 30] if not won else [250, 200, 550, 300]
            color = (250, 204, 21) if not won else (34, 197, 94)
            return ScreenFrame(jpeg_bytes=_render_scene(800, 500, bg=bg, box=box, box_color=color), width=800, height=500, seq=seq)

    world = GameWorld()

    class GameAgentLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 1.5
            self.fast_n = 0

        async def stream_fast_action(self, messages):
            calls.append(("fast", len(messages)))
            self.fast_n += 1
            if self.fast_n <= 3:
                tx, ty = target_positions[self.fast_n - 1]
                hits.append((tx, ty))
                world.idx = self.fast_n
                yield f"click {tx} {ty}\n"
            else:
                yield 'say "3 个移动目标全部击中，通关！"\ndone "game_won"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append(("reflect", len(messages)))
            return LLMCallResult(
                content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
                elapsed_ms=2.0,
            )

        async def aclose(self):
            return None

    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            agent=AgentConfig(
                dry_run=True,
                reflect_mode="always",
                fast_burst_max_steps=8,
                post_action_settle_ms=0,
            ),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=GameAgentLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="game-fast-burst"),
            frame_provider=world.frame,
        )
        # Pre-seed an active watch to confirm gameplay + stop clears watches properly
        rt._active_watch_items = ["旧的监控"]

        # Push live motion frames during gameplay
        rt.push_live_stream_update(frame=world.frame(1), change_ratio=0.12)
        res = await rt.submit_text("玩这个打靶小游戏，把 3 个移动靶子全点中", wait=True)
        assert res["status"] == "completed"
        assert len(hits) == 3
        # All 3 clicks + win `done` ran back-to-back in Fast mode, followed by ONE slow verification at the end!
        assert [k for k, _ in calls] == ["fast", "fast", "fast", "fast", "reflect"]
        assert rt.memory.stats()["prefix_epoch"] == 0

        # Explicit user stop clears any active watches
        await rt.stop_current(reason="user_stop")
        assert rt._active_watch_items == []
        await rt.aclose()

    asyncio.run(_run())


# === test_task_summary_total_steps.py ===
"""The task summary returned by `submit_text` should match the `task.completed` event fields."""
import asyncio
import io
import itertools
import json

from PIL import Image

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.runtime import _DEEP_OUTPUT, _FAST_OUTPUT, _ONE_DEEP_OUTPUT, _ONE_OUTPUT, SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, ContextConfig, LLMConfig, VADConfig, load_config
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult


def _total_steps_jpeg(w: int = 800, h: int = 500) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (30, 36, 48)).save(buf, format="JPEG", quality=60)
    return buf.getvalue()


class _TotalStepsSayDoneLLM:
    last_usage: dict = {}
    last_ttft_ms = 1.0

    async def stream_fast_action(self, messages):
        yield 'say "ok"\ndone "ok"\n'

    async def reflect_low_thinking(self, messages) -> LLMCallResult:
        return LLMCallResult(
            content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
            elapsed_ms=1.0,
        )

    async def aclose(self):
        return None


def test_task_summary_includes_total_steps(tmp_path):
    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            context=ContextConfig(runs_dir=str(tmp_path)),
            agent=AgentConfig(dry_run=True, auto_capture_screen=False, proactive_screen_watch=False),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=_TotalStepsSayDoneLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="total-steps"),
        )
        rt.update_frame(_total_steps_jpeg(), 800, 500, label="initial")
        res = await rt.submit_text("hi", wait=True)
        await rt.aclose()
        return res

    res = asyncio.run(_run())
    assert res["status"] == "completed"
    assert res["total_steps"] == 1
    assert len(res["steps"]) == 1


class _WorkLeftLLM(_TotalStepsSayDoneLLM):
    """The planner says work is left until `turns` (what the fast model answers, one per step) has run out."""

    def __init__(self, turns):
        self.turns, self.left = iter(turns), True
        self.cfg = LLMConfig(base_url="https://api.example.com/v1")  # public: old images are dropped
        self.steps, self.checks, self.images, self.prompts, self.asked = 0, [], [], [], []
        self.deep = []

    async def stream_fast_action(self, messages):
        self.steps += 1
        self.prompts.append(_prompt_text(messages[-1:]))
        self.images.append(sum(p["type"] == "image_url" for m in messages if isinstance(m["content"], list) for p in m["content"]))
        turn = next(self.turns, None)
        if turn and turn.startswith("wait"):  # the other player's move is animated
            for n in range(4):
                self.rt.push_live_stream_update(frame=ScreenFrame(_fresh_jpeg((self.steps, n * 60, 90)), 800, 500), change_ratio=0.1)
        self.left = turn is not None
        yield turn or 'done "ok"\n'

    def stream_deep_action(self, messages):
        self.deep.append(self.steps + 1)
        return self.stream_fast_action(messages)

    async def reflect_low_thinking(self, messages) -> LLMCallResult:
        self.checks.append(self.steps)
        self.asked.append(_prompt_text(messages[-1:]))
        verdict = {"task_completed": not self.left, "should_continue": self.left, "next_action_plan": "go on" if self.left else ""}
        return LLMCallResult(content=json.dumps(verdict), elapsed_ms=1.0)


def _run_work_left(tmp_path, turns, mode="normal"):
    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            context=ContextConfig(runs_dir=str(tmp_path), prefill_on_rollover=False),
            agent=AgentConfig(dry_run=True, post_action_settle_ms=0, reflect_mode="always", mode=mode),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=(llm := _WorkLeftLLM(turns)),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="left"),
            frame_provider=lambda seq: ScreenFrame(_total_steps_jpeg(), 800, 500, seq=seq),
        )
        llm.rt = rt
        res = await rt.submit_text("끝까지 해", wait=True)
        await rt.aclose()
        return res, llm

    return asyncio.run(_run())


def test_a_long_task_goes_on_while_work_is_left_and_the_planner_keeps_checking_it(tmp_path):
    # A turn-based game: one move, then waiting for the other player
    res, llm = _run_work_left(tmp_path, [f"click {n} 10\n" if n % 2 else "wait 1\n" for n in range(150)])
    assert res["status"] == "completed" and res["total_steps"] == 151
    assert max(b - a for a, b in zip([0, *llm.checks], llm.checks)) <= 36
    assert max(llm.images) <= 45  # over 100 is refused by some models
    assert "Step: 35" in llm.prompts[34] and "Step: 35/" not in llm.prompts[34]  # seeing a limit made the model give up near it


def test_every_game_move_is_chosen_by_the_planner(tmp_path):
    # The fast call always runs at low effort, so a move it picks itself ignores the effort the user chose
    move = ['escalate "my turn: choose the next move"\n', "click 40 40\n", "wait 1\n"]
    res, llm = _run_work_left(tmp_path, ["click 10 10\n"] + move * 20)
    assert res["status"] == "completed"
    assert llm.checks == [*range(2, 62, 3), 62]  # once before each move, then once more when the game is over
    assert all("next_action_plan: go on" in llm.prompts[n] for n in llm.checks[:-1])  # the move it then plays
    assert all("turn-based game or puzzle, only the next move" in asked for asked in llm.asked)
    assert "latest one in the conversation above is current" in llm.asked[0]  # `escalate` takes no screenshot
    for prompt in (*(build_system_prompt(t) for t in ("macos", "windows", "linux", "android")), _FAST_OUTPUT):
        assert "turn-based game or puzzle" in prompt and "`escalate \"my turn" in prompt


def _run_keys(tmp_path, turns, screens, executor=None, tall=32, **agent):
    """`screens(n)`: where the game character stands after the nth screenshot."""
    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            context=ContextConfig(runs_dir=str(tmp_path), prefill_on_rollover=False),
            agent=AgentConfig(dry_run=False, **{"post_action_settle_ms": 0, **agent}),
        )
        shots = itertools.count()

        def screen(seq):
            im = Image.new("RGB", (1280, 720), (30, 36, 48))
            x = screens(next(shots))
            im.paste((230, 200, 40), (x, 632 - tall, x + 32, 632))  # as small as a character gets
            im.save(buf := io.BytesIO(), format="JPEG", quality=65)
            return ScreenFrame(buf.getvalue(), 1280, 720, seq=seq)

        rt = SkyDiveRuntime(cfg, llm=(llm := _WorkLeftLLM(turns)), asr=MockASR(), executor=executor or DryRunExecutor(),
                            history=HistoryStore(tmp_path, session_id="keys"), frame_provider=screen)
        llm.rt = rt
        res = await rt.submit_text("팝콘을 받아줘", wait=True)
        await rt.aclose()
        return res, llm

    return asyncio.run(_run())


def test_the_same_key_again_is_a_loop_only_if_the_screen_stays_the_same(tmp_path):
    def checks(name, turns, screens, **how):
        return _run_keys(tmp_path / name, turns, screens, **how)[1].checks

    moves, still = (lambda n: 40 + n * 30), (lambda n: 40)
    assert checks("moves", ["press right\n"] * 8, moves) == [9]  # only once all is done
    assert checks("still", ["press right\n"] * 4, still) == [2, 4, 5]
    assert checks("held-still", ["press right 20\n"] * 4, still) == [2, 4, 5]
    # There and back again gets nowhere, although every press changes the screen
    assert checks("swing", ["press left\n", "press right\n"] * 2, lambda n: 40 + n % 2 * 300) == [4, 5]
    assert checks("toggle", ["press space\n"] * 4, lambda n: 40 + n % 2 * 300) == [4, 5]
    # Keys that do not get through (the game runs as administrator) are no progress, although the game goes on

    async def refuse(cmd, frame):
        return ActionResult(command=cmd, ok=False, error="Windows UIPI")

    refused = CallbackExecutor(refuse)
    assert _run_keys(tmp_path / "refused", ["press right 20\n"] * 4, moves, refused)[1].checks == [2, 4, 5]
    changing = [f"press right {n}\n" for n in range(20, 50)]
    assert _run_keys(tmp_path / "refused-24", changing, moves, refused)[1].checks == [24, 31]
    # A long page takes the same `scroll` many times, and its end is reached when nothing moves any more
    assert checks("scroll", ["scroll 10 10 0 500\n"] * 8, moves, tall=200) == [9]
    assert checks("scroll-end", ["scroll 10 10 0 500\n"] * 4, still, tall=200) == [2, 4, 5]
    assert checks("scroll-spinner", ["scroll 10 10 0 500\n"] * 4, moves) == [2, 4, 5]  # something small moves beside it
    # A click repeats because it missed, whatever else moves on the screen
    assert checks("click", ["click 10 10\n"] * 4, moves) == [2, 4, 5]
    assert checks("click-key", ["click 10 10\n", "press down\n"] * 2, moves) == [4, 5]


def test_a_real_time_game_takes_several_keys_a_turn_and_is_seldom_interrupted(tmp_path):
    turn = "press right 20\npress space\npress left+space 10\n"
    res, llm = _run_keys(tmp_path / "game", [turn] * 80, lambda n: 40 + n * 13 % 1200)
    assert [a["raw"] for a in res["steps"][0]["actions"]] == turn.splitlines()
    assert llm.checks == [36, 72, 81]  # not every 24 steps, but it never plays on unchecked for ever
    # Ordinary keyboard work is checked as before
    res, llm = _run_keys(tmp_path / "work", ["press down\n"] * 30, lambda n: 40 + n * 13 % 1200)
    assert llm.checks == [24, 31]


def test_held_keys_are_followed_by_the_next_screenshot_without_a_pause(tmp_path):
    def took(name, turn):
        start = time.perf_counter()
        _run_keys(tmp_path / name, [turn], lambda n: 40 + n * 30, post_action_settle_ms=1000)
        return time.perf_counter() - start

    assert took("held", "press right 20\n") < 1
    assert took("tap", "press right\n") >= 1 and took("tap-wait", "press right\nwait 60\n") >= 1


def test_the_prompts_leave_real_time_games_to_the_fast_model():
    for target in ("macos", "windows", "linux", "android"):
        prompt = build_system_prompt(target)
        assert "Real-time games are yours" in prompt and "__KEY_HOLD__" not in prompt
        assert ("press KEY [MS]" in prompt) == (target == "windows")  # the others would only tap
    assert all("real-time game several lines of `press`, `drag` and `wait`" in rule for rule in (_FAST_OUTPUT, _DEEP_OUTPUT))


def test_in_deep_mode_the_planner_picks_every_action_itself(tmp_path):
    turns = [f"click {n * 9} 40\nwait 1\n" for n in range(1, 41)]
    turns[20] = 'escalate "read the log"\n'
    res, llm = _run_work_left(tmp_path, turns, mode="deep")
    assert res["status"] == "completed"
    assert llm.deep == [*range(1, 42)]
    assert llm.checks == [21, 41]  # asked for once, then at the end: no check every few steps
    assert all(p.startswith("[MODE: DEEP_ACTION]") and "Think first" in p and "my turn" not in p for p in llm.prompts)
    assert "next_action_plan: go on" in llm.prompts[21]
    assert not any("Active plan" in p for p in llm.prompts)  # it would repeat a move already made
    for target in ("macos", "windows", "linux", "android"):
        assert "3. `[MODE: DEEP_ACTION]`" in build_system_prompt(target)


def test_a_deep_wait_lasts_although_the_screen_moves(tmp_path):
    # Ending early would only ask the thinking model again. `_WorkLeftLLM` has frames waiting before a "wait" turn.
    took = {}
    for mode in ("normal", "deep"):
        res, _llm = _run_work_left(tmp_path / mode, ["click 10 10\n", "wait 900\n"], mode=mode)
        took[mode] = res["steps"][1]["actions"][0]["elapsed_ms"]
    assert took["normal"] < 700 and took["deep"] >= 880


def test_deep_mode_leaves_guesses_and_screen_watching_to_the_fast_model(tmp_path):
    async def _run():
        cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True, post_action_settle_ms=0, mode="deep"),
                        context=ContextConfig(runs_dir=str(tmp_path), prefill_on_rollover=False))
        frame = ScreenFrame(_total_steps_jpeg(), 800, 500, seq=1)
        rt = SkyDiveRuntime(cfg, llm=(llm := _WorkLeftLLM(["noop\n"] * 2)), asr=MockASR(),
                            history=HistoryStore(tmp_path, session_id="probe"), frame_provider=lambda seq: frame)
        await rt._run_goal("오목", source="voice_partial", early_partial=True)
        await rt._run_goal("", source="screen_watch", proactive_watch=True, watch_frame=frame)
        await rt.aclose()
        return llm

    llm = asyncio.run(_run())
    assert llm.steps == 2 and not llm.deep
    assert all(p.startswith("[MODE: FAST_ACTION]") for p in llm.prompts)


def test_the_shipped_config_sets_no_step_limit():
    assert load_config(Path(__file__).parents[1] / "config.toml").agent.max_steps_per_task == AgentConfig().max_steps_per_task == float("inf")


def test_a_task_ends_when_the_model_only_talks_although_the_planner_says_go_on(tmp_path):
    res, _llm = _run_work_left(tmp_path, ["click 10 10\n"] + ['say "어디를 누를까요?"\ndone "asked"\n'] * 50)
    assert res["status"] == "paused" and res["total_steps"] <= 5


def test_thoughts_are_shown_for_a_request_but_not_for_guesses_and_screen_changes(tmp_path):
    class ThinkingLLM:
        last_usage, last_ttft_ms, on_thought = {}, 2.0, None

        async def stream_fast_action(self, messages):
            if self.on_thought:
                await self.on_thought("Reading the menu")
            yield 'say "hi"\ndone "ok"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
                                 reasoning_content="The menu is open.")

        async def aclose(self):
            return None

    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(
        dry_run=True, reflect_mode="always", early_action_on_partial=True, proactive_screen_watch=True, show_thoughts=True))
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=ThinkingLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="thoughts"))
    thoughts: list[str] = []
    rt.on_event(lambda ev: thoughts.append(ev.data["text"]) if ev.type == "thought" else None)
    frame = ScreenFrame(jpeg_bytes=_jpeg(), width=800, height=500, seq=1)

    async def run():
        await rt.submit_partial_speech("open the me", wait=True)
        await rt.submit_screen_watch(frame, change_ratio=0.3, wait=True)
        assert thoughts == []
        await rt.submit_text("open the menu", wait=True)
        cfg.agent.show_thoughts = False
        await rt.submit_text("open it again", wait=True)

    asyncio.run(run())
    assert thoughts == ["Reading the menu", "The menu is open."]


def test_a_model_that_hides_its_thoughts_still_shows_why_it_stopped_and_what_comes_next(tmp_path):
    class SilentLLM:
        last_usage, last_ttft_ms, on_thought, plans = {}, 2.0, None, 0

        async def stream_fast_action(self, messages):
            yield 'done "ok"\n' if self.plans else 'escalate "The list stays closed"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            self.plans += 1
            more = self.plans == 1
            return LLMCallResult(content=json.dumps({"task_completed": not more, "should_continue": more,
                                                     "next_action_plan": "Use the keyboard" if more else "Nothing is left"}))

        async def aclose(self):
            return None

    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True, reflect_mode="always", show_thoughts=True))
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=SilentLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="silent"))
    thoughts: list[str] = []
    rt.on_event(lambda ev: thoughts.append(ev.data["text"]) if ev.type == "thought" else None)
    asyncio.run(rt.submit_text("open the list", wait=True))
    assert thoughts == ["The list stays closed", "Use the keyboard"]


# Replies in the format of the other mode. In the trial with real games one of these ended a task, and the rest cost a round each


def _run_mixed_up(tmp_path, turns, verdicts):
    """`turns`: what the acting model answers, call after call. `verdicts`: the planner, in the same way."""
    ran, seen = [], []

    class LLM(_TotalStepsSayDoneLLM):
        cfg = LLMConfig()

        async def stream_fast_action(self, messages):
            seen.append(("act", messages))
            for piece in turns.pop(0):
                yield piece

        async def reflect_low_thinking(self, messages):
            seen.append(("plan", messages))
            return LLMCallResult(content=verdicts.pop(0), elapsed_ms=1.0)

    async def execute(cmd, frame):
        ran.append(cmd.raw)
        return ActionResult(command=cmd)

    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"), context=ContextConfig(runs_dir=str(tmp_path), prefill_on_rollover=False),
            agent=AgentConfig(dry_run=True, post_action_settle_ms=0, reflect_mode="always", fast_burst_max_steps=1),
        )
        rt = SkyDiveRuntime(cfg, llm=LLM(), asr=MockASR(), executor=CallbackExecutor(execute), history=HistoryStore(tmp_path, session_id="m"),
                            frame_provider=lambda seq: ScreenFrame(_total_steps_jpeg(), 800, 500, seq=seq))
        res = await rt.submit_text("야추 해", wait=True)
        await rt.aclose()
        return res, [t.text for t in rt.memory._turns if t.role == "assistant"]

    res, replies = asyncio.run(_run())
    return res, ran, replies, seen


_OVER = json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""})


def test_the_acting_model_answers_as_the_planner(tmp_path):
    plan = json.dumps({"task_completed": False, "should_continue": True, "next_action_plan": "press space\nclick 10 20\nclick 30 40"})
    res, ran, replies, _ = _run_mixed_up(tmp_path, [[plan[:9], plan[9:]]], [_OVER])
    assert res["status"] == "completed" and ran == ["press space"]  # one action, then it has to look
    assert replies[0] == "press space"  # and never sees that it has answered like this

    # Words for the user, or for the one who acts, are no commands, whatever single lines of them look like
    prose = '{"task_completed": false, "should_continue": true, "next_action_plan": "Type your answer in the box\n2. type \\"Athens\\"\nthen go on"}'
    res, ran, replies, seen = _run_mixed_up(tmp_path / "b", [[prose], ["click 10 ", "20\n"]], [_OVER])
    assert res["status"] == "completed" and ran == ["click 10 20"] and replies[0] == "click 10 20"
    assert "was not a command" in seen[1][1][-1]["content"] and seen[1][1][-2]["content"] == prose

    res, ran, replies, seen = _run_mixed_up(tmp_path / "c", [["I cannot click."], ["No tools."]], [_OVER])
    assert ran == [] and [who for who, _ in seen] == ["act", "act", "plan"] and "tools" not in str(replies)  # asked once more, not for ever

    res, ran, _, _ = _run_mixed_up(tmp_path / "d", [['{"verb": "click", "x": 5, "y": 6}\n']], [_OVER])
    assert len(ran) == 1  # a command may be JSON too


def test_the_planner_answers_as_the_one_who_acts(tmp_path):
    res, ran, replies, seen = _run_mixed_up(tmp_path, [["click 1 2\n"], ["click 473 664\n"]], ["click 473 664\nwait 1200", _OVER])
    assert res["status"] == "completed" and ran == ["click 1 2", "click 473 664"]
    assert json.loads(replies[1]) == {"task_completed": False, "should_continue": True, "next_action_plan": "click 473 664\nwait 1200"}
    assert "click 473 664" in str(seen[2][1][-1]["content"])  # it is the plan now

    res, _, replies, seen = _run_mixed_up(tmp_path / "b", [["click 1 2\n"]], ["The game is over.", _OVER])
    assert res["status"] == "completed" and "The game is over." not in replies and "was not JSON" in seen[2][1][-1]["content"]

    res, _, _, seen = _run_mixed_up(tmp_path / "c", [["click 1 2\n"]], ["The game is over.", "Really."])
    assert res["status"] == "paused" and len(seen) == 3


def test_a_planners_json_may_be_a_little_off():
    from skydive_agent.agent.reflector import parse_reflection_json

    several = parse_reflection_json('{"task_completed": false, "should_continue": true, "next_action_plan": "click 1 2\nwait 5"}')
    assert several.next_action_plan == "click 1 2\nwait 5"
    listed = parse_reflection_json('{"task_completed": false, "next_action_plan": ["click 1 2", "wait 5"]}')
    assert listed.should_continue and listed.next_action_plan == "click 1 2\nwait 5"
    assert parse_reflection_json('{"task_completed": true, "should_continue": false, "next_action_plan": null}').task_completed
    for wrong in ("sorry", '{"answer": 1}', "[1]"):
        with pytest.raises(ValueError):
            parse_reflection_json(wrong)


@pytest.mark.parametrize("size", [1, 7, 1000])
def test_a_text_that_runs_over_several_lines_is_kept_whole(size):
    """A helper's report came as `say "Heading` and then a line for each hotel: only the heading arrived."""
    from skydive_agent.actions.parser import LineActionParser

    def read(reply):
        parser = LineActionParser()
        found = [c for i in range(0, len(reply), size) for c in parser.feed(reply[i:i + size])]
        return [(c.verb, c.args.get("text", "")) for c in [*found, *parser.flush()] if "\n" not in c.raw]

    assert read('say "Hotels\n\n- Plaka: 9.1\n- "Hermes", 8.9"\ndone "ok"') == [("say", 'Hotels\n\n- Plaka: 9.1\n- "Hermes", 8.9'), ("done", "ok")]
    assert read('click 1 2\ntype “첫 줄\n둘째 줄”\npress enter\n') == [("click", ""), ("type", "첫 줄\n둘째 줄"), ("press", "")]
    assert read('type "\nHi\n"') == [("type", "\nHi\n")]
    assert read('remember skill "Trip: first\nthen"') == [("remember", "Trip: first\nthen")]
    # As before: whole lines at once, and a forgotten quote swallows nothing
    assert read("say \"It's a 5\" pipe\"\nsay 'x'\nclick 1 2") == [("say", "It's a 5\" pipe"), ("say", "x"), ("click", "")]
    assert read('say "Hello\nclick 1 2\ndone "ok"') == [("say", "Hello"), ("click", ""), ("done", "ok")]
    assert read('say "Hello\nworld') == [("say", "Hello\nworld")]
    assert read('type 5" monitor\npress enter') == [("type", '5" monitor'), ("press", "")]
    assert read('say "Screens\n- the 5" one\n- the 7" one"\ndone "ok"') == [("say", 'Screens\n- the 5" one\n- the 7" one'), ("done", "ok")]
    assert read('label 10 20 "two\nlines" ttl=0\ndone "ok"') == [("label", "two\nlines"), ("done", "ok")]


def test_mixed_up_replies_cost_nothing_that_was_right_in_them(tmp_path):
    prose = '{"task_completed": false, "should_continue": true, "next_action_plan": "Click the Play button"}'
    res, ran, _, seen = _run_mixed_up(tmp_path, [[prose + "\nclick 500 300"]], [_OVER])  # the command follows it
    assert res["status"] == "completed" and ran == ["click 500 300"] and len(seen) == 2

    for n, over in enumerate(("done", "`done`.", _OVER)):  # it is over, so it must not be told that nothing has been done
        res, ran, _, seen = _run_mixed_up(tmp_path / str(n), [["click 1 2\n"], [over]], [prose, _OVER])
        assert res["status"] == "completed" and ran in (["click 1 2"], ["click 1 2", 'done "ok"']) and [who for who, _ in seen] == ["act", "plan", "act", "plan"]

    # The planner says in the other format that it is over: the result is not told twice
    for n, reply in enumerate(('done "ok"', 'say "It is on"\ndone "ok"')):
        res, ran, replies, seen = _run_mixed_up(tmp_path / f"p{n}", [['click 1 2\nsay "It is on"\ndone "ok"']], [reply])
        assert res["status"] == "completed" and ran.count('say "It is on"') == 1 and len(seen) == 2
        assert json.loads(replies[-1])["task_completed"]
    # What a planner has to say at the end is said in full
    for n, reply in enumerate((json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": 'say "Hotels:\n- A\n- B"\nSay no more.'}),
                               'say "Hotels:"\nsay "A and B"\ndone "ok"')):
        res, ran, _, seen = _run_mixed_up(tmp_path / f"say{n}", [["click 1 2\n"]], [reply])
        assert res["status"] == "completed" and len(seen) == 2
        assert ran[1:] == (['say "Hotels:\\n- A\\n- B"'] if n == 0 else ['say "Hotels:"', 'say "A and B"'])
    res, ran, _, _ = _run_mixed_up(tmp_path / "again", [["click 1 2\n"], ["click 3 4\n"]], ["It needs a move.", "click 3 4", _OVER])
    assert res["status"] == "completed" and ran == ["click 1 2", "click 3 4"]


def test_commands_written_as_json_run_while_they_stream(tmp_path):
    from skydive_agent.agent import runtime

    began, fed = [], runtime.LineActionParser.feed
    pieces = [json.dumps({"verb": "click", "x": n, "y": 1}) + "\n" for n in range(3)]

    class Parser(runtime.LineActionParser):
        def feed(self, chunk):
            began.append(chunk)
            return fed(self, chunk)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runtime, "LineActionParser", Parser)
        res, ran, _, _ = _run_mixed_up(tmp_path, [pieces], [_OVER])
    assert len(ran) == 3 and began[:3] == pieces


import httpx

from skydive_agent.llm.client import CUT_OFF_ERROR, UnifiedDualModeLLM


def _run_with_a_limit(tmp_path, replies, *, screen_watch=False, **agent):
    """`replies`: what the server sends, and why it ends there, call after call and then the last one for ever. Returns
    the result, what was carried out, what the server was sent, and the errors that the user sees."""
    ran, sent, errors = [], [], []

    def server(request):
        if not request.content:
            return httpx.Response(404)
        sent.append(body := json.loads(request.content))
        text, end = replies[min(len(sent), len(replies)) - 1]
        if not body["stream"]:
            return httpx.Response(200, json={"choices": [{"message": {"content": text, "reasoning_content": "Hm."}, "finish_reason": end}]})
        events = [{"choices": [{"delta": {"content": text[i:i + 9]}, "finish_reason": None}]} for i in range(0, len(text), 9)]
        events += [{"choices": [{"delta": {}, "finish_reason": end}]}, {"choices": [], "usage": {"prompt_tokens": 5}}]
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n")

    async def execute(cmd, frame):
        await asyncio.sleep(0.01)  # the reply is there long before its commands are carried out
        ran.append(cmd.raw)
        return ActionResult(command=cmd)

    async def _run():
        cfg = AppConfig(vad=VADConfig(backend="energy"), context=ContextConfig(runs_dir=str(tmp_path), prefill_on_rollover=False),
                        llm=LLMConfig(dialect="openai", base_url="https://api.example.com/v1", model="m"),
                        agent=AgentConfig(**{"dry_run": True, "post_action_settle_ms": 0, **agent}))
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            rt = SkyDiveRuntime(cfg, llm=UnifiedDualModeLLM(cfg.llm, http_client=http), asr=MockASR(), executor=CallbackExecutor(execute),
                                history=HistoryStore(tmp_path, session_id="cut"),
                                frame_provider=lambda seq: ScreenFrame(_total_steps_jpeg(), 800, 500, seq=seq))
            rt.on_event(lambda ev: errors.append(ev.data["message"]) if ev.type == "error" else None)
            if screen_watch:
                res = await rt.submit_screen_watch(ScreenFrame(_total_steps_jpeg(), 800, 500, seq=1), change_ratio=0.3, wait=True)
            else:
                res = await rt.submit_text("write it", wait=True)
            await rt.aclose()
        return res

    return asyncio.run(_run()), ran, sent, errors


def _said_by_the_model(body):
    return [m["content"] for m in body["messages"] if m["role"] == "assistant"]


def test_half_a_command_is_not_carried_out(tmp_path):
    res, ran, sent, _ = _run_with_a_limit(tmp_path, [
        ('click 10 10\nclick 20 20\ntype "half a sen', "length"), ('type "half a sentence"\ndone "ok"', "stop"), (_OVER, "stop")])
    assert res["status"] == "completed"
    assert ran == ["click 10 10", "click 20 20", 'type "half a sentence"', 'done "ok"']
    assert _said_by_the_model(sent[1])[-1] == (
        "click 10 10\nclick 20 20\n# Your reply was too long and was cut off here. `type \"half a sen...` was NOT carried out. "
        "Go on from here, and divide a long text among several commands.")


@pytest.mark.parametrize("half", ['say "Hotels:\n- Plaka: 9.1\n- Her', '{"verb": "say", "text": "Hot', "", "click 30 3"],
                         ids=["over several lines", "json", "nothing", "a shorter number"])
def test_the_rest_of_a_cut_off_reply_comes_next(tmp_path, half):
    """Without it, a task of which only the beginning was said or drawn counted as done."""
    res, ran, sent, _ = _run_with_a_limit(tmp_path, [
        ('pen 1 1 9 9\nsay "one"\n' + half, "length"), ('say "two"\ndone "ok"', "stop")])
    assert res["status"] == "completed" and ran == ["pen 1 1 9 9", 'say "one"', 'say "two"', 'done "ok"'] and len(sent) == 2
    assert _said_by_the_model(sent[1])[-1].startswith('pen 1 1 9 9\nsay "one"\n# Your reply was too long')


def test_a_model_that_repeats_itself_until_it_is_cut_off_is_not_asked_for_ever(tmp_path):
    res, ran, sent, _ = _run_with_a_limit(tmp_path, [('say "hi"\n' * 9 + "say", "length")])
    assert res["status"] == "completed" and len(sent) == 2 and set(ran) == {'say "hi"'}


@pytest.mark.parametrize("reply", [
    'type "a very long text',
    "",  # it has only thought
    '{"task_completed": false, "next_action_plan": "Now:\nclick 1 2\nclick 3 4\nclick 5',
    '```json\n{"task_completed": true, "should_continue": false, "next_action_plan": ""}\n```\nclick 1',
], ids=["one command", "nothing", "half a plan", "after a plan"])
def test_a_reply_without_one_whole_command_is_asked_for_once_more(tmp_path, reply):
    res, ran, sent, errors = _run_with_a_limit(tmp_path, [(reply, "length"), ('say "short"\ndone "ok"', "stop")])
    assert res["status"] == "completed" and ran == ['say "short"', 'done "ok"'] and not errors
    assert "much shorter" in sent[1]["messages"][-1]["content"] and sent[1]["messages"][-2] == {"role": "assistant", "content": f"{reply[:200]}..."}

    res, ran, sent, errors = _run_with_a_limit(tmp_path / "b", [(reply, "length")])
    assert res["status"] == "error" and ran == [] and len(sent) == 2 and errors == [CUT_OFF_ERROR] and len(CUT_OFF_ERROR) < 160  # the app shows 180


def test_a_deep_thinker_without_room_for_its_answer_is_asked_again_with_hardly_any_thinking(tmp_path):
    _, ran, sent, _ = _run_with_a_limit(tmp_path, [("", "length"), ('say "short"\ndone "ok"', "stop")], mode="deep")
    assert ran == ['say "short"', 'done "ok"']
    assert [body["reasoning_effort"] for body in sent] == ["low", "none"]


def test_a_cut_off_reaction_to_the_screen_troubles_nobody(tmp_path):
    for n, (reply, said) in enumerate({'say "half a sen': [], 'say "Done loading"\nsay "half': ['say "Done loading"']}.items()):
        res, ran, sent, errors = _run_with_a_limit(tmp_path / str(n), [(reply, "length")], screen_watch=True)
        assert res["status"] == ("completed" if said else "noop") and ran == said and len(sent) == 1 and not errors


def test_the_planner_is_never_followed_halfway(tmp_path):
    half = '{"task_completed": false, "should_continue": true, "next_action_plan": "click 5 5\nclick 9'
    res, ran, sent, errors = _run_with_a_limit(
        tmp_path, [('click 1 2\ndone "ok"', "stop"), (half, "length"), (_OVER, "stop")])
    assert res["status"] == "completed" and ran == ["click 1 2", 'done "ok"'] and len(sent) == 3
    assert _said_by_the_model(sent[2]) == ['click 1 2\ndone "ok"'] and "so its end was cut off" in sent[2]["messages"][-1]["content"]

    res, ran, sent, errors = _run_with_a_limit(tmp_path / "b", [('click 1 2\ndone "ok"', "stop"), (half, "length")])
    assert res["status"] == "error" and errors == [CUT_OFF_ERROR] and len(sent) == 3 and ran == ["click 1 2", 'done "ok"']


@pytest.mark.parametrize(("before", "line", "steers"), [
    (["press w 900"], "click 5 5", True),
    (["press w 900", "click 5 5"], "drag 1 1 9 9", True),
    (["press w 900", "press pagedown"], "click 5 5", False),  # the page has moved since
    (["press right 600"], "click 5 5", False),  # a slide show, a list, a text
    (["press space 600"], "click 5 5", False),
    (["press space 600"], "drag 1 1 9 9", True),
    (["press w"], "click 5 5", False),
    ([], "press right 400", True),
    (["press w 900", "type \"a\""], "click 5 5", False),
    (["click 5 5"], "press w 400", True),
    (["click 5 5"], "press backspace 900", False),  # a text, and the click may have brought up a dialog
    (["click 5 5"], "press delete 600", False),
    (["press f5 300"], "click 5 5", False),
    (["press alt 400"], "click 5 5", False),
])
def test_who_holds_a_key_steers_something(before, line, steers):
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.agent.runtime import _steers

    assert _steers([parse_action_line(b) for b in before], parse_action_line(line)) is steers
