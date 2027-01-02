"""Claude through the PC's own Claude Code, against a stand-in for the `claude` program."""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import socket
import subprocess
import sys
import threading
import tempfile
import time
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from types import ModuleType

import httpx
import pytest
from starlette.testclient import TestClient

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, LLMConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.context.saved_notes import HEADER
from skydive_agent.llm import claude_code
from skydive_agent.llm.client import CUT_OFF, UnifiedDualModeLLM
from skydive_agent.llm.providers import check_connection, list_models

ROOT = Path(__file__).resolve().parents[1]

# Does what the last text of the message says. Its events are the ones that Claude Code 2.1.317 printed.
FAKE_CLI = r'''
import json, os, sys, time
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
line = sys.stdin.readline()
if not line:
    sys.exit()
if "request" in json.loads(line):
    models = [{"value": "default", "resolvedModel": "claude-opus-5-5"}, {"value": "opus", "resolvedModel": "claude-opus-5-5"},
              {"value": "claude-opus-4-8"}]
    if os.environ.get("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"):
        models.pop()
    print(json.dumps({"type": "control_response", "response": {"subtype": "success", "response": {"models": models}}}), flush=True)
    sys.exit()
content = json.loads(line)["message"]["content"]
ask = [block["text"] for block in content if block["type"] == "text"][-1]
def out(**item):
    print(json.dumps(item), flush=True)
def stream(**event):
    out(type="stream_event", event=event)
def say(text):
    stream(type="message_start", message={"usage": {"input_tokens": 2, "cache_read_input_tokens": 7}})
    stream(type="content_block_delta", index=0, delta={"type": "thinking_delta", "thinking": "hm"})
    stream(type="content_block_delta", index=0, delta={"type": "text_delta", "text": text})
def result(text, **more):
    out(**{"type": "result", "is_error": False, "result": text, "stop_reason": "end_turn", "usage": {"input_tokens": 2}, **more})
out(type="system", subtype="init")
if ask == "report":
    env = [k for k in os.environ if k.upper().startswith(("ANTHROPIC", "CLAUDE"))]
    result(json.dumps({"args": args, "env": env, "system": open(args["--system-prompt-file"], encoding="utf-8").read(), "content": content}))
elif ask == "too old":
    result("API Error: 400 Claude Code 2.1.112 does not support this model; version 2.1.290 or newer is required.", is_error=True)
elif ask == "signed out":
    result("Not logged in \u00b7 Please run /login", is_error=True)
elif ask == "retry unheard":
    stream(type="message_start", message={})
    out(type="system", subtype="api_retry")
    say("click 5 5\n")
    result("click 5 5\n")
elif ask.startswith("cut"):  # as 2.1.358 does: the model goes on where it was cut off, and `result` is only the rest
    say("" if ask == "cut while thinking" else 'click 5 5\ntype "ha')
    stream(type="message_delta", delta={"stop_reason": "max_tokens"}, usage={"output_tokens": 9})
    if ask != "cut while thinking":
        time.sleep(20)
    say('click 7 7\n')
    stream(type="message_delta", delta={"stop_reason": "end_turn"}, usage={"output_tokens": 9})
    result('click 7 7\n')
elif ask == "silent":
    time.sleep(60)
elif ask.startswith("stuck once "):  # it starts to answer, and then nothing more comes
    first = not os.path.exists(ask[11:])
    open(ask[11:], "w").close()
    if first and ask.endswith("planning"):
        say("half")
    if first and ask.endswith("thinking"):
        say("")
    if first:
        time.sleep(60)
    say("click 5 5\n")
    time.sleep(1.5)  # the second time it may take longer
    result("click 5 5\n")
else:
    time.sleep(3 if ask == "slow" else 0)
    say("click 5 5\n")
    if ask == "retry":
        out(type="system", subtype="api_retry")
        say("click 5 5\n")
    elif ask == "error":
        result("API Error: overloaded", is_error=True)
    elif ask == "hang":
        time.sleep(60)
    if ask != "stop":
        result("click 5 5\n")
'''


@pytest.fixture
def started(tmp_path, monkeypatch):
    """Every process that was started, in order."""
    script = tmp_path / "claude.py"
    script.write_text(FAKE_CLI, encoding="utf-8")
    monkeypatch.setattr(claude_code.shutil, "which", lambda *_a, **_k: sys.executable)
    monkeypatch.setattr(claude_code, "_FLAGS", (str(script),))
    procs, start = [], asyncio.create_subprocess_exec

    async def record(*args, **kwargs):
        procs.append(await start(*args, **kwargs))
        return procs[-1]

    monkeypatch.setattr(claude_code.asyncio, "create_subprocess_exec", record)
    return procs


def _llm(**cfg):
    return UnifiedDualModeLLM(LLMConfig(**{"dialect": "openai", "base_url": "claude-code://local", "model": "sonnet", **cfg}))


def _ask(text, *history, system="SYSTEM"):
    return [{"role": "system", "content": system}, *history, {"role": "user", "content": text}]


async def _act(llm, messages, heard=None):
    heard = [] if heard is None else heard
    async with aclosing(llm.stream_fast_action(messages)) as parts:
        async for part in parts:
            heard.append(part)
    return heard


def test_the_deepest_effort_reaches_claude_code(started):
    async def run():
        llm = _llm(reflect_reasoning_effort="max")
        report = json.loads((await llm.reflect_low_thinking(_ask("report"))).content)
        await llm.aclose()
        return report["args"]["--effort"]

    assert asyncio.run(run()) == "max"


def test_a_live_switch_to_claude_code_streams_actions_and_returns_plans(started, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-would-be-billed")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.example")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "where-the-login-is")

    async def run():
        llm = _llm(base_url="https://api.anthropic.com/v1", api_key_value="sk-secret", instructions="Be brief.")
        llm.cfg.base_url = "claude-code://local"  # what saving another profile does
        assert await llm.detect_max_model_len() is None and not started  # every first task waits for this
        assert await _act(llm, _ask("go")) == ["click 5 5\n"]
        assert llm.last_usage["prompt_tokens"] == 9 and llm.last_ttft_ms
        report = json.loads((await llm.reflect_low_thinking(_ask("report"))).content)
        await llm.aclose()
        return report

    report = asyncio.run(run())
    assert report["args"]["--model"] == "sonnet" and report["args"]["--effort"] == "low"
    assert report["system"].startswith("SYSTEM") and "Be brief." in report["system"]
    assert sorted(report["env"]) == ["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "CLAUDE_CONFIG_DIR"]
    assert "sk-" not in json.dumps(report)


def test_saved_notes_are_handed_over_without_writing_them_to_a_file(started):
    async def run():
        llm = _llm()
        answer = await llm.reflect_low_thinking(_ask("report", system=f"SYSTEM{HEADER}- M1 The PIN is 4821"))
        await llm.aclose()
        return json.loads(answer.content)

    report = asyncio.run(run())
    assert report["system"] == "SYSTEM"
    assert "The PIN is 4821\n" in report["content"][0]["text"], "the next text must not stick to the PIN"
    assert "4821" not in json.dumps(report["args"])


def test_it_is_told_that_it_needs_no_tools_and_which_format_counts(started):
    async def run():
        llm = _llm()
        answer = await llm.reflect_low_thinking(_ask("report", system="SYSTEM [MODE: FAST_ACTION]"))
        await llm.aclose()
        return json.loads(answer.content)

    system = asyncio.run(run())["system"]
    assert system.startswith("SYSTEM") and "You have no tools here and need none" in system and "<your_earlier_reply>" in system


@pytest.mark.parametrize("ask", ["retry", "error", "stop"])
def test_a_broken_reply_raises_and_never_repeats_an_action(started, ask):
    heard = []

    async def run():
        llm = _llm()
        with pytest.raises(httpx.RemoteProtocolError):
            await _act(llm, _ask(ask), heard)
        await llm.aclose()

    asyncio.run(run())
    assert heard == ["click 5 5\n"]


def test_a_retry_before_any_text_is_not_an_error(started):
    async def run():
        llm = _llm()
        heard = await _act(llm, _ask("retry unheard"))
        await llm.aclose()
        return heard

    assert asyncio.run(run()) == ["click 5 5\n"]


def test_a_reply_that_is_too_long_ends_where_it_was_cut_off(started):
    async def run():
        llm = _llm()
        heard = await _act(llm, _ask("cut"))
        assert heard == ['click 5 5\ntype "ha', ""] and heard[-1] is CUT_OFF
        plan = await llm.reflect_low_thinking(_ask("cut"))
        assert plan.content == "click 5 5" and not plan.cut_off  # what the fake says when it is asked again
        async with asyncio.timeout(3):  # nobody wants the rest, which would be paid for
            while sum(p.returncode is None for p in started) > 1:  # the one that waits for the next request
                await asyncio.sleep(0.05)
        # It has only thought, so nothing is lost if Claude Code asks again by itself
        assert await _act(llm, _ask("cut while thinking")) == ["click 7 7\n"]
        assert (await llm.reflect_low_thinking(_ask("cut while thinking"))).content == "click 7 7"
        await llm.aclose()

    asyncio.run(run())


def test_what_is_wrong_with_the_setup_reaches_the_user(started, monkeypatch):
    async def run():
        llm = _llm()
        for call in (_act(llm, _ask("signed out")), llm.reflect_low_thinking(_ask("signed out"))):
            with pytest.raises(RuntimeError, match="Not logged in .* run `claude auth login`"):
                await call
        llm.cfg.model = "--dangerously-skip-permissions"
        with pytest.raises(RuntimeError, match="Not a model name"):
            await _act(llm, _ask("go"))
        await llm.aclose()
        monkeypatch.setattr(claude_code.shutil, "which", lambda *_a, **_k: None)
        return await list_models(llm.cfg), await check_connection(LLMConfig(base_url="claude-code://local", model="sonnet"))

    models, check = asyncio.run(run())
    for result in (models, check):
        assert not result["ok"] and "not installed" in result["error"]


def test_an_unwanted_or_overdue_reply_ends_its_process(started, monkeypatch, tmp_path):
    async def run():
        llm = _llm()
        async with aclosing(llm.stream_fast_action(_ask("hang"))) as parts:
            assert await anext(parts) == "click 5 5\n"
        await asyncio.wait_for(started[0].wait(), 5)

        waiting = asyncio.create_task(_act(llm, _ask("silent")))
        await asyncio.sleep(1.0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

        llm.cfg.timeout_s = 1.0
        with pytest.raises(httpx.ReadTimeout):
            await _act(llm, _ask("silent"))
        t0 = time.perf_counter()
        await llm.aclose()
        assert time.perf_counter() - t0 < 5

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    asyncio.run(run())
    assert all(p.returncode is not None for p in started)
    assert not list(tmp_path.glob("miniskydive-claude-*"))  # a running process would keep its folder


def test_a_request_that_gets_stuck_is_asked_once_more(started, monkeypatch, tmp_path, capfd):
    monkeypatch.setattr(claude_code, "_STUCK_S", 1.0)

    async def run():
        llm = _llm()
        for when in ("acting", "thinking"):  # before it says anything, or after it has begun to think
            assert "".join(await _act(llm, _ask(f"stuck once {tmp_path / when}"))) == "click 5 5\n"
        assert (await llm.reflect_low_thinking(_ask(f"stuck once {tmp_path / 'planning'}"))).content == "click 5 5"
        assert capfd.readouterr().out.count("so it is asked again") == 3

        llm.cfg.timeout_s = 2.0
        heard: list[str] = []
        with pytest.raises(httpx.ReadTimeout):
            await _act(llm, _ask("hang"), heard)
        assert heard == ["click 5 5\n"]  # once it has said something, its actions would run twice
        assert "asked again" not in capfd.readouterr().out
        await llm.aclose()

    asyncio.run(run())
    assert all(p.returncode is not None for p in started)


def test_a_request_that_never_begins_is_asked_once_more_sooner(started, monkeypatch, tmp_path):
    monkeypatch.setattr(claude_code, "_BEGINS_S", 3.0)

    async def run():
        llm, t0 = _llm(), time.perf_counter()
        assert "".join(await _act(llm, _ask(f"stuck once {tmp_path / 'acting'}"))) == "click 5 5\n"
        assert time.perf_counter() - t0 < 10 < claude_code._STUCK_S
        slow = asyncio.create_task(_act(llm, _ask(f"stuck once {tmp_path / 'thinking'}")))
        await asyncio.sleep(5.0)
        assert not slow.done()  # it has begun, so it may think for longer
        slow.cancel()
        await asyncio.gather(slow, return_exceptions=True)
        await llm.aclose()

    asyncio.run(run())


def test_where_every_request_begins_late_only_the_first_one_is_sent_twice(started, monkeypatch, capfd):
    """Such as on a slow line, where the pictures alone take so long to send."""
    monkeypatch.setattr(claude_code, "_BEGINS_S", 2.0)

    async def run():
        llm = _llm()
        for again in (1, 0):
            assert "".join(await _act(llm, _ask("slow"))) == "click 5 5\n"
            assert capfd.readouterr().out.count("so it is asked again") == again
        await llm.aclose()

    asyncio.run(run())


def test_the_next_request_finds_a_process_waiting(started, monkeypatch):
    async def run():
        llm = _llm()
        await _act(llm, _ask("go"))
        while len(started) < 2:
            await asyncio.sleep(0.05)
        spare = started[1]
        assert spare.returncode is None
        await _act(llm, _ask("go"))
        await asyncio.wait_for(spare.wait(), 5)  # it answered, and is done

        for system in ("OTHER", "THIRD", "FOURTH"):  # the prompt is fixed when a process starts
            report = (await llm.reflect_low_thinking(_ask("report", system=system))).content
            assert json.loads(report)["system"] == system
        async with asyncio.timeout(10):
            while len(started) < 8 or sum(p.returncode is None for p in started) > claude_code._SPARES:
                await asyncio.sleep(0.05)
        await llm.aclose()

    asyncio.run(run())
    assert all(p.returncode is not None for p in started)


def test_several_wait_for_quick_questions_until_no_more_will_come(started):
    async def run():
        llm, alive = _llm(), lambda: [p for p in started if p.returncode is None]
        await llm.get_ready(_ask("")[:1], spares=3)
        while len(started) < 3:
            await asyncio.sleep(0.05)
        waiting = alive()
        await asyncio.gather(*(_act(llm, _ask("go")) for _ in range(3)))
        await asyncio.gather(*(asyncio.wait_for(p.wait(), 5) for p in waiting))  # each has answered one
        while len(started) < 6:
            await asyncio.sleep(0.05)
        await llm.get_ready(_ask("")[:1], spares=0)
        async with asyncio.timeout(10):
            while alive():
                await asyncio.sleep(0.05)
        assert len(started) == 6
        await llm.aclose()

    asyncio.run(run())


def test_a_process_starts_before_the_first_request(started):
    async def run():
        llm = _llm(reflect_reasoning_effort="high", fast=LLMConfig(
            dialect="openai", base_url="claude-code://local", model="sonnet", reflect_reasoning_effort="low"))
        for _ in range(3):  # with every sentence that the user begins
            await llm.get_ready(_ask("")[:1])
        while not started:
            await asyncio.sleep(0.05)
        await llm.get_ready(_ask("")[:1])
        await asyncio.sleep(0.2)
        assert len(started) == 1
        await _act(llm, _ask("go"))
        await asyncio.wait_for(started[0].wait(), 5)  # it has answered

        while len(started) < 2:
            await asyncio.sleep(0.05)
        started[1].kill()
        await started[1].wait()
        await llm.get_ready(_ask("")[:1])
        while len(started) < 3:  # instead of the dead one
            await asyncio.sleep(0.05)
        await llm.get_ready(_ask("")[:1], deep=True)
        while len(started) < 4:
            await asyncio.sleep(0.05)
        async for _ in llm.stream_deep_action(_ask("go")):
            pass
        await asyncio.wait_for(started[3].wait(), 5)
        await llm.aclose()

        other = _llm(base_url="https://api.example.com/v1")
        await other.get_ready(_ask("")[:1])  # nothing to start, and nobody to ask
        await other.aclose()

    asyncio.run(run())


def test_the_app_has_a_process_waiting_when_the_user_asks(started, tmp_path):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.llm = LLMConfig(dialect="openai", base_url="claude-code://local", model="sonnet")
    rt = SkyDiveRuntime(cfg, asr=MockASR("x"), history=HistoryStore(tmp_path, session_id="t"))

    def until(count):
        deadline = time.monotonic() + 10
        while len(started) < count and time.monotonic() < deadline:
            time.sleep(0.05)
        return len(started)

    with TestClient(create_app(runtime=rt)) as client, client.websocket_connect("/v1/session") as ws:
        ws.send_json({"type": "session.create", "data": {"displays": [], "modes": ["dry-run"], "mode": "dry-run"}})
        assert until(1) == 1
        started[0].kill()  # as when it has waited too long
        while started[0].returncode is None:
            time.sleep(0.05)
        ws.send_json({"type": "input.text.begin", "data": {}})
        assert until(2) == 2
        ws.send_json({"type": "input.text.append", "data": {"text": "go"}})
        assert until(3) == 3  # the next one waiting: the second has the request
        while started[1].returncode is None:
            time.sleep(0.05)
    assert all(p.returncode is not None for p in started)


def test_a_longer_history_starts_with_the_shorter_one():
    """Otherwise every step would pay for the whole conversation again."""
    turns = [{"role": role, "content": [{"type": "text", "text": f"{role} {i}"}]}
             for i in range(3) for role in ("user", "assistant")]
    packed = [json.loads(claude_code._pack(turns[:n]))["message"]["content"] for n in (1, 3, 5)]
    for shorter, longer in zip(packed, packed[1:]):
        assert longer[:len(shorter)] == shorter and len(longer) == len(shorter) + 2
    assert "assistant 0" in packed[1][1]["text"] and packed[1][1]["text"] != "assistant 0"


def test_the_settings_screen_can_try_save_and_leave_it(started, tmp_path):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.llm = LLMConfig(dialect="openai", base_url="https://api.anthropic.com/v1", model="opus", api_key_value="sk-secret")
    rt = SkyDiveRuntime(cfg, asr=MockASR("x"), history=HistoryStore(tmp_path, session_id="t"))
    profile = {"dialect": "openai", "url": "claude-code://local", "model": "sonnet", "effort": "low", "token": ""}
    with TestClient(create_app(runtime=rt), base_url="http://127.0.0.1:8790") as c:
        assert c.post("/v1/config/models", json=profile).json()["models"] == ["claude-opus-4-8", "claude-opus-5-5"]
        assert c.post("/v1/config/test", json=profile).json()["ok"] is True
        assert started and rt.cfg.llm.model == "opus"
        for saved in (profile, {**profile, "url": "https://api.anthropic.com/v1", "model": "opus", "token": "sk-secret"}):
            live = c.post("/v1/config", json={**saved, "fast_llm": saved}).json()
            assert [live[k]["base_url"] for k in ("llm", "fast_llm")] == [saved["url"]] * 2
            assert live["llm"]["has_api_key"] is bool(saved["token"])
    assert all(p.returncode is not None for p in started)


def _termux_bridge():
    spec = importlib.util.spec_from_file_location("termux_bridge", ROOT / "android" / "termux" / "bridge.py")
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    return bridge


@asynccontextmanager
async def _bridge_running(signed_out=None, bits_32=False):
    transport, bridge = claude_code.ClaudeCodeTransport(), _termux_bridge()
    bridge._SIGNED_OUT, bridge._32_BIT = signed_out, bits_32
    async with await bridge.serve(transport, "secret", 0) as server:
        yield server
    await transport.aclose()


async def _bridge_request(server, ask, *, key="secret", stream=True, timeout=20.0, system=""):
    """What the phone's app sends, and what it gets back."""
    body = {"model": "sonnet", "stream": stream, "messages": [{"role": "user", "content": [{"type": "text", "text": ask}]}],
            "system": [{"type": "text", "text": system}]}
    host, port = server.sockets[0].getsockname()
    async with httpx.AsyncClient(timeout=timeout) as app:
        return await app.post(f"http://{host}:{port}/v1/messages", json=body, headers={"x-api-key": key})


@pytest.mark.parametrize(("cpu", "program", "said"), [
    ("aarch64", "echo 9.9.9", "OK"),
    ("aarch64", "echo changed on the way", "offline"),
    ("aarch64", "exit 3", "cannot-start"),
    ("arm", "echo 9.9.9", "offline"),  # not the archive that is known
    ("aarch64", "", "nothing, as the user has cancelled"),
])
def test_the_setup_in_termux_installs_only_the_published_claude_code(tmp_path, cpu, program, said):
    cancelled = not program
    app = socket.create_server(("127.0.0.1", 0))  # stands in for the one in the Android app
    reports = []

    def listen():
        while not (reports and reports[-1].startswith("secret end")) and not (cancelled and len(reports) > 2):
            with app.accept()[0] as report, report.makefile(encoding="utf-8") as text:
                reports.append(text.read().strip())
        app.close()

    listening = threading.Thread(target=listen, daemon=True)
    listening.start()
    bash = "bash"
    if sys.platform == "win32":  # where a plain `bash` may be the one of WSL
        bash = Path(subprocess.check_output(["git", "--exec-path"], text=True).strip()).parents[2] / "bin" / "bash.exe"
    published = "exit 3\n" if program == "exit 3" else "echo 9.9.9\n"
    checksum = hashlib.sha256(published.encode()).hexdigest()
    for name, text in {
        "sent": program and program + "\n", "manifest.json": json.dumps({"platforms": {"linux-arm64": {"checksum": checksum}}}),
        "usr/etc/resolv.conf": "", "usr/etc/hosts": "", "usr/glibc/etc/rpc": "",
        "usr/etc/apt/sources.list": "deb https://down.example stable main", "usr/etc/termux/mirrors/asia/a": "MAIN=https://good.example\n", "usr/bin/x": "",
        "usr/glibc/lib/ld-linux-aarch64.so.1": '#!/bin/sh\nexec sh "$1"\n',
    }.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, newline="\n")
    stand_ins = f'''
        export HOME=$PWD PREFIX=$PWD/usr PATH=/usr/bin:/bin
        chmod +x usr/glibc/lib/*
        dpkg() {{ echo {cpu}; }}
        pkg() {{ grep -q https://good.example "$PREFIX/etc/apt/sources.list"; }}
        pkill() {{ false; }}
        apt-get() {{ :; }}
        python() {{ "{Path(sys.executable).as_posix()}" "$@"; }}
        zstd() {{ cp "$part" "$bin.new"; }}
        sleep() {{ command sleep 0.1; }}
        curl() {{ [ -s sent ] || command sleep 20; case $*:${{@: -1}} in -fsSI*) echo "Content-Length: $(stat -c %s sent)" ;; *:*/stable) echo 9.9.9 ;; *:*/9.9.9/manifest.json) cat manifest.json ;;
            *:*/9.9.9/linux-arm64/claude.zst) tail -c "+$(($(stat -c %s "$part" 2>/dev/null || echo 0) + 1))" sent | head -c 9 >> "$part" ;;
            *) head -c 18679326 /dev/zero > "$part" ;; esac; }}
    '''
    setup = (ROOT / "android" / "termux" / "setup.sh").read_text(encoding="utf-8").partition("# Only the app may open a page")[0]
    setup = setup.replace("@KEY@", "secret").replace("@PORT@", str(app.getsockname()[1]))
    (tmp_path / "setup.sh").write_text(f"{stand_ins}\n{setup}\nend OK\n", newline="\n")
    out = subprocess.run([bash, "setup.sh"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    listening.join(10)
    if cancelled:
        assert out.returncode != 0 and "MiniSkydive: OK" not in out.stdout and not (tmp_path / "usr/bin/claude").exists(), out
        return
    assert reports[-1] == f"secret end {said}", (reports, out)
    assert ("secret size " + str(len(program) + 1) in reports) == (cpu == "aarch64") and ("secret size 18679326" in reports) == (cpu == "arm")
    installed = [(tmp_path / name).exists() for name in (".miniskydive/claude", "usr/bin/claude")]
    assert installed == [said == "OK"] * 2, "a broken one would count as installed the next time"
    kept = (tmp_path / ".miniskydive/9.9.9.part").exists()
    assert kept == (said == "cannot-start"), "only what is sound is worth keeping for another try"


def test_the_bridge_in_termux_answers_only_the_app(started, tmp_path):
    marker = tmp_path / "signed-out"
    async def scenario():
        async with _bridge_running(marker) as server:
            refused = [await _bridge_request(server, "hello", key=key) for key in ("", "secre")]
            assert [r.status_code for r in refused] == [401] * 2 and not started

            reply = await _bridge_request(server, "hello")
            assert reply.headers["content-type"] == "text/event-stream" and '"text": "click 5 5\\n"' in reply.text
            whole = await _bridge_request(server, "hello", stream=False)
            assert whole.json()["content"] == [{"type": "text", "text": "click 5 5\n"}]
            port = server.sockets[0].getsockname()[1]
            async with httpx.AsyncClient() as app:
                models = await app.get(f"http://127.0.0.1:{port}/v1/models?limit=1000", headers={"x-api-key": "secret"})
            assert [m["id"] for m in models.json()["data"]][-1] == "claude-opus-4-8"
            assert not marker.exists()
            assert (await _bridge_request(server, "signed out")).status_code == 401 and marker.exists()

    asyncio.run(scenario())


def test_the_sign_in_page_for_a_tv_keeps_only_an_accepted_token(tmp_path, monkeypatch):
    for name in ("fcntl", "pty", "termios", "pyte", "segno"):  # what only Termux has
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    spec = importlib.util.spec_from_file_location("termux_login", ROOT / "android" / "termux" / "login.py")
    login = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(login)
    asked = []

    class FakeSetupToken:
        def __init__(self):
            self.address = f"https://claude.example/authorize?state=a&try={len(asked)}"

        def token(self, code):
            asked.append(code)
            return "the-token" if code == "right-code#state" else ""

        def close(self):
            pass

    monkeypatch.setattr(login, "SetupToken", FakeSetupToken)
    monkeypatch.setattr(login, "__file__", str(tmp_path / "login.py"))
    login.Page.claude = FakeSetupToken()
    server = login.ThreadingHTTPServer(("127.0.0.1", 0), login.Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}") as phone:
            page = login.Page.path_wanted
            assert phone.get("/").status_code == phone.post("/", data={"code": "right-code#state"}).status_code == 404
            assert "state=a&amp;try=0" in phone.get(page).text
            for wrong in ("wrong-code#state", "right-code#state\nrm -rf ~"):
                assert "did not accept" in phone.post(page, data={"code": wrong}).text
            assert asked == ["wrong-code#state"] and not (tmp_path / "token").exists()
            assert "try=1" in phone.get(page).text
            assert "연결했습니다" in phone.post(page, data={"code": " right-code#state "}, headers={"Accept-Language": "ko-KR"}).text
            assert (tmp_path / "token").read_text() == "the-token" and login.Page.told.is_set()
    finally:
        server.shutdown()
        server.server_close()


def test_a_model_that_needs_a_newer_version_is_final_only_on_32_bit(started):
    async def scenario(bits_32):
        async with _bridge_running(bits_32=bits_32) as server:
            return (await _bridge_request(server, "too old")).status_code

    assert [asyncio.run(scenario(bits_32)) for bits_32 in (False, True)] == [500, 426]


def test_several_helpers_can_ask_the_bridge_at_once(started):
    async def run():
        async with _bridge_running() as server:
            asks = [_bridge_request(server, "report", stream=False, system=f"helper {i % 3}") for i in range(5)]
            replies = [json.loads(r.json()["content"][0]["text"]) for r in await asyncio.gather(*asks)]
            assert [r["system"] for r in replies] == [f"helper {i % 3}" for i in range(5)]  # nobody gets the answer of another
            await asyncio.sleep(0.5)
            assert sum(p.returncode is None for p in started) <= claude_code._SPARES + 1  # a phone has little memory for those that wait

    asyncio.run(run())


@pytest.mark.parametrize("ask", ["retry", "error", "stop"])
def test_the_bridge_in_termux_tells_the_app_that_a_reply_was_cut_short(started, ask):
    async def scenario():
        async with _bridge_running() as server:
            last = (await _bridge_request(server, ask)).text.strip().splitlines()[-1]
            assert json.loads(last.removeprefix("data: "))["error"]["message"]

    asyncio.run(scenario())


@pytest.mark.parametrize("ask", ["silent", "hang"])
def test_the_bridge_in_termux_ends_a_reply_that_the_app_gave_up(started, ask):
    async def scenario():
        async with _bridge_running() as server:
            with pytest.raises(httpx.ReadTimeout):
                await _bridge_request(server, ask, timeout=1.5)
            await asyncio.wait_for(started[0].wait(), 5)

    asyncio.run(scenario())


def test_the_bridge_in_termux_knows_where_the_saved_notes_begin():
    kotlin = (ROOT / "android/app/src/main/java/ai/miniskydive/app/brain/SavedNotes.kt").read_text(encoding="utf-8")
    assert _termux_bridge().HEADER == HEADER and f"const val HEADER = {json.dumps(HEADER)}" in kotlin
