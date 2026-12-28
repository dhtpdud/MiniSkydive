"""Provider presets, model listing, effort, and the connection test against a fake OpenAI-style server."""
from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import AsyncMock

import httpx
import pytest
import websockets
from starlette.testclient import TestClient

from skydive_agent.actions.parser import LineActionParser
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, LLMConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import CUT_OFF, UnifiedDualModeLLM
from skydive_agent.llm.realtime_bridge import RealtimeSessionBridge
from skydive_agent.llm.providers import PRESETS, check_connection, list_models, url_origin
from skydive_agent.llm.realtime_bridge import resolve_realtime_provider


class FakeServer:
    """`refuse` maps a request field to the values it rejects (None = every value), like strict hosts do."""

    def __init__(self, refuse=None, *, reply='{"color": "red"}', images=True, key=""):
        self.refuse, self.reply, self.images, self.key = refuse or {}, reply, images, key
        self.requests: list[tuple[str, str, dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def _send(self, code, body, kind="application/json"):
                data = body.encode()
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorized(self, body):
                auth = self.headers.get("Authorization", "")
                if self.path.startswith("/v1/"):
                    outer.requests.append((self.path, auth, body))
                if outer.key and auth != f"Bearer {outer.key}":
                    self._send(401, json.dumps({"error": {"message": f"bad key {auth}"}}))
                    return False
                return True

            def do_GET(self):
                if not self._authorized({}):
                    return
                if self.path == "/v1/models":
                    return self._send(200, json.dumps({"data": [{"id": "models/b"}, {"id": "a"}]}))
                self._send(404, "{}")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not self._authorized(body):
                    return
                for name, values in outer.refuse.items():
                    if name in body and (values is None or body[name] in values):
                        hint = " Use 'max_completion_tokens' instead." if name == "max_tokens" else ""
                        return self._send(400, json.dumps({"error": {"message": f"Unsupported: '{name}'.{hint}"}}))
                if not outer.images and "image_url" in json.dumps(body):
                    return self._send(400, '{"error": {"message": "this model takes text only"}}')
                if body["stream"]:
                    chunk = json.dumps({"choices": [{"delta": {"content": outer.reply}}]})
                    return self._send(200, f"data: {chunk}\n\ndata: [DONE]\n\n", "text/event-stream")
                self._send(200, json.dumps({"choices": [{"message": {"content": outer.reply}}]}))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_a):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chats(self):
        return [body for path, _auth, body in self.requests if path == "/v1/chat/completions"]


@pytest.fixture(autouse=True)
def _no_env_keys(monkeypatch):
    for var in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "SKYDIVE_API_TOKEN", "SKYDIVE_LLM_API_KEY", "SKYDIVE_DS_LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def _cfg(url, **kw):
    return LLMConfig(**{"dialect": "openai", "base_url": url, "model": "m", **kw})


def test_presets_resolve_to_the_transport_they_name():
    assert len({p.url for p in PRESETS}) == len({p.label for p in PRESETS}) == len(PRESETS)
    for p in PRESETS:
        provider = resolve_realtime_provider(LLMConfig(dialect=p.dialect, base_url=p.url, model=p.model))
        assert provider == (p.dialect if p.url.startswith("wss://") else None)
        # Local servers need no key page; hosted ones always link to theirs.
        assert bool(p.key_url) != p.url.startswith(("http://127.0.0.1", "claude-code://"))


def test_url_origin_groups_schemes_of_one_server_and_separates_ports():
    assert url_origin("wss://API.openai.com/v1/realtime") == url_origin("https://api.openai.com/v1")
    assert url_origin("http://127.0.0.1:11434/v1") != url_origin("http://127.0.0.1:1234/v1")
    assert url_origin("https://api.openai.com") != url_origin("http://api.openai.com")
    assert url_origin("http://[broken") == ""


def test_local_server_without_key_lists_models_and_passes():
    with FakeServer() as srv:
        assert asyncio.run(list_models(_cfg(srv.url))) == {"ok": True, "models": ["a", "b"]}
        result = asyncio.run(check_connection(_cfg(srv.url, reflect_reasoning_effort="high")))
        assert result["ok"] and result["vision"] is True
        assert {auth for _p, auth, _b in srv.requests} == {""}
        action, slow = srv.chats()
        assert action["stream"] and action["reasoning_effort"] == "high"
        assert slow["reasoning_effort"] == "high" and "chat_template_kwargs" not in slow


def test_gemini_fast_path_never_asks_to_turn_reasoning_off():
    gemini = next(p for p in PRESETS if p.label == "Google Gemini")
    llm = UnifiedDualModeLLM(LLMConfig(dialect=gemini.dialect, base_url=gemini.url, model=gemini.model))
    assert llm.build_fast_action_payload([])["reasoning_effort"] == "low"
    asyncio.run(llm.aclose())


class FakeClaude:
    """Rejects what the Claude Messages API rejects. `replies` maps an effort to (stop_reason, text)."""

    def __init__(self, replies=None, *, effort_ok=True):
        self.replies, self.effort_ok, self.bodies, self.waits = replies or {}, effort_ok, [], []

    def __call__(self, request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "claude-b"}, {"id": "claude-a"}]})
        if request.url.path != "/v1/messages":
            return httpx.Response(404, json={})
        body = json.loads(request.content)
        self.bodies.append(body)
        self.waits.append(request.extensions["timeout"]["read"])
        assert request.headers["x-api-key"] == "k" and "authorization" not in request.headers
        assert request.headers["anthropic-version"]
        assert set(body) <= {"model", "max_tokens", "stream", "system", "messages", "output_config", "cache_control",
                             "thinking"}
        titles = body.get("thinking", {}).get("display") == "titles"
        assert titles == ("anthropic-beta" in request.headers)
        for msg in body["messages"]:
            assert msg["role"] in ("user", "assistant") and msg["content"]
            for block in msg["content"]:
                if block["type"] == "image":
                    assert block["source"] == {"type": "base64", "media_type": "image/png", "data": "QUJD"}
                else:
                    assert block["type"] == "text" and block["text"].strip()
        effort = body.get("output_config", {}).get("effort")
        if effort and not self.effort_ok:
            error = {"type": "invalid_request_error", "message": "This model does not support the effort parameter."}
            return httpx.Response(400, json={"type": "error", "error": error})
        stop, text = self.replies.get(effort, ("end_turn", '{"ok": 1}'))
        usage = {"input_tokens": 5, "cache_creation_input_tokens": 10, "cache_read_input_tokens": 100}
        if not body["stream"]:
            content = [{"type": "thinking", "thinking": "hidden"}] + ([{"type": "text", "text": text}] if text else [])
            return httpx.Response(200, json={"type": "message", "content": content, "stop_reason": stop,
                                             "usage": {**usage, "output_tokens": 7}})
        events = [
            {"type": "message_start", "message": {"usage": {**usage, "output_tokens": 1}}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hidden"}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text}},
            {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"input_tokens": None, "output_tokens": 7}},
            {"type": "message_stop"},
        ]
        return httpx.Response(200, text="".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events))


CLAUDE_MESSAGES = [
    {"role": "system", "content": "rules"},
    {"role": "user", "content": [{"type": "text", "text": "look"},
                                 {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]},
    {"role": "assistant", "content": " "},
    {"role": "user", "content": "go"},
]


def _claude(fake, run, **kw):
    """Run `run(llm)` against the real Claude URL, answered by `fake`."""
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake)) as http:
            cfg = _cfg("https://api.anthropic.com/v1", api_key_value="k", **kw)
            return await run(UnifiedDualModeLLM(cfg, http_client=http))
    return asyncio.run(go())


async def _fast(llm):
    return "".join([c async for c in llm.stream_fast_action(CLAUDE_MESSAGES)])


# "deepseek" is the config default, so it can be left over when only the URL is changed.
@pytest.mark.parametrize("dialect", ["openai", "deepseek"])
def test_claude_gets_the_chosen_effort_through_its_own_api(dialect):
    fake = FakeClaude()

    async def run(llm):
        assert await _fast(llm) == '{"ok": 1}'
        usage = llm.last_usage
        assert usage["prompt_tokens"] == 115 and usage["prompt_tokens_details"] == {"cached_tokens": 100}
        reply = await llm.reflect_low_thinking(CLAUDE_MESSAGES)
        assert reply.content == '{"ok": 1}' and reply.usage == usage == {**usage, "completion_tokens": 7}
        assert await llm.prefill_cache(CLAUDE_MESSAGES) == 0.0
        assert await llm.list_models() == ["claude-a", "claude-b"]

    _claude(fake, run, dialect=dialect, reflect_reasoning_effort="high")
    fast, slow = fake.bodies
    assert [b["output_config"]["effort"] for b in (fast, slow)] == ["low", "high"]
    # Thinking counts against max_tokens, and a non-streamed reply is silent until it is finished.
    assert fast["max_tokens"] >= 8192 and slow["max_tokens"] >= 16000 and fake.waits[1] >= 240
    assert fast["system"] == [{"type": "text", "text": "rules"}]
    assert [m["role"] for m in fast["messages"]] == ["user", "user"]  # the blank assistant turn is gone


def test_claude_refusals_raise_instead_of_ending_the_reply_normally():
    async def run(llm):
        for call in (_fast(llm), llm.reflect_low_thinking(CLAUDE_MESSAGES)):
            with pytest.raises(RuntimeError, match="declined"):
                await call

    _claude(FakeClaude({"low": ("refusal", "click(1")}), run)


def test_a_web_search_never_breaks_a_command_or_the_plan():
    search = [{"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}},
              {"type": "web_search_tool_result", "tool_use_id": "s", "content": []}]
    bodies, waits = [], []

    def text(*parts):  # citations split one line into several blocks
        return [{"type": "text", "text": part} for part in parts]

    def claude(request):
        bodies.append(json.loads(request.content))
        waits.append(request.extensions["timeout"]["read"])
        if not bodies[-1]["stream"]:
            content = [*text("{let me check}"), *search, *text('{"ok": ', "1}")]
            return httpx.Response(200, json={"type": "message", "content": content, "stop_reason": "end_turn"})
        events = []
        for block in [*text("Let me check."), *search, *text('say "오늘은 ', '맑아요"')]:
            events.append({"type": "content_block_start", "content_block": {**block, "text": ""}})
            if block["type"] == "text":
                events.append({"type": "content_block_delta", "delta": {"type": "text_delta", "text": block["text"]}})
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events))

    async def run(llm):
        parser = LineActionParser()
        commands = [c for part in [await _fast(llm)] for c in parser.feed(part)] + parser.flush()
        assert [(c.verb, c.args["text"]) for c in commands] == [("say", "오늘은 맑아요")]
        assert (await llm.reflect_low_thinking(CLAUDE_MESSAGES)).content == '{"ok": 1}'

    _claude(claude, run, web_search=True)
    # The same tools and rules every time, or Claude's cache of the conversation is lost.
    assert [t["name"] for t in bodies[0]["tools"]] == ["web_search"] and bodies[0]["tools"] == bodies[1]["tools"]
    assert bodies[0]["system"] == bodies[1]["system"] and "web_search" in bodies[0]["system"][0]["text"]
    assert min(waits) >= 240


@pytest.mark.parametrize("url, on", [("https://api.anthropic.com/v1", False), ("https://api.deepseek.com/v1", True),
                                     ("http://127.0.0.1:11434/v1", True), ("claude-code://local", True)])
def test_no_other_server_is_ever_offered_a_web_search(url, on):
    llm = UnifiedDualModeLLM(_cfg(url, web_search=on))
    for payload in (llm.build_fast_action_payload(CLAUDE_MESSAGES), llm.build_low_reflect_payload(CLAUDE_MESSAGES)):
        assert "tools" not in llm._body(payload) and payload["messages"] == CLAUDE_MESSAGES


def test_claude_reply_that_was_all_thinking_is_asked_again_at_low_effort():
    fake = FakeClaude({"high": ("max_tokens", "")})

    async def run(llm):
        return (await llm.reflect_low_thinking(CLAUDE_MESSAGES)).content

    assert _claude(fake, run, reflect_reasoning_effort="high") == '{"ok": 1}'
    assert [b["output_config"]["effort"] for b in fake.bodies] == ["high", "low"]


def test_claude_tells_that_a_reply_was_cut_off():
    async def run(llm):
        parts = [c async for c in llm.stream_fast_action(CLAUDE_MESSAGES)]
        assert "".join(parts) == 'click 1 2\ntype "ha' and parts[-1] is CUT_OFF and llm.last_usage["completion_tokens"] == 7

    _claude(FakeClaude({"low": ("max_tokens", 'click 1 2\ntype "ha')}), run)


@pytest.mark.parametrize("why", ["max_tokens", "model_context_window_exceeded"])
def test_half_a_plan_is_asked_for_again_with_room_for_a_whole_one(why):
    half, plans = '{"next_action_plan": "click 1 2\\nclick 3', []

    async def run(llm):
        plans.append(await llm.reflect_low_thinking(CLAUDE_MESSAGES))

    fake = FakeClaude({"high": (why, half)})
    _claude(fake, run, reflect_reasoning_effort="high")
    assert plans[0].content == '{"ok": 1}' and not plans[0].cut_off and len(fake.bodies) == 2
    again = fake.bodies[1]
    assert again["output_config"]["effort"] == "low" and again["max_tokens"] > 8192
    assert half in again["messages"][-1]["content"][0]["text"] and "asked for above" in again["messages"][-1]["content"][0]["text"]

    _claude(FakeClaude({"high": (why, half), "low": (why, half)}), run, reflect_reasoning_effort="high")
    assert plans[1].content == "" and plans[1].cut_off

    # Some models write blank lines after a whole answer, until they are stopped
    _claude(fake := FakeClaude({"high": (why, '{"ok": 2}\n\n\n')}), run, reflect_reasoning_effort="high")
    assert plans[2].content == '{"ok": 2}' and not plans[2].cut_off and len(fake.bodies) == 1


@pytest.mark.parametrize("deltas, given", [
    ([{"content": "Maybe\nclick 5 5\nor"}], ""),  # a local server that marks only the end of a thought
    ([{"content": "Maybe\nclick 5 5\n</think>\nclick 1 2\nty"}], "\nclick 1 2\nty"),
    ([{"reasoning_content": "Maybe"}, {"content": "click 1 2\nty"}], "click 1 2\nty"),
])
def test_a_thought_that_was_cut_off_is_no_command(deltas, given):
    def server(request):
        if not request.content:
            return httpx.Response(404)
        events = [{"choices": [{"delta": delta}]} for delta in deltas] + [{"choices": [{"delta": {}, "finish_reason": "length"}]}]
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            llm = UnifiedDualModeLLM(_cfg("http://127.0.0.1:8000/v1", dialect="qwen4", reflect_reasoning_effort="high"), http_client=http)
            return [c async for c in llm.stream_deep_action([{"role": "user", "content": "hi"}])]

    parts = asyncio.run(run())
    assert "".join(parts) == given and parts[-1] is CUT_OFF


@pytest.mark.parametrize("url, high, deepest", [("https://api.openai.com/v1", (16000, 6144), 32000),
                                                ("https://api.anthropic.com/v1", (32000, 16000), 64000),
                                                ("claude-code://local", (32000, 16000), 64000)])
def test_the_deepest_efforts_get_more_room_and_time(url, high, deepest):
    for effort, tokens, wait in (("high", high, 240), ("xhigh", (deepest, deepest), 600), ("max", (deepest, deepest), 600)):
        waits = []

        def reply(request):
            waits.append(request.extensions["timeout"]["read"])
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}], "type": "", "content": []})

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
                llm = UnifiedDualModeLLM(_cfg(url, reflect_reasoning_effort=effort), http_client=http)
                payloads = llm.build_fast_action_payload([], effort), llm.build_low_reflect_payload([])
                assert [(p["reasoning_effort"], p["max_tokens"]) for p in payloads] == [(effort, n) for n in tokens]
                await llm.reflect_low_thinking([{"role": "user", "content": "hi"}])
                assert [c async for c in llm.stream_deep_action([{"role": "user", "content": "hi"}])] == []
                assert llm.build_fast_action_payload([])["max_tokens"] < 16000  # one that hardly thinks is not affected

        asyncio.run(run())
        assert waits[-2:] == [wait, wait]
    # A model on the user's own server would run out of its context
    local = UnifiedDualModeLLM(_cfg("http://127.0.0.1:8000/v1", dialect="deepseek", reflect_reasoning_effort="max"))
    assert local.build_low_reflect_payload([])["max_tokens"] == 6144
    asyncio.run(local.aclose())


def _refusing(refusal):
    """A server that answers with the 400 text of `refusal(body)`, if any. Returns what it was sent, and a client for it."""
    bodies = []

    def reply(request):
        if not request.content:
            return httpx.Response(404)
        bodies.append(body := json.loads(request.content))
        if text := refusal(body):
            return httpx.Response(400, json={"error": {"message": text}})
        if body["stream"]:
            return httpx.Response(200, text='data: {"choices": [{"delta": {"content": "ok"}}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    return bodies, httpx.MockTransport(reply)


async def _plan_and_act(transport, times=1, **cfg):
    async with httpx.AsyncClient(transport=transport) as http:
        llm = UnifiedDualModeLLM(_cfg("http://10.0.0.2:8000/v1", **{"reflect_reasoning_effort": "max", **cfg}), http_client=http)
        for _ in range(times):
            assert (await llm.reflect_low_thinking([{"role": "user", "content": "hi"}])).content == "ok"
            assert "".join([c async for c in llm.stream_deep_action([{"role": "user", "content": "hi"}])]) == "ok"


def test_a_chat_template_that_refuses_the_deepest_efforts_gets_a_lower_one():
    def template(body):
        effort = body["chat_template_kwargs"]["reasoning_effort"]
        return f"Unsupported reasoning_effort: {effort}" if effort in ("max", "xhigh") else ""

    bodies, transport = _refusing(template)
    asyncio.run(_plan_and_act(transport, dialect="deepseek"))  # it says the effort nowhere else
    assert [b["chat_template_kwargs"]["reasoning_effort"] for b in bodies] == ["max", "xhigh", "high", "high"]
    bodies, transport = _refusing(lambda body: "Unsupported reasoning_effort")
    with pytest.raises(RuntimeError, match="HTTP 400"):  # and not for ever
        asyncio.run(_plan_and_act(transport, dialect="deepseek"))
    assert len(bodies) == 3


def test_an_answer_that_ran_out_of_tokens_is_not_asked_for_again_with_fewer():
    bodies, transport = _refusing(lambda body: "Could not finish the message because max_tokens or model output limit was reached.")
    with pytest.raises(RuntimeError, match="HTTP 400"):
        asyncio.run(_plan_and_act(transport))
    assert [b["max_tokens"] for b in bodies] == [32000]


@pytest.mark.parametrize("name", ["max_tokens", "max_completion_tokens"])
def test_a_server_that_does_not_allow_so_many_tokens_gets_fewer(name):
    def size(body):
        if name not in body:
            return "Use max_completion_tokens instead"
        return f"{name} is too large: this model supports at most 16384 completion tokens" if body[name] > 16384 else ""

    bodies, transport = _refusing(size)
    asyncio.run(_plan_and_act(transport, times=2))
    assert [b[name] for b in bodies if name in b][-4:] == [16000] * 4
    assert {b["reasoning_effort"] for b in bodies} == {"max"}
    assert len(bodies) == 4 + (1 if name == "max_tokens" else 2)


@pytest.mark.parametrize("text, lost, effort", [
    ("Failed to deserialize the JSON body: reasoning_effort: unknown variant `max`", set(), "xhigh"),
    ("temperature is not supported with reasoning models", {"temperature"}, "max"),
])
def test_a_refusal_costs_only_the_field_that_it_names(text, lost, effort):
    bodies, transport = _refusing(lambda body: text if body["reasoning_effort"] == "max" and (not lost or lost & set(body)) else "")
    asyncio.run(_plan_and_act(transport))
    assert bodies[1]["reasoning_effort"] == effort and set(bodies[0]) - set(bodies[1]) == lost


@pytest.mark.parametrize("dialect", ["openai", "qwen4"])
@pytest.mark.parametrize("refused, used", [(["max"], "xhigh"), (["xhigh"], "max"), (["max", "xhigh"], "high"), (None, None)])
def test_an_effort_that_a_model_refuses_becomes_the_next_lower_one(refused, used, dialect):
    messages = [{"role": "user", "content": "hi"}]

    async def run(srv):
        llm = UnifiedDualModeLLM(_cfg(srv.url, dialect=dialect, reflect_reasoning_effort="max"))
        try:
            for _ in range(2):
                assert "".join([c async for c in llm.stream_deep_action(messages)]) == srv.reply
                assert (await llm.reflect_low_thinking(messages)).content == srv.reply
        finally:
            await llm.aclose()

    with FakeServer({"reasoning_effort": refused, "max_tokens": None if dialect == "openai" else []}) as srv:
        asyncio.run(run(srv))
        *tries, a, b, c, d = srv.chats()
        assert [x.get("reasoning_effort") for x in (a, b, c, d)] == [used] * 4
        assert len(tries) == (dialect == "openai") + {"xhigh": 1, "max": 0, "high": 2, None: 3}[used]  # each is refused only once
        if dialect == "openai":
            room = 32000 if used in ("max", "xhigh") else 16000
            assert [x["max_completion_tokens"] for x in (a, b, c, d)] == [room] * 4
        elif used:
            assert {x["chat_template_kwargs"]["reasoning_effort"] for x in (a, b, c, d)} == {used}


def test_a_warm_up_stays_small_at_the_deepest_effort():
    with FakeServer() as srv:
        llm = UnifiedDualModeLLM(_cfg(srv.url, dialect="deepseek", reflect_reasoning_effort="max"))
        llm._supports_template_kwargs = lambda: False  # as on a hosted server with the dialect that is set at first

        async def run():
            await llm.prefill_cache([{"role": "user", "content": "hi"}])
            await llm.aclose()

        asyncio.run(run())
        assert [b["max_tokens"] for b in srv.chats()] == [1, 1]


def test_each_role_thinks_at_its_own_effort():
    def sent(url, dialect="openai", effort="high"):
        llm = UnifiedDualModeLLM(_cfg(url, dialect=dialect, reflect_reasoning_effort=effort))
        payloads = (llm.build_fast_action_payload([]), llm.build_fast_action_payload([], effort), llm.build_low_reflect_payload([]))
        asyncio.run(llm.aclose())
        return payloads

    # Without a profile of its own the fast call never thinks, whatever the planner's effort is.
    for url, off in (("https://api.openai.com/v1", "none"), ("https://api.anthropic.com/v1", "low")):
        fast, deep, slow = sent(url)
        assert [p["reasoning_effort"] for p in (fast, deep, slow)] == [off, "high", "high"]
        assert deep["max_tokens"] >= 16000 > fast["max_tokens"]  # hidden thinking counts against it
        assert [p["reasoning_effort"] for p in sent(url, effort="none")] == [off] * 3
    fast, deep, slow = sent("http://127.0.0.1:8000/v1", "deepseek")
    assert fast["chat_template_kwargs"] == {"enable_thinking": False, "thinking_mode": "chat"}
    assert deep["chat_template_kwargs"] == slow["chat_template_kwargs"] == {
        "enable_thinking": True, "reasoning_effort": "high", "thinking_mode": "thinking"}


@pytest.mark.parametrize("own_fast", [False, True])
@pytest.mark.parametrize("dialect", ["deepseek", "openai"])  # Ollama and LM Studio use the second
@pytest.mark.parametrize("reply, done", [
    ("<think>maybe\nclick 5 5\n</think>\nclick 9 9\n", "click 9 9"),
    ("maybe\nclick 5 5\n</think>\nclick 9 9\n", "click 9 9"),  # some templates open the thought themselves
    ("<think>maybe\nclick 5 5\n", ""),  # out of tokens while thinking
    ("click 9 9\n", "click 9 9"),
])
def test_a_local_model_never_acts_on_its_thoughts(reply, done, dialect, own_fast):
    async def run(srv):
        cfg = _cfg(srv.url, dialect=dialect, reflect_reasoning_effort="high")
        llm = UnifiedDualModeLLM(_cfg("http://127.0.0.1:9/v1", fast=cfg) if own_fast else cfg)
        call = llm.stream_fast_action if own_fast else llm.stream_deep_action
        text = "".join([c async for c in call([{"role": "user", "content": "hi"}])])
        assert not text or llm.last_ttft_ms is not None
        await llm.aclose()
        return text.strip()

    with FakeServer(reply=reply) as srv:
        assert asyncio.run(run(srv)) == done
        body = srv.chats()[0]
        assert (body["reasoning_effort"] if dialect == "openai" else body["chat_template_kwargs"]["reasoning_effort"]) == "high"


def test_one_model_in_both_roles_is_one_connection():
    async def run(srv):
        hi = [{"role": "user", "content": "hi"}]
        llm = UnifiedDualModeLLM(_cfg(srv.url, reflect_reasoning_effort="high", fast=_cfg(srv.url, reflect_reasoning_effort="medium")))
        await llm.prefill_cache(hi)
        [c async for c in llm.stream_fast_action(hi)]
        [c async for c in llm.stream_deep_action(hi)]
        assert llm.clients() == [llm]
        llm.cfg.fast.model = "another"
        assert [c.cfg.model for c in llm.clients()] == [llm.cfg.model, "another"]
        await llm.aclose()

    with FakeServer() as srv:
        asyncio.run(run(srv))
        assert [b["reasoning_effort"] for b in srv.chats()[1:]] == ["medium", "high"]  # warmed up once


def test_two_models_share_the_smaller_window():
    def models(request):
        size = 8192 if request.url.port == 2 else 65536
        return httpx.Response(200, json={"data": [{"id": "m", "max_model_len": size}]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(models)) as http:
            llm = UnifiedDualModeLLM(_cfg("http://127.0.0.1:1/v1", fast=_cfg("http://127.0.0.1:2/v1")), http_client=http)
            assert await llm.detect_max_model_len() == 8192
            llm.cfg.fast = None
            assert await llm.detect_max_model_len() == 65536

    asyncio.run(run())


def test_claude_models_without_effort_still_work():
    fake = FakeClaude(effort_ok=False)

    async def run(llm):
        return [await _fast(llm), await _fast(llm)]

    assert _claude(fake, run) == ['{"ok": 1}'] * 2
    assert ["output_config" in b for b in fake.bodies] == [True, False, False]


@pytest.mark.parametrize("own_fast", [False, True])
def test_claude_thoughts_are_passed_on_but_never_acted_on(own_fast):
    fake, thoughts = FakeClaude(), []

    async def run(llm):
        async def on_thought(text):
            thoughts.append(text)

        llm.on_thought = on_thought
        return await _fast(llm), (await llm.reflect_low_thinking(CLAUDE_MESSAGES)).content

    fast = _cfg("https://api.anthropic.com/v1", api_key_value="k", model="other") if own_fast else None
    assert _claude(fake, run, fast=fast) == ('{"ok": 1}',) * 2 and thoughts == ["hidden"]
    # A summary for the planner would hold its answer up
    assert [b.get("thinking") for b in fake.bodies] == [{"type": "adaptive", "display": "titles"}, None]


def test_claude_is_asked_as_before_when_nobody_sees_its_thoughts():
    fake = FakeClaude()
    assert _claude(fake, _fast) == '{"ok": 1}'
    assert "thinking" not in fake.bodies[0]  # FakeClaude also checks that the beta header is gone


def test_a_thought_sent_word_by_word_arrives_line_by_line():
    parts = [{"reasoning_content": "First"}, {"reasoning_content": " look\nclick"}, {"reasoning": " 5 5"}, {"content": "noop"}]
    events = "".join(f"data: {json.dumps({'choices': [{'delta': part}]})}\n\n" for part in parts)
    seen = []

    async def run():
        async def on_thought(text):
            seen.append(text)

        transport = httpx.MockTransport(lambda request: httpx.Response(
            200, text=events) if request.url.path.endswith("completions") else httpx.Response(404))
        async with httpx.AsyncClient(transport=transport) as http:
            llm = UnifiedDualModeLLM(_cfg("https://api.deepseek.com/v1"), http_client=http)
            llm.on_thought = on_thought
            seen.append(await _fast(llm))

    asyncio.run(run())
    assert seen == ["First look", "click 5 5", "noop"]


def test_claude_that_refuses_to_show_thoughts_keeps_its_effort():
    bodies = []

    def claude(request):
        bodies.append(json.loads(request.content))
        if "thinking" in bodies[-1]:
            return httpx.Response(400, json={"error": {"message": "thinking.display: titles are not available"}})
        assert "anthropic-beta" not in request.headers
        return httpx.Response(200, text='data: {"type": "content_block_delta", "delta": {"text": "noop"}}\n\n')

    async def run(llm):
        llm.on_thought = AsyncMock()
        return await _fast(llm)

    assert _claude(claude, run) == "noop"
    assert [b["output_config"] for b in bodies] == [{"effort": "low"}] * 2


def test_an_older_claude_is_not_made_to_think():
    for model, asked in (("claude-haiku-4-5", False), ("claude-opus-4-8", False), ("claude-sonnet-5-6", True)):
        llm = UnifiedDualModeLLM(_cfg("https://api.anthropic.com/v1", model=model))
        llm.on_thought = AsyncMock()
        assert ("thinking" in llm._body(llm.build_fast_action_payload(CLAUDE_MESSAGES))) == asked, model
        asyncio.run(llm.aclose())


def test_refused_fields_are_dropped_once_and_remembered():
    refuse = {"temperature": None, "response_format": None, "max_tokens": None, "reasoning_effort": ["none", "medium"]}
    messages = [{"role": "user", "content": "hi"}]

    async def run(srv):
        llm = UnifiedDualModeLLM(_cfg(srv.url, reflect_reasoning_effort="medium"))
        try:
            for client in (llm, llm.for_session("s2")):
                assert "".join([c async for c in client.stream_fast_action(messages)]) == srv.reply
                assert (await client.reflect_low_thinking(messages)).content == srv.reply
        finally:
            await llm.aclose()

    with FakeServer(refuse) as srv:
        asyncio.run(run(srv))
        fast, slow = srv.chats()[-2:]
        assert fast["reasoning_effort"] == "low" and fast["max_completion_tokens"] > 768
        assert "reasoning_effort" not in slow
        assert not {"temperature", "response_format", "max_tokens"} & (set(fast) | set(slow))
        # Five refusals (none, temperature, max_tokens, response_format, medium), then four clean calls.
        assert len(srv.chats()) == 9


def test_connection_test_reports_missing_vision_empty_replies_and_bad_keys():
    with FakeServer(images=False) as srv:
        assert asyncio.run(check_connection(_cfg(srv.url)))["vision"] is False
    with FakeServer(reply='{"color": "unknown"}') as srv:  # accepted the image but did not see it
        assert asyncio.run(check_connection(_cfg(srv.url)))["vision"] is False
    with FakeServer(reply=" ") as srv:
        assert "empty reply" in asyncio.run(check_connection(_cfg(srv.url)))["error"]
    with FakeServer(key="right") as srv:
        result = asyncio.run(check_connection(_cfg(srv.url, api_key_value="wrong-secret")))
        assert "401" in result["error"] and "wrong-secret" not in result["error"]
        dead = srv.url
    # A configured fallback server must not make a dead one look healthy, so the endpoint clears it.
    assert asyncio.run(check_connection(_cfg(dead)))["ok"] is False


@pytest.mark.parametrize("first, ok", [({"type": "session.created"}, True), ({"type": "error", "error": "no model"}, False)])
def test_realtime_connection_test(first, ok):
    async def run():
        async def handler(ws):
            await ws.send(json.dumps(first))
            await ws.wait_closed()

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            return await check_connection(_cfg(f"ws://127.0.0.1:{port}/v1/realtime", dialect="openai_realtime"))

    result = asyncio.run(run())
    assert result["ok"] is ok
    if not ok:
        assert "no model" in result["error"]


def test_endpoints_keep_the_saved_key_on_its_own_server(tmp_path):
    with FakeServer(key="sk-saved") as own, FakeServer() as other:
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.llm = _cfg(own.url, api_key_value="sk-saved", fallback_base_url=other.url)
        rt = SkyDiveRuntime(cfg, asr=MockASR("x"), history=HistoryStore(tmp_path, session_id="t"))
        with TestClient(create_app(runtime=rt), base_url="http://127.0.0.1:8790") as c:
            assert c.post("/v1/config/models", json={"url": own.url}).json()["models"] == ["a", "b"]
            assert c.post("/v1/config/test", json={"url": own.url, "effort": "high"}).json()["ok"] is True
            assert c.post("/v1/config/test", json={"url": other.url}).json()["ok"] is True
            assert {auth for _p, auth, _b in other.requests} == {""}
            assert c.post("/v1/config/models", json={"url": other.url, "token": "sk-new"}).json()["ok"] is True
            assert other.requests[-1][1] == "Bearer sk-new"
            dead = c.post("/v1/config/test", json={"url": "http://127.0.0.1:9/v1"}).json()
            assert dead["ok"] is False and dead["error"]
            for path in ("/v1/config/models", "/v1/config/test"):
                assert c.post(path, json={"url": other.url}, headers={"Origin": "https://evil.example"}).status_code == 403

            # A preset without a model must not inherit the live one, which could reroute the key to Google.
            rt.cfg.llm.model, rt.cfg.llm.dialect = "gemini-2.0-flash-live-001", "gemini_live"
            draft = {"dialect": "openai", "url": other.url, "model": "", "token": "sk-groq"}
            assert c.post("/v1/config/models", json=draft).json()["models"] == ["a", "b"]
            assert other.requests[-1][1] == "Bearer sk-groq"
            rt.cfg.llm.model, rt.cfg.llm.dialect = "m", "openai"

            # Testing never changes the live settings; saving does, and only accepts known efforts.
            assert (rt.cfg.llm.base_url, rt.cfg.llm.reflect_reasoning_effort) == (own.url, "low")
            assert c.post("/v1/config", json={"effort": "high"}).json()["llm"]["effort"] == "high"
            assert c.post("/v1/config", json={"effort": "bogus"}).json()["llm"]["effort"] == "high"


def test_the_fast_call_and_the_planner_keep_to_their_own_server(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYDIVE_API_TOKEN", "sk-env")
    messages = [{"role": "user", "content": "hi"}]

    async def use(llm):
        fast = "".join([c async for c in llm.stream_fast_action(messages)])
        deep = "".join([c async for c in llm.stream_deep_action(messages)])
        return fast, deep, (await llm.reflect_low_thinking(messages)).content

    with FakeServer(key="sk-a", reply="A") as a, FakeServer(reply="B") as b, FakeServer() as c_srv:
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.llm = _cfg(a.url, api_key_value="sk-a")
        rt = SkyDiveRuntime(cfg, asr=MockASR("x"), history=HistoryStore(tmp_path, session_id="t"))
        with TestClient(create_app(runtime=rt), base_url="http://127.0.0.1:8790") as c:
            def save(**body):
                a.requests.clear(), b.requests.clear()
                return c.post("/v1/config", json=body).json()

            def used():
                assert {auth for _p, auth, _b in a.requests} <= {"Bearer sk-a"}
                return [[(x["model"], x["reasoning_effort"]) for x in srv.chats()] for srv in (a, b)]

            fast = {"dialect": "openai", "url": b.url, "model": "small", "effort": "medium", "token": "sk-b"}
            shown = save(effort="high", agent_mode="deep", fast_llm=fast)
            assert shown["agent_mode"] == "deep" and "sk-" not in json.dumps(shown)
            assert shown["fast_llm"] == {"dialect": "openai", "base_url": b.url, "model": "small", "effort": "medium", "instructions": "", "web_search": False,
                                         "has_api_key": True}
            for llm in (rt.llm, rt.llm.for_session("s2")):
                assert asyncio.run(use(llm)) == ("B", "A", "A")
            assert used() == [[("m", "high")] * 4, [("small", "medium")] * 2]
            assert {auth for _p, auth, _b in b.requests} == {"Bearer sk-b"}

            # A server without a key gets neither the planner's nor the environment's.
            assert save(fast_llm={**fast, "token": ""})["fast_llm"]["has_api_key"] is False
            assert asyncio.run(use(rt.llm))[0] == "B"
            assert {auth for _p, auth, _b in b.requests} == {""}

            # The same server may be given without repeating the key. Testing one model never calls the other's server.
            assert save(fast_llm={"url": a.url, "model": "small", "effort": "low"})["fast_llm"]["has_api_key"] is True
            assert asyncio.run(use(rt.llm)) == ("A", "A", "A")
            assert used()[0][0] == ("small", "low")
            save(fast_llm=fast)
            assert c.post("/v1/config/test", json={"url": c_srv.url, "model": "x", "token": "sk-c"}).json()["ok"] is True
            assert not a.requests and not b.requests and {x["model"] for x in c_srv.chats()} == {"x"}

            assert save(agent_mode="bogus")["fast_llm"]["model"] == "small"  # other clients do not send it
            assert rt.cfg.agent.mode == "deep"
            assert save(fast_llm=None)["fast_llm"] is None
            assert asyncio.run(use(rt.llm)) == ("A", "A", "A")
            assert used()[0][0] == ("m", "none")


def test_every_model_gets_the_common_instructions_and_only_its_own(tmp_path):
    with FakeServer() as srv:
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.llm = _cfg(srv.url)
        rt = SkyDiveRuntime(cfg, asr=MockASR("x"), history=HistoryStore(tmp_path, session_id="t"))
        plain = rt.memory.system_prompt

        def sent():
            async def use():
                hi = [{"role": "system", "content": rt.memory.system_prompt}, {"role": "user", "content": "hi"}]
                [c async for c in rt.llm.stream_fast_action(hi)]
                await rt.llm.reflect_low_thinking(hi)
                return hi

            srv.requests.clear()
            assert asyncio.run(use())[0]["content"] == rt.memory.system_prompt  # the shared history stays as it is
            return [body["messages"][0]["content"] for body in srv.chats()]

        with TestClient(create_app(runtime=rt), base_url="http://127.0.0.1:8790") as c:
            assert sent() == [plain, plain]
            shown = c.post("/v1/config", json={"common_instructions": " 지우기 전에 물어봐 ", "instructions": "신중하게\n생각해",
                                               "fast_llm": {"url": srv.url, "model": "m", "instructions": "짧게 말해"}}).json()
            assert (shown["common_instructions"], shown["llm"]["instructions"], shown["fast_llm"]["instructions"]) == (
                "지우기 전에 물어봐", "신중하게\n생각해", "짧게 말해")
            acting, planning = sent()  # the same model, but not the same words
            assert acting.startswith(plain) and planning.startswith(plain)
            assert "지우기 전에 물어봐" in acting and "지우기 전에 물어봐" in planning
            assert "짧게 말해" in acting and "신중하게" not in acting
            assert "신중하게\n생각해" in planning and "짧게 말해" not in planning
            same = {"url": srv.url, "model": "m", "instructions": ""}
            shown = c.post("/v1/config", json={"instructions": "", "web_search": True, "fast_llm": {**same, "web_search": False}}).json()
            assert shown["llm"]["web_search"] is True and shown["fast_llm"]["web_search"] is False and len(rt.llm.clients()) == 2
            assert c.post("/v1/config", json={"fast_llm": {**same, "web_search": True}}).json()["llm"]["web_search"] is True
            assert len(rt.llm.clients()) == 1
            c.post("/v1/config", json={"effort": "high"})  # other clients do not send them
            assert "지우기 전에 물어봐" in sent()[0]
            c.post("/v1/config", json={"common_instructions": "", "instructions": "", "fast_llm": None})
            assert sent() == [plain, plain]


def test_changed_instructions_reach_a_realtime_model():
    cfg, common = LLMConfig(dialect="openai_realtime", base_url="wss://api.openai.com/v1/realtime", instructions="짧게"), ["물어봐"]
    unused = dict.fromkeys(("coord_space_getter", "max_steps_getter", "latest_frame_getter", "fresh_frame_capturer", "action_executor",
                            "event_emitter", "label_setter", "on_task_open", "on_task_close", "pcm24_to_16k"))
    bridge = RealtimeSessionBridge(cfg_getter=lambda: cfg, common_instructions_getter=lambda: common[0], **unused)
    before = bridge._config_signature("openai_realtime")
    assert "짧게" in bridge._system_prompt() and "물어봐" in bridge._system_prompt()
    common[0] = ""
    assert "물어봐" not in bridge._system_prompt() and bridge._config_signature("openai_realtime") != before  # reconnects


def test_a_larger_model_gets_its_window_back(tmp_path):
    rt = SkyDiveRuntime(AppConfig(vad=VADConfig(backend="energy")), asr=MockASR("x"), history=HistoryStore(tmp_path, session_id="t"))
    assert rt.memory.set_server_max_model_len(8192) == 8192
    assert rt.memory.set_server_max_model_len(None) == rt.cfg.context.max_tokens
