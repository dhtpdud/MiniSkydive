"""Provider presets, model listing, effort, and the connection test against a fake OpenAI-style server."""
from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import websockets
from starlette.testclient import TestClient

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, LLMConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import UnifiedDualModeLLM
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
        assert bool(p.key_url) != p.url.startswith("http://127.0.0.1")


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
        fast, slow = srv.chats()
        assert fast["stream"] and fast["reasoning_effort"] == "none"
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
        assert set(body) <= {"model", "max_tokens", "stream", "system", "messages", "output_config", "cache_control"}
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


def test_claude_reply_that_was_all_thinking_is_asked_again_at_low_effort():
    fake = FakeClaude({"high": ("max_tokens", "")})

    async def run(llm):
        return (await llm.reflect_low_thinking(CLAUDE_MESSAGES)).content

    assert _claude(fake, run, reflect_reasoning_effort="high") == '{"ok": 1}'
    assert [b["output_config"]["effort"] for b in fake.bodies] == ["high", "low"]


def test_claude_models_without_effort_still_work():
    fake = FakeClaude(effort_ok=False)

    async def run(llm):
        return [await _fast(llm), await _fast(llm)]

    assert _claude(fake, run) == ['{"ok": 1}'] * 2
    assert ["output_config" in b for b in fake.bodies] == [True, False, False]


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
