package ai.miniskydive.app

import ai.miniskydive.app.brain.AgentSettings
import ai.miniskydive.app.brain.CLAUDE_CODE
import ai.miniskydive.app.brain.CUT_OFF
import ai.miniskydive.app.brain.ClaudeCodeClosed
import ai.miniskydive.app.brain.EFFORTS
import ai.miniskydive.app.brain.LlmConfig
import ai.miniskydive.app.brain.LlmProfile
import ai.miniskydive.app.brain.OpenAICompatibleClient
import ai.miniskydive.app.brain.SavedNotes
import java.io.DataInputStream
import java.io.IOException
import java.net.ConnectException
import java.net.InetAddress
import java.net.ServerSocket
import kotlin.concurrent.thread
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import okio.Buffer
import okio.ByteString.Companion.encodeUtf8
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class LlmClientTest {

    private val requests = mutableListOf<Pair<Request, JSONObject>>()

    /** A client whose server answers with `reply(request body)`: status, content type, body. */
    private fun client(reply: (JSONObject) -> Triple<Int, String, String>) = OpenAICompatibleClient(
        OkHttpClient.Builder().addInterceptor { chain ->
            val body = JSONObject(Buffer().also { chain.request().body!!.writeTo(it) }.readUtf8())
            requests += chain.request() to body
            val (code, type, text) = reply(body)
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(code).message("")
                .body(text.toResponseBody(type.toMediaType())).build()
        }.build()
    )

    private fun chat(text: String) =
        JSONObject().put("choices", JSONArray().put(JSONObject().put("message", JSONObject().put("content", text)))).toString()

    private val messages = JSONArray()
        .put(JSONObject().put("role", "system").put("content", "Be brief."))
        .put(JSONObject().put("role", "user").put("content", JSONArray()
            .put(JSONObject().put("type", "text").put("text", "Look"))
            .put(JSONObject().put("type", "image_url").put("image_url", JSONObject().put("url", "data:image/jpeg;base64,QUJD")))))

    /** A server for one realtime request after another: `reply` gives the events for each message that arrives. Returns its address. */
    private fun realtimeServer(heads: MutableList<String>, reply: (JSONObject?) -> List<String>): String {
        val server = ServerSocket(0, 5, InetAddress.getLoopbackAddress())
        thread(isDaemon = true) {
            while (true) server.accept().use { s ->
                val input = DataInputStream(s.getInputStream())
                val head = generateSequence { input.readLine() }.takeWhile { it.isNotEmpty() }.toList()
                heads += head.joinToString("\n")
                val key = head.first { it.startsWith("Sec-WebSocket-Key:", true) }.substringAfter(": ")
                val accept = (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encodeUtf8().sha1().base64()
                s.getOutputStream().write("HTTP/1.1 101 Go\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: $accept\r\n\r\n".toByteArray())
                fun tell(events: List<String>) = events.map { it.toByteArray() }.forEach {
                    s.getOutputStream().write(byteArrayOf(0x81.toByte(), 126, (it.size shr 8).toByte(), it.size.toByte()) + it)
                }
                try {
                    tell(reply(null))
                    while (input.readByte() == 0x81.toByte()) {
                        val short = input.readByte().toInt() and 127
                        val size = if (short == 126) input.readUnsignedShort() else short
                        val mask = ByteArray(4).also(input::readFully)
                        val data = ByteArray(size).also(input::readFully)
                        for (i in data.indices) data[i] = (data[i].toInt() xor mask[i % 4].toInt()).toByte()
                        tell(reply(JSONObject(String(data))))
                    }
                } catch (_: IOException) { // the client has what it wanted
                }
            }
        }
        return "ws://127.0.0.1:${server.localPort}/v1/realtime"
    }

    @Test
    fun aRealtimeModelIsAskedOverItsSocket() {
        val heads = mutableListOf<String>()
        val got = mutableListOf<JSONObject>()
        var status = "completed"
        val url = realtimeServer(heads) { message ->
            message?.let(got::add)
            when {
                message == null -> listOf("""{"type": "session.created"}""")
                message.getJSONObject(if (message.has("session")) "session" else "response").has("reasoning") ->
                    listOf("""{"type": "error", "error": {"message": "Unsupported parameter: session.reasoning"}}""")
                message.has("session") -> listOf("""{"type": "session.updated"}""")
                else -> listOf("""{"type": "response.created"}""", """{"type": "response.output_text.delta", "delta": "click 5 5\n"}""",
                    """{"type": "response.output_text.delta", "delta": "done"}""", """{"type": "response.done", "response": {"status": "$status", "status_details": "secret-key"}}""")
            }
        }
        val llm = LlmConfig(url, "gpt-realtime-2.1", "secret-key", "openai_realtime", effort = "none", instructions = "Short.")
        val client = OpenAICompatibleClient()
        val heard = mutableListOf<String>()
        val talk = JSONArray(messages.toString()).put(JSONObject().put("role", "assistant").put("content", "say \"hi\""))
        assertEquals("click 5 5\ndone", client.streamAction(llm, talk) { heard += it })
        assertEquals(listOf("click 5 5\n", "done"), heard)
        assertTrue("GET /v1/realtime?model=gpt-realtime-2.1 " in heads[0] && "Bearer secret-key" in heads[0] && "OpenAI-Beta" !in heads[0])

        val session = got[0].getJSONObject("session")
        assertEquals("""["text"]""", session.getJSONArray("output_modalities").toString())
        assertEquals("minimal", session.getJSONObject("reasoning").getString("effort"))
        assertTrue(session.getString("instructions").run { startsWith("Be brief.") && endsWith("Short.") })
        assertFalse("not every model reasons", got[1].getJSONObject("session").has("reasoning"))
        val request = got[2].getJSONObject("response")
        assertEquals("none", request.getString("conversation"))
        val said = request.getJSONArray("input")
        assertEquals("the system prompt went with the session", listOf("user", "assistant"), listOf(0, 1).map { said.getJSONObject(it).getString("role") })
        val seen = said.getJSONObject(0).getJSONArray("content")
        assertEquals("input_text", seen.getJSONObject(0).getString("type"))
        assertEquals("data:image/jpeg;base64,QUJD", seen.getJSONObject(1).getString("image_url"))
        assertEquals("output_text", said.getJSONObject(1).getJSONArray("content").getJSONObject(0).getString("type"))

        got.clear()
        status = "failed"
        val failed = assertThrows(IOException::class.java) { client.reflect(llm, messages) }
        assertTrue(failed.message!!, "failed" in failed.message!! && "secret-key" !in failed.message!!)
        assertEquals("what the model refused is remembered", 2, got.size)
    }

    @Test
    fun aRealtimeRequestCanBeCancelledAndSaysWhyItWasRefused() {
        val silent = LlmConfig(realtimeServer(mutableListOf()) { emptyList() }, "m")
        val client = OpenAICompatibleClient()
        thread { Thread.sleep(300); client.cancelActiveCall() }
        assertThrows(IOException::class.java) { client.streamAction(silent, messages) {} }

        val server = ServerSocket(0, 5, InetAddress.getLoopbackAddress())
        thread(isDaemon = true) {
            server.accept().use { s ->
                s.getInputStream().read(ByteArray(4096))
                val body = """{"error": {"message": "Incorrect API key: k3y"}}"""
                s.getOutputStream().write("HTTP/1.1 401 No\r\nContent-Length: ${body.length}\r\n\r\n$body".toByteArray())
            }
        }
        val refused = assertThrows(IOException::class.java) { client.streamAction(LlmConfig("ws://127.0.0.1:${server.localPort}", "m", "k3y"), messages) {} }
        assertEquals("Incorrect API key: ***", refused.message)
    }

    @Test
    fun claudeCodeIsAskedThroughTheBridgeInTermux() {
        val llm = LlmConfig(CLAUDE_CODE, "sonnet", "key", webSearch = true)
        val client = client { Triple(200, "text/event-stream", """data: {"type": "content_block_delta", "delta": {"text": "click 5 5\n"}}""") }
        val heard = mutableListOf<String>()
        client.streamAction(llm, messages) { heard += it }
        assertEquals("actions start while it is still writing", listOf("click 5 5\n"), heard)
        val (request, body) = requests.single()
        assertEquals("http://127.0.0.1:47113/v1/messages", request.url.toString())
        assertEquals("key", request.header("x-api-key"))
        assertFalse(body.has("tools"))

        // how the bridge says that Claude Code died in the middle: what is there of the reply must not count as one
        val cut = client { Triple(200, "text/event-stream", """data: {"type": "error", "error": {"message": "stopped"}}""") }
        assertThrows(IOException::class.java) { cut.streamAction(llm, messages) {} }

        fun failing(why: String) = client { throw ConnectException("Failed to connect to /127.0.0.1:47113").apply { initCause(IOException(why)) } }
        val closed = failing("connect failed: ECONNREFUSED (Connection refused)")
        assertEquals(R.string.claude_code_closed, assertThrows(ClaudeCodeClosed::class.java) { closed.streamAction(llm, messages) {} }.shown)
        for ((code, shown) in mapOf(401 to R.string.claude_code_refused, 426 to R.string.claude_code_too_old)) {
            val refused = client { Triple(code, "text/plain", "Not logged in") }
            assertEquals(shown, assertThrows(ClaudeCodeClosed::class.java) { refused.streamAction(llm, messages) {} }.shown)
        }
        assertThrows(ConnectException::class.java) { closed.streamAction(llm.copy(url = "http://10.0.0.2:8000/v1"), messages) {} }
        val forbidden = assertThrows(IOException::class.java) { failing("connect failed: EPERM").streamAction(llm, messages) {} }
        assertEquals("opening Termux would not help", "connect failed: EPERM", forbidden.message)
    }

    @Test
    fun fieldsThatTheServerRefusesAreLeftOutAndRemembered() {
        val client = client { body ->
            when {
                body.has("temperature") -> Triple(400, "application/json", """{"error": {"message": "Unsupported value: temperature"}}""")
                body.has("max_tokens") -> Triple(400, "application/json", """{"error": {"message": "Use max_completion_tokens instead"}}""")
                body.optString("reasoning_effort") == "none" -> Triple(400, "application/json", """{"error": {"message": "bad reasoning_effort"}}""")
                else -> Triple(200, "application/json", chat("done \"ok\""))
            }
        }
        val llm = LlmConfig("https://api.openai.com/v1", "m", "key", effort = "none")
        assertEquals("done \"ok\"", client.streamAction(llm, messages) {})
        val accepted = requests.last().second
        assertEquals("low", accepted.getString("reasoning_effort"))
        assertTrue(accepted.has("max_completion_tokens"))

        requests.clear()
        client.streamAction(llm, messages) {}
        assertEquals("the second request is right at once", 1, requests.size)
        assertEquals("Bearer key", requests[0].first.header("Authorization"))
    }

    @Test
    fun anEffortThatTheModelRefusesBecomesTheNextLowerOne() {
        for ((refused, used, tokens) in listOf(
            Triple(setOf("max"), "xhigh", 32000), Triple(setOf("xhigh"), "max", 32000), Triple(setOf("max", "xhigh"), "high", 16000),
            Triple(setOf("max", "xhigh", "high"), "", 16000),
        )) {
            requests.clear()
            val client = client { body ->
                when {
                    body.has("max_tokens") -> Triple(400, "application/json", """{"error": {"message": "Use max_completion_tokens instead"}}""")
                    body.optString("reasoning_effort") in refused ->
                        Triple(400, "application/json", """{"error": {"message": "bad reasoning_effort"}}""")
                    else -> Triple(200, "application/json", chat("{}"))
                }
            }
            val llm = LlmConfig("https://api.openai.com/v1", "m", "key", effort = "max")
            repeat(2) {
                assertEquals("{}", client.reflect(llm, messages))
                assertEquals(used, requests.last().second.optString("reasoning_effort"))
                assertEquals(tokens, requests.last().second.getInt("max_completion_tokens"))
            }
            val refusals = 1 + if (used == "max") 0 else refused.size
            assertEquals("each is refused only once", refusals + 2, requests.size)
        }
    }

    @Test
    fun aChatTemplateThatRefusesTheDeepestEffortsGetsALowerOne() {
        val client = client { body ->
            val effort = body.getJSONObject("chat_template_kwargs").getString("reasoning_effort")
            if (effort == "high") Triple(200, "application/json", chat("{}"))
            else Triple(400, "application/json", """{"error": {"message": "Unsupported reasoning_effort: $effort"}}""")
        }
        assertEquals("{}", client.reflect(LlmConfig("http://10.0.0.2:8000/v1", "m", dialect = "deepseek", effort = "max"), messages))
        assertEquals(3, requests.size)
    }

    @Test
    fun aServerThatDoesNotAllowSoManyTokensGetsFewer() {
        val client = client { body ->
            if (body.getInt("max_tokens") <= 16384) Triple(200, "application/json", chat("{}"))
            else Triple(400, "application/json", """{"error": {"message": "max_tokens is too large, at most 16384 completion tokens"}}""")
        }
        repeat(2) { assertEquals("{}", client.reflect(LlmConfig("https://api.example.com/v1", "m", "key", effort = "max"), messages)) }
        assertEquals(listOf(32000, 16000, 16000), requests.map { it.second.getInt("max_tokens") })
        assertEquals("max", requests.last().second.getString("reasoning_effort"))
    }

    @Test
    fun anAnswerThatRanOutOfTokensIsNotAskedForAgainWithFewer() {
        val client = client { Triple(400, "application/json", """{"error": {"message": "Could not finish the message because max_tokens or model output limit was reached."}}""") }
        repeat(2) {
            assertThrows(IOException::class.java) { client.reflect(LlmConfig("https://api.example.com/v1", "m", "key", effort = "max"), messages) }
        }
        assertEquals(listOf(32000, 32000), requests.map { it.second.getInt("max_tokens") })
    }

    @Test
    fun aRefusalCostsOnlyTheFieldThatItNames() {
        val client = client { body ->
            if (body.getString("reasoning_effort") != "max") Triple(200, "application/json", chat("{}"))
            else Triple(400, "application/json", """{"error": {"message": "Bad JSON body: reasoning_effort: unknown variant max"}}""")
        }
        client.reflect(LlmConfig("https://api.example.com/v1", "m", "key", effort = "max"), messages)
        assertTrue(requests.last().second.has("response_format"))
    }

    @Test
    fun theDeepestEffortsGetMoreRoom() {
        fun tokens(url: String, effort: String, dialect: String = "openai") = LlmConfig(url, "m", "key", dialect, effort).let {
            listOf(OpenAICompatibleClient.actionPayload(it, messages), OpenAICompatibleClient.reflectPayload(it, messages))
                .map { sent -> sent.getInt("max_tokens") }
        }
        for (effort in listOf("xhigh", "max")) {
            assertEquals(listOf(64000, 64000), tokens("https://api.anthropic.com/v1", effort))
            assertEquals(listOf(32000, 32000), tokens("https://api.openai.com/v1", effort))
        }
        assertEquals(listOf(32000, 16000), tokens("https://api.anthropic.com/v1", "high"))
        assertEquals(listOf(16000, 6144), tokens("https://api.openai.com/v1", "high"))
        assertEquals("the user's own server", tokens("http://10.0.0.2:8000/v1", "high", "qwen4"), tokens("http://10.0.0.2:8000/v1", "max", "qwen4"))
    }

    @Test
    fun anErrorThatIsNotAboutAFieldIsReportedWithoutTheKey() {
        val client = client { Triple(401, "application/json", """{"error": {"message": "Incorrect API key: sk-123"}}""") }
        val error = assertThrows(IOException::class.java) { client.reflect(LlmConfig("https://api.openai.com/v1", "m", "sk-123"), messages) }
        assertEquals("Incorrect API key: ***", error.message)
        assertEquals(1, requests.size)
    }

    @Test
    fun claudeIsAskedThroughItsMessagesApi() {
        val events = listOf(
            """{"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "click 9 9\n"}}""",
            """{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "I will search."}}""",
            """{"type": "content_block_start", "content_block": {"type": "server_tool_use"}}""",
            """{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "click 5 "}}""",
            """{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "6"}}""",
            """{"type": "message_delta", "delta": {"stop_reason": "end_turn"}}""",
        )
        val client = client { Triple(200, "text/event-stream", events.joinToString("") { "event: x\ndata: $it\n\n" }) }
        val llm = LlmConfig("https://api.anthropic.com/v1", "claude-opus-5-6", "key", effort = "high", webSearch = true)
        val pieces = mutableListOf<String>()
        assertEquals("I will search.\nclick 5 6", client.streamAction(llm, messages) { pieces += it })
        assertEquals("it is shown while it streams", 4, pieces.size)

        val (request, body) = requests.single()
        assertEquals("https://api.anthropic.com/v1/messages", request.url.toString())
        assertEquals("key", request.header("x-api-key"))
        assertEquals(null, request.header("Authorization"))
        assertEquals("high", body.getJSONObject("output_config").getString("effort"))
        assertTrue(body.getJSONArray("system").getJSONObject(0).getString("text").startsWith("Be brief."))
        assertEquals(1, body.getJSONArray("messages").length())
        val image = body.getJSONArray("messages").getJSONObject(0).getJSONArray("content").getJSONObject(1).getJSONObject("source")
        assertEquals("image/jpeg" to "QUJD", image.getString("media_type") to image.getString("data"))
        assertEquals("web_search", body.getJSONArray("tools").getJSONObject(0).getString("name"))
        for (field in listOf("temperature", "reasoning_effort", "stream_options", "response_format")) assertFalse(field, body.has(field))
    }

    @Test
    fun claudeTellsTheTitlesOfItsThoughtsUntilAModelRefusesThat() {
        val events = listOf(
            """{"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "Finding the""" + " button\\nChecking it\"}}",
            """{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "click 5 6"}}""",
        )
        val client = client { body ->
            if (body.getString("model") == "old" && body.has("thinking")) Triple(400, "application/json", """{"error": {"message": "thinking.display: unknown"}}""")
            else Triple(200, "text/event-stream", events.joinToString("") { "data: $it\n\n" })
        }
        val thoughts = mutableListOf<String>()
        val llm = LlmConfig("https://api.anthropic.com/v1", "claude-opus-5-6", "key", effort = "high")
        assertEquals("click 5 6", client.streamAction(llm, messages, { thoughts += it }) {})
        assertEquals(listOf("Finding the button", "Checking it"), thoughts)
        assertEquals("titles", requests[0].second.getJSONObject("thinking").getString("display"))
        assertEquals("thinking-display-titles-2026-12-01", requests[0].first.header("anthropic-beta"))
        client.streamAction(llm, messages) {}
        assertFalse("nobody wants to see them", requests[1].second.has("thinking"))
        client.streamAction(llm.copy(model = "old"), messages, {}) {}
        assertEquals(listOf(true, false), requests.drop(2).map { it.second.has("thinking") })
        assertEquals("it keeps its effort", "high", requests.last().second.getJSONObject("output_config").getString("effort"))
    }

    @Test
    fun theLeastEffortAsksClaudeInWordsToHardlyThink() {
        val s = AgentSettings(listOf("claude-sonnet-5-6", "claude-opus-5-6").map { LlmProfile(it, it, "https://api.anthropic.com/v1", it, effort = "none") })
        val (sonnet, opus) = s.profiles.map { s.config(it) }
        assertEquals(EFFORTS, sonnet.efforts)
        assertEquals("it cannot be turned off", "low", opus.efforts.first())
        val talk = JSONArray().put(JSONObject().put("role", "system").put("content", "RULES" + SavedNotes.HEADER + "- M1")).put(messages.get(0))
        fun system(llm: LlmConfig) = OpenAICompatibleClient.actionPayload(llm, talk).getJSONArray("messages").getJSONObject(0).getString("content")
        assertTrue(system(sonnet), Regex("RULES\\s+## Thinking\\s+Hardly think.*\\s+## Saved notes[\\s\\S]*- M1").matches(system(sonnet)))
        assertFalse("Hardly think" in system(opus))
        assertFalse("only the profile itself can ask for it", "Hardly think" in system(s.config(s.profiles[0].copy(effort = "low")).copy(effort = "none")))
    }

    @Test
    fun aRefusalIsAnErrorAndNotAShortAnswer() {
        val refusal = """data: {"type": "message_delta", "delta": {"stop_reason": "refusal"}}"""
        val client = client { Triple(200, "text/event-stream", "$refusal\n\n") }
        assertThrows(IOException::class.java) { client.streamAction(LlmConfig("https://api.anthropic.com/v1", "claude-opus-5-6"), messages) {} }
    }

    @Test
    fun aReplyThatRanOutOfRoomSaysSoAtItsEnd() {
        for ((url, events) in listOf(
            "https://api.anthropic.com/v1" to listOf(
                """{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "click 5"}}""", """{"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}"""),
            "https://api.openai.com/v1" to listOf("""{"choices": [{"delta": {"content": "click 5"}}]}""", """{"choices": [{"delta": {}, "finish_reason": "length"}]}"""),
        )) for (effort in listOf("none", "low")) {
            val pieces = mutableListOf<String>()
            val client = client { Triple(200, "text/event-stream", events.joinToString("") { "data: $it\n\n" }) }
            assertEquals("click 5", client.streamAction(LlmConfig(url, "m", effort = effort), messages) { pieces += it })
            assertEquals("$url $effort", listOf("click 5", CUT_OFF), pieces)
        }
    }

    @Test
    fun aThoughtWrittenAsTextIsNeverCarriedOut() {
        val client = client { Triple(200, "application/json", chat("<think>\nclick 5 5\n</think>\nclick 7 7")) }
        val pieces = mutableListOf<String>()
        client.streamAction(LlmConfig("http://10.0.0.2:8000/v1", "m", dialect = "deepseek", effort = "low"), messages) { pieces += it }
        assertEquals("click 7 7", pieces.joinToString("").trim())
        assertTrue(requests[0].second.getJSONObject("chat_template_kwargs").getBoolean("enable_thinking"))
    }
}
