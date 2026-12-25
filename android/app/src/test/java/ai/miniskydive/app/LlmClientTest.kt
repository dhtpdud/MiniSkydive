package ai.miniskydive.app

import ai.miniskydive.app.brain.LlmConfig
import ai.miniskydive.app.brain.OpenAICompatibleClient
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import okio.Buffer
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException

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
    fun aRefusalIsAnErrorAndNotAShortAnswer() {
        val refusal = """data: {"type": "message_delta", "delta": {"stop_reason": "refusal"}}"""
        val client = client { Triple(200, "text/event-stream", "$refusal\n\n") }
        assertThrows(IOException::class.java) { client.streamAction(LlmConfig("https://api.anthropic.com/v1", "claude-opus-5-6"), messages) {} }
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
