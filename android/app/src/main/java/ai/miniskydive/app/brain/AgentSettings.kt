package ai.miniskydive.app.brain

import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

/** The desktop app's address for the Claude Code on the same machine. Here that is the one in Termux, behind termux/bridge.py. */
const val CLAUDE_CODE = "claude-code://local"
// shortcut: another app could listen there while Termux is closed, and be sent the screen; have the bridge prove that it knows the key if that ever matters.
const val CLAUDE_CODE_PORT = 47113
private const val CLAUDE_CODE_BRIDGE = "http://127.0.0.1:$CLAUDE_CODE_PORT/v1"

val EFFORTS = listOf("none", "low", "medium", "high", "xhigh", "max")

/** `model` blank = the user picks from the server's own list; it must accept images. */
data class Preset(
    val label: String,
    val url: String,
    val model: String = "",
    val keyUrl: String = "",
    val dialect: String = "openai",
)

val PRESETS = listOf(
    Preset("OpenAI", "https://api.openai.com/v1", "gpt-6-luna", "https://platform.openai.com/api-keys"),
    Preset("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.8-flash", "https://aistudio.google.com/apikey"),
    Preset("Anthropic Claude", "https://api.anthropic.com/v1", "claude-opus-5-6", "https://platform.claude.com/settings/keys"),
    Preset("Claude Code (Termux)", CLAUDE_CODE, "sonnet"), // signed in by itself, so no key
    Preset("OpenRouter", "https://openrouter.ai/api/v1", "", "https://openrouter.ai/keys"),
    Preset("Groq", "https://api.groq.com/openai/v1", "", "https://console.groq.com/keys"),
    Preset("DeepSeek", "https://api.deepseek.com/v1", "", "https://platform.deepseek.com/api_keys"),
    Preset("Mistral AI", "https://api.mistral.ai/v1", "mistral-small-latest", "https://console.mistral.ai/api-keys"),
    Preset("xAI Grok", "https://api.x.ai/v1", "", "https://console.x.ai"),
    // These run on the user's computer. The address cannot be guessed, and saving is refused until it is filled in.
    Preset("Ollama (PC)", "http://:11434/v1"),
    Preset("LM Studio (PC)", "http://:1234/v1"),
    Preset("vLLM / SGLang (PC)", "http://:8000/v1", dialect = "deepseek"),
)

/** One saved AI. Its key is kept apart, in [AgentSettings.keys]. */
data class LlmProfile(
    val id: String = UUID.randomUUID().toString().take(8),
    val name: String,
    val url: String,
    val model: String,
    val dialect: String = "openai",
    val effort: String = "low",
    val webSearch: Boolean = false,
    val instructions: String = "",
)

/** A profile together with its key: all it takes to call its model. */
data class LlmConfig(
    val url: String,
    val model: String,
    val key: String = "",
    val dialect: String = "openai",
    val effort: String = "low",
    val webSearch: Boolean = false,
    val instructions: String = "",
) {
    val isClaudeCode get() = isClaudeCode(url)
    val isClaude get() = isClaudeCode || urlOrigin(url) == "https://api.anthropic.com:443"
    val isGemini get() = "generativelanguage.googleapis.com" in url.lowercase()
    val searchesWeb get() = webSearch && isClaude && !isClaudeCode
}

data class AgentSettings(
    val profiles: List<LlmProfile> = listOf(LlmProfile(name = PRESETS[0].label, url = PRESETS[0].url, model = PRESETS[0].model)),
    val actingId: String = "", // unknown = the first one
    val planningId: String = "", // unknown = the same as the acting one
    /** "profile id@server", "server" and "asr@server" -> key. A key was saved for one server and never goes to another. */
    val keys: Map<String, String> = emptyMap(),
    val deepMode: Boolean = false,
    val commonInstructions: String = "",
    val asrMode: String = "local", // "local" (bundled offline SenseVoice) | "remote" (OpenAI-compatible ASR)
    val asrEndpoint: String = "https://api.siliconflow.cn/v1/audio/transcriptions",
    val asrModel: String = "FunAudioLLM/SenseVoiceSmall",
    val wakeEnabled: Boolean = true,
    val wakeWords: List<String> = DEFAULT_WAKE_WORDS,
    val idleTimeoutS: Double = 30.0,
    val autoStandby: Boolean = true,
    val keepRequests: Boolean = false,
    val routeMinActions: Int = 3,
    val routeMaxMb: Int = 10,
    val showThoughts: Boolean = true,
) {
    val actingProfile get() = profiles.firstOrNull { it.id == actingId } ?: profiles.first()
    val planningProfile get() = profiles.firstOrNull { it.id == planningId } ?: actingProfile
    val acting get() = config(actingProfile)
    val planning get() = config(planningProfile)

    fun keyOf(profile: LlmProfile): String {
        val origin = urlOrigin(profile.url)
        return if (origin.isEmpty()) "" else keys["${profile.id}@$origin"] ?: keys[origin].orEmpty()
    }

    fun asrKey(): String {
        val origin = urlOrigin(OpenAICompatibleClient.resolveAudioTranscriptionsUrl(asrEndpoint))
        return if (origin.isEmpty()) "" else keys["asr@$origin"] ?: keys[origin].orEmpty()
    }

    fun withKey(profile: LlmProfile, key: String): AgentSettings {
        val origin = urlOrigin(profile.url)
        return if (origin.isEmpty() || key.isEmpty()) this else copy(keys = keys + mapOf("${profile.id}@$origin" to key, origin to key))
    }

    fun withAsrKey(key: String): AgentSettings {
        val origin = urlOrigin(OpenAICompatibleClient.resolveAudioTranscriptionsUrl(asrEndpoint))
        return if (origin.isEmpty() || key.isEmpty()) this else copy(keys = keys + ("asr@$origin" to key))
    }

    /** Also forgets the profile's key, and the server's when no other profile uses that server. */
    fun without(profile: LlmProfile): AgentSettings {
        val rest = profiles - profile
        val origin = urlOrigin(profile.url)
        val unused = if (rest.none { urlOrigin(it.url) == origin }) origin else null
        return copy(profiles = rest, keys = keys.filterKeys { it != unused && !it.startsWith("${profile.id}@") })
    }

    fun config(profile: LlmProfile, key: String = keyOf(profile)) =
        profile.run { LlmConfig(url, model, key, dialect, effort, webSearch, instructions) }

    /** The lists show only names, so two profiles must not share one. */
    fun freeName(wanted: String, exceptId: String = ""): String {
        val taken = profiles.filter { it.id != exceptId }.map { it.name }
        return (sequenceOf(wanted) + generateSequence(2) { it + 1 }.map { "$wanted $it" }).first { it !in taken }
    }

    companion object {
        // The variants are what the speech recognition writes when the soft "h" is lost in noise.
        val DEFAULT_WAKE_WORDS = listOf("헤이 스카이", "페이 스카이", "케이 스카이", "에이 스카이", "hey sky")
        private val COMMAS = Regex("[,，、]")

        fun parseWakeWords(text: String): List<String> =
            text.split(COMMAS).map { it.trim() }.filter { word -> word.any { it.isLetterOrDigit() } }
    }
}

fun isClaudeCode(url: String) = url.trim().startsWith("claude-code:", ignoreCase = true)

/** The address that requests go to, without characters that cannot be in one. */
fun serverUrl(url: String): String = if (isClaudeCode(url)) CLAUDE_CODE_BRIDGE else AppPreferences.sanitizeAsciiField(url)

/** The server a saved key belongs to, read by the same parser that sends the request. "" when it cannot be read. */
fun urlOrigin(url: String): String {
    val clean = serverUrl(url)
    val http = if (clean.startsWith("ws", ignoreCase = true)) "http" + clean.drop(2) else clean // wss://host is the same server
    return http.toHttpUrlOrNull()?.run { "$scheme://$host:$port" }.orEmpty()
}

/** The format of the Windows app's exported file, so one opens in the other. Also how the settings are stored here. */
object SettingsFile {
    private const val APP = "MiniSkydive"
    private val REALTIME = setOf("openai_realtime", "gemini_live")
    private val WORD = Regex("\\w+")
    private val WORD_OR_BLANK = Regex("\\w*")
    private val SWITCH = Regex("[01]")
    private val ANY = Regex(".*", RegexOption.DOT_MATCHES_ALL)

    private val PROFILE = mapOf(
        "id" to WORD, "name" to ANY, "dialect" to WORD_OR_BLANK, "url" to ANY, "model" to ANY,
        "effort" to WORD_OR_BLANK, "web_search" to SWITCH, "instructions" to ANY,
    )
    private val FORM = mapOf(
        "fast_profile" to WORD_OR_BLANK, "planner_profile" to WORD_OR_BLANK, "agent_mode" to Regex("normal|deep"),
        "common_instructions" to ANY, "asr_mode" to WORD_OR_BLANK, "asr_endpoint" to ANY, "asr_model" to ANY,
        "asr_api_key" to ANY, "wake_enabled" to SWITCH, "wake_words" to ANY,
        "wake_idle" to Regex("\\d{1,4}(\\.\\d+)?"), "wake_standby" to SWITCH,
    )

    fun write(s: AgentSettings, withKeys: Boolean): JSONObject {
        val settings = JSONObject()
            .put("fast_profile", s.actingProfile.id)
            .put("planner_profile", if (s.planningProfile == s.actingProfile) "" else s.planningProfile.id)
            .put("agent_mode", if (s.deepMode) "deep" else "normal")
            .put("common_instructions", s.commonInstructions)
            .put("asr_mode", if (s.asrMode == "remote") "http" else "local")
            .put("asr_endpoint", s.asrEndpoint)
            .put("asr_model", s.asrModel)
            .put("wake_enabled", switch(s.wakeEnabled))
            .put("wake_words", s.wakeWords.joinToString(", "))
            .put("wake_idle", s.idleTimeoutS.toString().removeSuffix(".0"))
            .put("wake_standby", switch(s.autoStandby))
            .put("keep_requests", s.keepRequests)
            .put("route_min_actions", s.routeMinActions)
            .put("route_max_mb", s.routeMaxMb)
            .put("show_thoughts", s.showThoughts)
        if (withKeys) settings.put("asr_api_key", s.asrKey())
        val profiles = JSONArray()
        for (p in s.profiles) {
            val o = JSONObject()
                .put("id", p.id).put("name", p.name).put("dialect", p.dialect).put("url", p.url).put("model", p.model)
                .put("effort", p.effort).put("web_search", switch(p.webSearch)).put("instructions", p.instructions)
            if (withKeys) o.put("token", s.keyOf(p))
            profiles.put(o)
        }
        return JSONObject().put("app", APP).put("settings", settings).put("profiles", profiles)
    }

    /**
     * The settings in a file that anyone may have written, over those in [current]. The Int is how many realtime
     * profiles were left out: they need a live socket that this app does not have.
     * @throws IllegalArgumentException when anything in it does not fit
     */
    fun read(text: String, current: AgentSettings): Pair<AgentSettings, Int> {
        val data = try {
            JSONObject(text.removePrefix("\uFEFF"))
        } catch (e: org.json.JSONException) {
            throw IllegalArgumentException("not JSON", e)
        }
        require(data.opt("app") == APP) { "not a MiniSkydive settings file" }
        val f = requireNotNull(data.optJSONObject("settings")) { "no settings" }
        val list = requireNotNull(data.optJSONArray("profiles")) { "no profiles" }
        for ((key, pattern) in FORM) if (f.has(key)) check(f, key, pattern)
        for (key in listOf("keep_requests", "show_thoughts")) require(!f.has(key) || f.get(key) is Boolean) { "bad $key" }
        for (key in listOf("route_min_actions", "route_max_mb")) require(!f.has(key) || f.get(key) is Int) { "bad $key" }

        val all = (0 until list.length()).map { requireNotNull(list.optJSONObject(it)) { "bad profile" } }
        for (p in all) {
            for ((key, pattern) in PROFILE) check(p, key, pattern)
            if (p.has("token")) check(p, "token", ANY)
        }
        require(all.map { it.getString("id") }.toSet().size == all.size) { "two profiles with one id" }
        val usable = all.filter { it.getString("dialect") !in REALTIME }
        require(usable.isNotEmpty()) { "no usable profile" }

        fun text(key: String, old: String) = if (f.has(key)) f.getString(key) else old
        var s = current.copy(
            profiles = emptyList(),
            actingId = text("fast_profile", ""),
            planningId = text("planner_profile", ""),
            deepMode = text("agent_mode", if (current.deepMode) "deep" else "normal") == "deep",
            commonInstructions = text("common_instructions", current.commonInstructions),
            asrMode = if (text("asr_mode", current.asrMode) in setOf("http", "remote")) "remote" else "local",
            asrEndpoint = text("asr_endpoint", current.asrEndpoint),
            asrModel = text("asr_model", current.asrModel),
            wakeEnabled = text("wake_enabled", switch(current.wakeEnabled)) == "1",
            wakeWords = if (f.has("wake_words")) AgentSettings.parseWakeWords(f.getString("wake_words")).ifEmpty { current.wakeWords } else current.wakeWords,
            idleTimeoutS = text("wake_idle", current.idleTimeoutS.toString()).toDouble(),
            autoStandby = text("wake_standby", switch(current.autoStandby)) == "1",
            keepRequests = f.optBoolean("keep_requests", current.keepRequests),
            routeMinActions = f.optInt("route_min_actions", current.routeMinActions).coerceAtLeast(1),
            routeMaxMb = f.optInt("route_max_mb", current.routeMaxMb).coerceIn(1, 100),
            showThoughts = f.optBoolean("show_thoughts", current.showThoughts),
        )
        for (p in usable) {
            val url = p.getString("url")
            val profile = LlmProfile(
                id = p.getString("id"),
                name = s.freeName(p.getString("name").ifBlank { defaultName(url) }),
                url = url,
                model = p.getString("model"),
                dialect = p.getString("dialect"),
                effort = p.getString("effort").takeIf { it in EFFORTS } ?: "low",
                webSearch = p.getString("web_search") == "1",
                instructions = p.getString("instructions"),
            )
            s = s.copy(profiles = s.profiles + profile).withKey(profile, AppPreferences.sanitizeAsciiField(p.optString("token")))
        }
        return s.withAsrKey(AppPreferences.sanitizeAsciiField(f.optString("asr_api_key"))) to all.size - usable.size
    }

    /** The provider's name, else the server's. */
    fun defaultName(url: String): String =
        PRESETS.firstOrNull { it.url == url.trim().trimEnd('/') }?.label
            ?: urlOrigin(url).substringAfter("://").substringBeforeLast(':').ifEmpty { "AI" }

    private fun switch(on: Boolean) = if (on) "1" else "0"

    private fun check(o: JSONObject, key: String, pattern: Regex) {
        val value = o.opt(key)
        require(value is String && pattern.matches(value)) { "bad $key" }
    }
}
