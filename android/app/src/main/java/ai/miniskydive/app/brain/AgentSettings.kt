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
    Preset("OpenAI Realtime", "wss://api.openai.com/v1/realtime", "gpt-realtime-2.1", "https://platform.openai.com/api-keys", "openai_realtime"),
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
    val thinksLeast: Boolean = false, // asked in words to hardly think
) {
    val isClaudeCode get() = isClaudeCode(url)
    val isClaude get() = isClaudeCode || urlOrigin(url) == "https://api.anthropic.com:443"
    val isGemini get() = "generativelanguage.googleapis.com" in url.lowercase()

    /** Answers over a socket. The address alone tells it, so that a new address is enough to leave it. */
    val isRealtime get() = SOCKET.containsMatchIn(url.trim())
    val searchesWeb get() = webSearch && isClaude && !isClaudeCode

    /** No Claude can turn thinking off, but it can be asked to hardly think. Only Sonnet 5.6 was tried. */
    val canThinkLeast get() = isClaude && "sonnet-5-6" in model.lowercase()

    /** Those that the effort can be set to. Claude and Gemini cannot turn thinking off. */
    val efforts get() = if ((isClaude || isGemini) && !canThinkLeast) EFFORTS.drop(1) else EFFORTS
}

/** Which AIs work, how they do it together, and by which instructions. In the settings file, as in the desktop app, it is a "mode". */
data class AgentProfile(
    val id: String = UUID.randomUUID().toString().take(8),
    val name: String = "", // blank until [AgentSettings.named]
    val deep: Boolean = false, // the acting model alone
    val actingId: String = "", // unknown = the first one
    val planningId: String = "", // unknown = the same as the acting one
    val useFor: String = "", // the default agent gives jobs to the others by it
    val instructions: String = "",
)

data class AgentSettings(
    val profiles: List<LlmProfile> = listOf(LlmProfile(name = PRESETS[0].label, url = PRESETS[0].url, model = PRESETS[0].model)),
    val agents: List<AgentProfile> = firstAgents(),
    val agentId: String = "", // the one that the user talks to, unknown = the first one
    /** "profile id@server", "server" and "asr@server" -> key. A key was saved for one server and never goes to another. */
    val keys: Map<String, String> = emptyMap(),
    val asrMode: String = "local", // "local" (bundled offline SenseVoice) | "remote" (OpenAI-compatible ASR)
    val asrEndpoint: String = "https://api.siliconflow.cn/v1/audio/transcriptions",
    val asrModel: String = "FunAudioLLM/SenseVoiceSmall",
    val wakeEnabled: Boolean = true,
    val wakeWords: List<String> = DEFAULT_WAKE_WORDS,
    val idleTimeoutS: Double = 30.0,
    val autoStandby: Boolean = false,
    val keepRequests: Boolean = false,
    val routeMinActions: Int = 3,
    val routeMaxMb: Int = 10,
    val historyDays: Int = 0, // 0 = kept for good
    val showThoughts: Boolean = true,
    val maxAgents: Int = 3, // sub-agents at work at once, 0 = none; a PC may have more than AgentTeam allows here
    val captions: Boolean = true, // what was heard, and short answers
    val touchMarks: Boolean = true,
    val ignoreSpeaker: Boolean = false,
    val captureMaxEdge: Int = 1280,
    val jpegQuality: Int = 62,
    val language: String = "auto", // of the app's own texts
    val theme: String = "auto",
) {
    val agent get() = agents.firstOrNull { it.id == agentId } ?: agents.first()
    val deepMode get() = agent.deep
    val commonInstructions get() = agent.instructions
    val actingProfile get() = actingOf(agent)
    val planningProfile get() = planningOf(agent)
    val acting get() = config(actingProfile)
    val planning get() = config(planningProfile)

    fun actingOf(agent: AgentProfile) = profiles.firstOrNull { it.id == agent.actingId } ?: profiles.first()

    fun planningOf(agent: AgentProfile) = profiles.firstOrNull { !agent.deep && it.id == agent.planningId } ?: actingOf(agent)

    /** A profile at work without a readable address or a model. The others may wait unfinished, as in the desktop app. */
    val unfinished get() = listOf(actingProfile, planningProfile).firstOrNull { urlOrigin(it.url).isEmpty() || it.model.isBlank() }

    /** One that some agent works with, first of all the default one. */
    val claudeCodeInUse get() = (listOf(agent) + agents).flatMap { listOf(actingOf(it), planningOf(it)) }.firstOrNull { isClaudeCode(it.url) }

    fun keyOf(profile: LlmProfile): String {
        val origin = urlOrigin(profile.url)
        return if (origin.isEmpty()) "" else keys["${profile.id}@$origin"].takeIf { !isClaudeCode(profile.url) } ?: keys[origin].orEmpty()
    }

    fun asrKey(): String {
        val origin = urlOrigin(OpenAICompatibleClient.resolveAudioTranscriptionsUrl(asrEndpoint))
        return if (origin.isEmpty()) "" else keys["asr@$origin"] ?: keys[origin].orEmpty()
    }

    fun withKey(profile: LlmProfile, key: String): AgentSettings {
        val origin = urlOrigin(profile.url)
        if (origin.isEmpty() || key.isEmpty()) return this
        // There is one bridge in Termux, with one key for all profiles.
        return copy(keys = keys + if (isClaudeCode(profile.url)) mapOf(origin to key) else mapOf("${profile.id}@$origin" to key, origin to key))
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
        profile.run { LlmConfig(url, model, key, dialect, effort, webSearch, instructions) }.let { it.copy(thinksLeast = it.effort == "none" && it.canThinkLeast) }

    /** The lists show only names, so two profiles must not share one. */
    fun freeName(wanted: String, exceptId: String = "") = free(wanted, profiles.filter { it.id != exceptId }.map { it.name })

    fun freeAgentName(wanted: String, exceptId: String = "") = free(wanted, agents.filter { it.id != exceptId }.map { it.name })

    /** Every agent with a name of its own: [normal] or [deep] where there was none. */
    fun named(normal: String, deep: String) = agents.fold(copy(agents = emptyList())) { s, a ->
        s.copy(agents = s.agents + a.copy(name = s.freeAgentName(a.name.ifBlank { if (a.deep) deep else normal })))
    }

    companion object {
        /** For someone who had none yet: one for each of the two modes there were then. In the deep one the planner did it all. */
        fun firstAgents(actingId: String = "", planningId: String = "", instructions: String = "") = listOf(
            AgentProfile("normal", actingId = actingId, planningId = planningId, instructions = instructions),
            AgentProfile("deep", deep = true, actingId = planningId.ifEmpty { actingId }, instructions = instructions),
        )

        private fun free(wanted: String, taken: List<String>) =
            (sequenceOf(wanted) + generateSequence(2) { it + 1 }.map { "$wanted $it" }).first { it !in taken }

        // The variants are what the speech recognition writes when the soft "h" is lost in noise.
        val DEFAULT_WAKE_WORDS = listOf("헤이 스카이", "페이 스카이", "케이 스카이", "에이 스카이", "hey sky")
        private val COMMAS = Regex("[,，、]")

        fun parseWakeWords(text: String): List<String> =
            text.split(COMMAS).map { it.trim() }.filter { word -> word.any { it.isLetterOrDigit() } }
    }
}

fun isClaudeCode(url: String) = url.trim().startsWith("claude-code:", ignoreCase = true)

private val SOCKET = Regex("^ws(?=s?://)", RegexOption.IGNORE_CASE)

/** The address that requests go to, without characters that cannot be in one. wss://host is the server https://host. */
fun serverUrl(url: String): String = if (isClaudeCode(url)) CLAUDE_CODE_BRIDGE else AppPreferences.sanitizeAsciiField(url).replace(SOCKET, "http")

/** The server a saved key belongs to, read by the same parser that sends the request. "" when it cannot be read. */
fun urlOrigin(url: String): String = serverUrl(url).toHttpUrlOrNull()?.run { "$scheme://$host:$port" }.orEmpty()

/** The app's own texts, besides "auto". */
val LANGUAGES = listOf("en", "ko", "zh-CN")

/** The format of the Windows app's exported file, so one opens in the other. Also how the settings are stored here. */
object SettingsFile {
    private const val APP = "MiniSkydive"
    private val WORD = Regex("\\w+")
    private val WORD_OR_BLANK = Regex("\\w*")
    private val SWITCH = Regex("[01]")
    private val ANY = Regex(".*", RegexOption.DOT_MATCHES_ALL)
    private val ON_THIS_PC = Regex("^(Claude Code) \\(this PC\\)") // the desktop's preset for the same address

    private val PROFILE = mapOf(
        "id" to WORD, "name" to ANY, "dialect" to WORD_OR_BLANK, "url" to ANY, "model" to ANY,
        "effort" to WORD_OR_BLANK, "web_search" to SWITCH, "instructions" to ANY,
    )
    private val METHOD = Regex("normal|deep")
    private val AGENT = mapOf(
        "id" to WORD, "mode_name" to ANY, "agent_mode" to METHOD, "fast_profile" to WORD_OR_BLANK, "planner_profile" to WORD_OR_BLANK,
        "use_for" to ANY, "common_instructions" to ANY,
    )
    private val FORM = mapOf(
        "mode" to WORD_OR_BLANK, "fast_profile" to WORD_OR_BLANK, "planner_profile" to WORD_OR_BLANK, "agent_mode" to METHOD,
        "common_instructions" to ANY, "asr_mode" to WORD_OR_BLANK, "asr_endpoint" to ANY, "asr_model" to ANY,
        "asr_api_key" to ANY, "wake_enabled" to SWITCH, "wake_words" to ANY,
        "wake_idle" to Regex("\\d{1,4}(\\.\\d+)?"), "wake_standby" to SWITCH, "capture_max_edge" to ANY, "capture_jpeg_quality" to ANY,
        "max_agents" to Regex("[0-9]{0,2}"), "theme" to Regex("auto|light|dark|glass"), "ui_language" to Regex("[\\w-]+"),
    )
    private val SWITCHES = listOf("keep_requests", "show_thoughts", "route_replies_to_captions", "virtual_cursor", "ignore_speaker")
    val CAPTURE_EDGES = 640..3840
    val JPEG_QUALITIES = 30..95

    fun write(s: AgentSettings, withKeys: Boolean): JSONObject {
        fun JSONObject.putAgent(a: AgentProfile) = this
            .put("fast_profile", s.actingOf(a).id)
            .put("planner_profile", if (s.planningOf(a).id == a.planningId) a.planningId else "")
            .put("agent_mode", if (a.deep) "deep" else "normal")
            .put("common_instructions", a.instructions)
        val settings = JSONObject()
            .put("mode", s.agent.id)
            .putAgent(s.agent) // all that older versions know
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
            .put("history_days", s.historyDays)
            .put("show_thoughts", s.showThoughts)
            .put("max_agents", s.maxAgents.toString())
            .put("route_replies_to_captions", s.captions)
            .put("virtual_cursor", s.touchMarks)
            .put("ignore_speaker", s.ignoreSpeaker) // the desktop app chooses an output device instead, and knows no such key
            .put("capture_max_edge", s.captureMaxEdge.toString())
            .put("capture_jpeg_quality", s.jpegQuality.toString())
            .put("ui_language", s.language)
            .put("theme", s.theme)
        if (withKeys) settings.put("asr_api_key", s.asrKey())
        val profiles = JSONArray()
        for (p in s.profiles) {
            val o = JSONObject()
                .put("id", p.id).put("name", p.name).put("dialect", p.dialect).put("url", p.url).put("model", p.model)
                .put("effort", p.effort).put("web_search", switch(p.webSearch)).put("instructions", p.instructions)
            if (withKeys) o.put("token", if (isClaudeCode(p.url)) "" else s.keyOf(p)) // the one for Termux is of no use elsewhere
            profiles.put(o)
        }
        val agents = JSONArray(s.agents.map { JSONObject().put("id", it.id).put("mode_name", it.name).put("use_for", it.useFor).putAgent(it) })
        return JSONObject().put("app", APP).put("settings", settings).put("profiles", profiles).put("modes", agents)
    }

    /**
     * The settings in a file that anyone may have written, over those in [current]. The Int is how many profiles
     * for Gemini Live were left out, and the agents that act with them: its models answer in sound only, and actions have to be read.
     * If all are, the current ones stay. Agents without a name in the file have none yet, see [AgentSettings.named].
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
        for (key in SWITCHES) require(!f.has(key) || f.get(key) is Boolean) { "bad $key" }
        for (key in listOf("route_min_actions", "route_max_mb", "history_days")) require(!f.has(key) || f.get(key) is Int) { "bad $key" }

        fun objects(array: JSONArray) = (0 until array.length()).map { requireNotNull(array.optJSONObject(it)) { "bad profile" } }
        val all = objects(list)
        for (p in all) {
            for ((key, pattern) in PROFILE) check(p, key, pattern)
            if (p.has("token")) check(p, "token", ANY)
        }
        require(all.map { it.getString("id") }.toSet().size == all.size) { "two profiles with one id" }
        require(all.isNotEmpty()) { "no profiles" }
        val usable = all.filter { it.getString("dialect") != "gemini_live" }
        val keep = usable.isEmpty()
        val modes = if (data.has("modes")) objects(requireNotNull(data.optJSONArray("modes")) { "bad modes" }) else emptyList()
        for (m in modes) for ((key, pattern) in AGENT) check(m, key, pattern)
        require(modes.map { it.getString("id") }.toSet().size == modes.size) { "two agents with one id" }

        fun text(key: String, old: String) = if (f.has(key)) f.getString(key) else old
        val ids = usable.map { it.getString("id") }
        val leftOut = all.map { it.getString("id") } - ids.toSet()
        val agents = modes.filter { it.getString("fast_profile") !in leftOut }.map {
            AgentProfile(
                id = it.getString("id"),
                name = it.getString("mode_name").trim(),
                deep = it.getString("agent_mode") == "deep",
                actingId = it.getString("fast_profile"),
                planningId = it.getString("planner_profile"),
                useFor = it.getString("use_for"),
                instructions = it.getString("common_instructions"),
            )
        }
        var s = current.copy(
            profiles = if (keep) current.profiles else emptyList(),
            agents = if (keep) current.agents else agents.ifEmpty { // from an older version
                fun known(key: String) = text(key, "").takeIf { it in ids }.orEmpty()
                AgentSettings.firstAgents(known("fast_profile"), known("planner_profile"), text("common_instructions", current.commonInstructions))
            },
            agentId = when {
                keep -> current.agentId
                agents.isEmpty() -> text("agent_mode", if (current.deepMode) "deep" else "normal")
                else -> text("mode", "")
            },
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
            historyDays = f.optInt("history_days", current.historyDays).coerceIn(0, 3650),
            showThoughts = f.optBoolean("show_thoughts", current.showThoughts),
            maxAgents = text("max_agents", "").toIntOrNull() ?: current.maxAgents,
            captions = f.optBoolean("route_replies_to_captions", current.captions),
            touchMarks = f.optBoolean("virtual_cursor", current.touchMarks),
            ignoreSpeaker = f.optBoolean("ignore_speaker", current.ignoreSpeaker),
            // Blank where the desktop app did not know them.
            captureMaxEdge = text("capture_max_edge", "").toIntOrNull()?.coerceIn(CAPTURE_EDGES) ?: current.captureMaxEdge,
            jpegQuality = text("capture_jpeg_quality", "").toIntOrNull()?.coerceIn(JPEG_QUALITIES) ?: current.jpegQuality,
            language = text("ui_language", current.language).takeIf { it in LANGUAGES } ?: "auto",
            theme = text("theme", current.theme),
        )
        for (p in usable) {
            val url = p.getString("url").let { if (p.getString("dialect") == "openai_realtime") it.replace(Regex("^http"), "ws") else it }
            val profile = LlmProfile(
                id = p.getString("id"),
                name = s.freeName(p.getString("name").replace(ON_THIS_PC, "$1 (Termux)").ifBlank { defaultName(url) }),
                url = url,
                model = p.getString("model"),
                dialect = p.getString("dialect"),
                effort = p.getString("effort").takeIf { it in EFFORTS } ?: "low",
                webSearch = p.getString("web_search") == "1",
                instructions = p.getString("instructions"),
            )
            val key = if (isClaudeCode(url)) "" else AppPreferences.sanitizeAsciiField(p.optString("token"))
            s = s.copy(profiles = s.profiles + profile).withKey(profile, key)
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
