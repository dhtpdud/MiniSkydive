package ai.miniskydive.app

import ai.miniskydive.app.brain.AgentProfile
import ai.miniskydive.app.brain.AgentSettings
import ai.miniskydive.app.brain.AgentTeam
import ai.miniskydive.app.brain.AppPreferences
import ai.miniskydive.app.brain.CLAUDE_CODE
import ai.miniskydive.app.brain.LlmProfile
import ai.miniskydive.app.brain.SecretCipher
import ai.miniskydive.app.brain.SettingsFile
import ai.miniskydive.app.brain.TermuxApk
import ai.miniskydive.app.brain.TermuxReports
import ai.miniskydive.app.brain.TermuxSetup
import ai.miniskydive.app.brain.urlOrigin
import android.content.SharedPreferences
import java.io.File
import java.io.IOException
import java.lang.reflect.Proxy
import java.net.Socket
import java.net.SocketException
import java.nio.file.Files
import java.util.Base64
import java.util.zip.GZIPInputStream
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody
import okio.Buffer
import okio.ForwardingSource
import okio.buffer
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class FakeCipher(var works: Boolean = true) : SecretCipher {
    override fun encrypt(plain: String) = if (works) plain.reversed() else error("no Keystore")
    override fun decrypt(stored: String) = if (works) stored.reversed() else error("no Keystore")
}

class SettingsTest {

    /** Turns the text around, so that a key saved in plain text is noticed. */
    @Suppress("UNCHECKED_CAST")
    private fun fakePrefs(values: MutableMap<String, Any?>): SharedPreferences {
        fun <T> fake(type: Class<T>, call: (String, Array<Any?>) -> Any?): T =
            type.cast(Proxy.newProxyInstance(type.classLoader, arrayOf(type)) { _, method, args -> call(method.name, (args ?: emptyArray<Any?>()) as Array<Any?>) })!!
        var edit: SharedPreferences.Editor? = null
        edit = fake(SharedPreferences.Editor::class.java) { name, args ->
            when (name) {
                "putString" -> values[args[0] as String] = args[1]
                "remove" -> values.remove(args[0])
                "apply" -> return@fake null
                else -> error(name)
            }
            edit
        }
        return fake(SharedPreferences::class.java) { name, args ->
            when (name) {
                "getString" -> values[args[0]] ?: args[1]
                "contains" -> args[0] in values
                "edit" -> edit
                else -> error(name)
            }
        }
    }

    @Test
    fun claudeCodeOnThePcBecomesTheOneInTermuxWithTheKeyThatWorksHere() {
        fun claude(id: String, name: String) = """{"id": "$id", "name": "$name", "dialect": "openai", "url": "claude-code://local",
            "model": "claude-opus-5-6", "effort": "low", "web_search": "1", "instructions": "", "token": "of the pc"}"""
        fun mode(id: String, acting: String, planning: String) = """{"id": "$id", "mode_name": "$id", "agent_mode": "normal",
            "fast_profile": "$acting", "planner_profile": "$planning", "use_for": "", "common_instructions": ""}"""
        val file = """{"app": "MiniSkydive", "settings": {"mode": "duo"}, "profiles": [${claude("s", "Claude Code (this PC)")}, ${claude("o", "Claude Opus")}],
            "modes": [${mode("solo", "o", "")}, ${mode("duo", "s", "o")}]}"""
        val here = AgentSettings(profiles = listOf(LlmProfile(id = "old", name = "C", url = CLAUDE_CODE, model = "sonnet")))
        val read = SettingsFile.read(file, here.withKey(here.profiles[0], "of termux")).first
        assertEquals(listOf("Claude Code (Termux)", "Claude Opus"), read.profiles.map { it.name })
        assertEquals("one bridge, one key", listOf("of termux", "of termux"), read.profiles.map(read::keyOf))
        assertEquals("s", read.claudeCodeInUse?.id)
        assertNull(read.unfinished)
        assertEquals("http://127.0.0.1:47113", urlOrigin(read.acting.url))
        assertFalse("it has no tools", read.acting.searchesWeb)
        val back = SettingsFile.write(read, withKeys = true)
        assertEquals("the desktop app opens this file too", CLAUDE_CODE, back.getJSONArray("profiles").getJSONObject(0).getString("url"))
        assertFalse("of termux" in back.toString())
    }

    @Test
    fun theCommandForTermuxCarriesTheFilesAndASafeKey() {
        val key = TermuxSetup.key("'; rm -rf ~; '")
        assertTrue(key, key.matches(Regex("[A-Za-z0-9_-]{32}")))
        assertEquals("a second copy must not lock the app out", key, TermuxSetup.key(key))

        val files = mapOf("claude_code.py" to File("../../src/skydive_agent/llm/claude_code.py")).withDefault { File("../termux/$it") }
        val command = TermuxSetup.command(key, 4711, byPhone = true) { files.getValue(it).readText() }
        assertFalse(command.contains('\n'))
        val packed = Base64.getDecoder().decode(command.substringAfter("echo ").substringBefore(" |"))
        val script = GZIPInputStream(packed.inputStream()).reader().readText()
        for (part in listOf("echo '$key' >", "async def serve(", "class ClaudeCodeTransport(", "class SetupToken:", "/dev/tcp/127.0.0.1/4711")) assertTrue(part, part in script)
        assertFalse(script.contains(Regex("@[A-Z]+@|\r")))
    }

    @Test
    fun connectingTermuxGoesOnAfterTheAppWasEndedButNotMuchLater() {
        val values = mutableMapOf<String, Any?>()
        AppPreferences(fakePrefs(values), FakeCipher()).connecting = "a profile" to true
        val again = AppPreferences(fakePrefs(values), FakeCipher())
        assertEquals("a profile" to true, again.connecting)
        values["connecting"] = "1000 true a profile"
        assertNull(again.connecting)
        again.connecting = null
        assertNull(again.connecting)
    }

    @Test
    fun onlyTheSetupInTermuxIsBelieved() {
        val reports = TermuxReports("secret")
        fun tell(text: String) = Socket("127.0.0.1", reports.port).use { it.getOutputStream().write(text.toByteArray()) }
        for (text in listOf("", "open https://evil.example\n", "secre open https://evil.example\n", "x".repeat(20_000), "secret alive 5\n", "secret end OK\n")) {
            try {
                tell(text)
            } catch (_: SocketException) { // cut off, as it said too much
            }
        }
        assertEquals(listOf("alive 5", "end OK"), List(2) { reports.next() })
        reports.close()
        assertNull(reports.next())
    }

    @Test
    fun aBrokenDownloadOfTermuxGoesOnAtAnotherAddress() {
        val dir = Files.createTempDirectory("termux").toFile()
        val whole = ByteArray(200_000) { it.toByte() }
        val asked = mutableListOf<String>()
        val http = OkHttpClient.Builder().addInterceptor { chain ->
            val url = chain.request().url
            val from = chain.request().header("Range")?.filter(Char::isDigit)?.toInt() ?: 0
            asked += "${url.host} $from"
            val sent = when {
                "api" in url.pathSegments -> """{"suggestedVersionCode": 2000, "packages": []}""".toByteArray()
                from == 0 -> whole.copyOf(100_000)
                else -> whole.copyOfRange(from, whole.size)
            }
            val all = if ("api" in url.pathSegments) sent.size else whole.size - from
            val source = Buffer().write(sent)
            val body = object : ResponseBody() { // as a connection that breaks
                override fun contentType() = null
                override fun contentLength() = all.toLong()
                override fun source() = object : ForwardingSource(source) {
                    override fun read(sink: Buffer, byteCount: Long) =
                        super.read(sink, byteCount).also { if (it < 0 && sent.size < all) throw IOException("unexpected end of stream") }
                }.buffer()
            }
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(if (from > 0) 206 else 200).message("").body(body).build()
        }.build()
        val shown = mutableListOf<Int>()
        val apk = TermuxApk.download(dir, http) { shown += it }
        assertEquals("termux-2000.apk", apk.name)
        assertTrue(whole.contentEquals(apk.readBytes()))
        assertEquals(listOf("f-droid.org 0", "f-droid.org 0", "mirror.fcix.net 100000"), asked)
        assertEquals(shown.sorted(), shown)
        assertEquals(100, shown.last())
        dir.deleteRecursively()
    }

    @Test
    fun aKeyNeverGoesToAnotherServer() {
        val openAi = LlmProfile(id = "a", name = "A", url = "https://api.openai.com/v1", model = "m")
        val s = AgentSettings(profiles = listOf(openAi), asrEndpoint = "https://api.openai.com/v1/audio/transcriptions").withKey(openAi, "secret")

        assertEquals("secret", s.keyOf(openAi))
        assertEquals("the same server, another profile", "secret", s.keyOf(openAi.copy(id = "b")))
        assertEquals("the same server, for speech", "secret", s.asrKey())
        for (other in listOf("https://evil.example/v1", "http://api.openai.com/v1", "https://api.openai.com:8443/v1", "https://api.openai.com@evil.example/v1", "")) {
            assertEquals(other, "", s.keyOf(openAi.copy(url = other)))
            assertEquals(other, "", s.copy(asrEndpoint = other.ifEmpty { "https://x.example" }).asrKey())
        }
        assertTrue("a deleted profile leaves no key", s.copy(profiles = s.profiles + openAi.copy(id = "b", url = "https://b.example/v1")).without(openAi).keys.isEmpty())
    }

    @Test
    fun oldSettingsAreTakenOverAndTheirPlainKeyIsRemovedOnlyWhenItWasEncrypted() {
        val old = mapOf<String, Any?>("llm_base_url" to "https://a.example/v1", "llm_model" to "vlm", "llm_api_key" to "plain-key")
        val values = old.toMutableMap()
        val cipher = FakeCipher(works = false)
        val prefs = AppPreferences(fakePrefs(values), cipher)

        assertEquals("plain-key", prefs.load().acting.key)
        assertEquals("nothing is lost when encrypting fails", old, values)

        cipher.works = true
        assertEquals("plain-key", prefs.load().acting.key)
        assertFalse(values.toString().contains("plain-key"))
        assertFalse("llm_api_key" in values)
        val again = AppPreferences(fakePrefs(values), cipher).load()
        assertEquals("vlm" to "plain-key", again.acting.model to again.acting.key)
    }

    @Test
    fun keysThatCannotBeReadAreKeptAndNeverSavedInPlainText() {
        val values = mutableMapOf<String, Any?>()
        val cipher = FakeCipher()
        val prefs = AppPreferences(fakePrefs(values), cipher)
        val profile = LlmProfile(id = "a", name = "A", url = "https://a.example/v1", model = "m")
        assertTrue(prefs.save(AgentSettings(profiles = listOf(profile)).withKey(profile, "secret")))
        val secrets = values["secrets"]

        cipher.works = false
        val unreadable = prefs.load()
        assertEquals("", unreadable.acting.key)
        assertTrue(prefs.save(unreadable.copy(agentId = "deep")))
        assertEquals(secrets, values["secrets"])
        assertFalse(prefs.save(unreadable.copy(agentId = "deep").withKey(profile, "new-secret")))
        assertFalse(values.toString().contains("new-secret"))

        cipher.works = true
        assertEquals("secret", prefs.load().acting.key)
        assertTrue(prefs.load().deepMode)
    }

    @Test
    fun aFileFromTheWindowsAppIsImported() {
        val file = """{"app": "MiniSkydive", "settings": {"fast_profile": "p1", "planner_profile": "p2", "agent_mode": "deep",
            "common_instructions": "짧게\n말해", "asr_mode": "http", "wake_enabled": "1", "wake_words": "스카이, hey sky", "wake_idle": "60",
            "wake_standby": "1", "keep_requests": true, "route_min_actions": 2, "route_max_mb": 5, "theme": "dark", "virtual_cursor": true},
            "profiles": [
            {"id": "p1", "name": "Claude", "dialect": "openai", "url": "https://api.anthropic.com/v1", "model": "claude-opus-5-6", "effort": "max",
             "web_search": "1", "instructions": "", "token": "k1"},
            {"id": "p2", "name": "Live", "dialect": "gemini_live", "url": "wss://x.example", "model": "m", "effort": "", "web_search": "0", "instructions": ""}]}"""
        val (s, skipped) = SettingsFile.read(file, AgentSettings())
        assertEquals(1, skipped)
        assertEquals(listOf("Claude"), s.profiles.map { it.name })
        assertEquals("the planner that cannot be used here falls back to the acting one", s.actingProfile, s.planningProfile)
        assertTrue(s.deepMode && s.keepRequests && s.autoStandby && s.acting.searchesWeb)
        assertEquals("remote", s.asrMode)
        assertEquals(listOf("스카이", "hey sky"), s.wakeWords)
        assertEquals("k1", s.acting.key)
        assertEquals("max", s.acting.effort)
        assertEquals(60.0, s.idleTimeoutS, 0.0)

        val withoutKeys = SettingsFile.write(s, withKeys = false)
        assertFalse("k1" in withoutKeys.toString())
        assertEquals(s, SettingsFile.read(SettingsFile.write(s, withKeys = true).toString(), AgentSettings()).first)
        assertNull(withoutKeys.getJSONArray("profiles").getJSONObject(0).opt("token"))
    }

    @Test
    fun theLookAndTheCaptureComeAlongButNotBeyondWhatTheyCanBe() {
        val chosen = AgentSettings(
            language = "ko", theme = "glass", captureMaxEdge = 1920, jpegQuality = 80, captions = false, touchMarks = false, ignoreSpeaker = true,
        ).named("일반", "심층")
        assertEquals(chosen, SettingsFile.read(SettingsFile.write(chosen, withKeys = false).toString(), AgentSettings()).first.copy(agentId = "", agents = chosen.agents))
        fun read(settings: String) = SettingsFile.read(
            """{"app": "MiniSkydive", "settings": $settings, "profiles": [${JSONObject(SettingsFile.write(chosen, false).toString()).getJSONArray("profiles").get(0)}]}""", AgentSettings(),
        ).first
        assertEquals(3840 to 30, read("""{"capture_max_edge": "99999", "capture_jpeg_quality": "1"}""").run { captureMaxEdge to jpegQuality })
        assertEquals(1280 to 62, read("""{"capture_max_edge": "", "capture_jpeg_quality": "", "ui_language": "xx"}""").run { captureMaxEdge to jpegQuality })
        assertThrows(IllegalArgumentException::class.java) { read("""{"theme": "pink"}""") }
    }

    @Test
    fun everyTextExistsInEveryLanguage() {
        fun texts(folder: String) = Regex("<string name=\"([^\"]+)\"(.*?)>(.*?)</string>", RegexOption.DOT_MATCHES_ALL)
            .findAll(File("src/main/res/$folder/strings.xml").readText()).filter { "translatable" !in it.groupValues[2] }
            .associate { it.groupValues[1] to Regex("%\\d\\$[^a-z]*[a-z]").findAll(it.groupValues[3]).map { f -> f.value }.sorted().toList() }
        assertEquals(texts("values"), texts("values-ko"))
        assertEquals(texts("values"), texts("values-zh"))
    }

    private fun profile(id: String, dialect: String = "openai") =
        """{"id": "$id", "name": "$id", "dialect": "$dialect", "url": "https://$id.example/v1", "model": "m", "effort": "low", "web_search": "0", "instructions": ""}"""

    private fun agent(id: String, acting: String, planning: String = "", method: String = "normal") =
        """{"id": "$id", "mode_name": "$id", "agent_mode": "$method", "fast_profile": "$acting", "planner_profile": "$planning",
            "use_for": "간단한 검색", "common_instructions": "$id 지침"}"""

    @Test
    fun theOnlyRolesOfAnOlderVersionBecomeAgentsThatWorkAsBefore() {
        fun stored(method: String) = """{"app": "MiniSkydive", "settings": {"fast_profile": "a", "planner_profile": "b", "agent_mode": "$method",
            "common_instructions": "짧게"}, "profiles": [${profile("x")}, ${profile("a")}, ${profile("b")}]}"""
        fun load(method: String) = AppPreferences(fakePrefs(mutableMapOf("settings" to stored(method))), FakeCipher(), "일반", "심층").load()

        val normal = load("normal")
        assertEquals(listOf("일반", "심층"), normal.agents.map { it.name })
        assertEquals(listOf("a", "b", "짧게"), listOf(normal.actingProfile.id, normal.planningProfile.id, normal.commonInstructions))
        val deep = load("deep")
        assertTrue(deep.deepMode)
        assertEquals("the planner did it all in that mode", listOf("b", "b"), listOf(deep.actingProfile.id, deep.planningProfile.id))
    }

    @Test
    fun theAgentsOfTheWindowsAppComeAlong() {
        val file = """{"app": "MiniSkydive", "settings": {"mode": "fast", "fast_profile": "a", "planner_profile": "b", "agent_mode": "normal"},
            "profiles": [${profile("a")}, ${profile("b")}, ${profile("live", "gemini_live")}],
            "modes": [${agent("talk", "live")}, ${agent("fast", "a", "b")}, ${agent("alone", "b", method = "deep")}, ${agent("both", "a", "a")}, ${agent("half", "a", "live")}]}"""
        val s = SettingsFile.read(file, AgentSettings()).first
        assertEquals("one that talks in real time cannot work here", listOf("fast", "alone", "both", "half"), s.agents.map { it.id })
        assertEquals("fast", s.agent.id)
        assertEquals("fast 지침", s.commonInstructions)
        assertEquals("a planner that cannot be used here", "a", s.planningOf(s.agents.last()).id)
        assertEquals("b", s.copy(agentId = "alone").acting.url.substringAfter("//").substringBefore('.'))

        assertEquals("the next profile takes over", "b", s.without(s.profiles[0]).run { actingOf(agents[0]).id })

        val prefs = AppPreferences(fakePrefs(mutableMapOf()), FakeCipher())
        val edited = s.copy(agents = s.agents.dropLast(1), agentId = "alone")
        assertTrue(prefs.save(edited))
        assertEquals("nothing gets lost, not even what only the Windows app uses", edited, prefs.load())
    }

    @Test
    fun everyAgentHasANameOfItsOwn() {
        val agents = listOf(AgentProfile("a", "일반"), AgentProfile("b"), AgentProfile("c", deep = true), AgentProfile("d", "일반"))
        assertEquals(listOf("일반", "일반 2", "심층", "일반 3"), AgentSettings(agents = agents).named("일반", "심층").agents.map { it.name })
    }

    @Test
    fun aBadFileIsRefused() {
        val profile = """{"id": "p", "name": "", "dialect": "", "url": "", "model": "", "effort": "", "web_search": "0", "instructions": ""}"""
        SettingsFile.read("""{"app": "MiniSkydive", "settings": {}, "profiles": [$profile]}""", AgentSettings())
        for (bad in listOf(
            "", "[]", "not json",
            """{"app": "Other", "settings": {}, "profiles": [$profile]}""",
            """{"app": "MiniSkydive", "settings": {}, "profiles": []}""",
            """{"app": "MiniSkydive", "settings": {}, "profiles": [$profile, $profile]}""",
            """{"app": "MiniSkydive", "settings": {"wake_idle": "soon"}, "profiles": [$profile]}""",
            """{"app": "MiniSkydive", "settings": {"route_max_mb": "5"}, "profiles": [$profile]}""",
            """{"app": "MiniSkydive", "settings": {}, "profiles": [{"id": "../x"}]}""",
            """{"app": "MiniSkydive", "settings": {}, "profiles": [$profile], "modes": {}}""",
            """{"app": "MiniSkydive", "settings": {}, "profiles": [$profile], "modes": [{"id": "m", "mode_name": "M"}]}""",
            """{"app": "MiniSkydive", "settings": {}, "profiles": [$profile], "modes": [${agent("m", "p")}, ${agent("m", "p")}]}""",
        )) assertThrows(bad, IllegalArgumentException::class.java) { SettingsFile.read(bad, AgentSettings()) }
    }

    @Test
    fun aProfileThatCannotWorkHereDoesNotStopTheImport() {
        fun profile(id: String, url: String, dialect: String = "openai") =
            """{"id": "$id", "name": "$id", "dialect": "$dialect", "url": "$url", "model": "m", "effort": "low", "web_search": "0", "instructions": ""}"""
        fun file(acting: String, planner: String, vararg profiles: String) = """{"app": "MiniSkydive", "settings": {"mode": "644dc636",
            "agent_mode": "normal", "fast_profile": "$acting", "planner_profile": "$planner", "common_instructions": "짧게", "own_screen": "1",
            "max_agents": "99", "max_tasks": "4", "task_manager": "deep", "device_target": "windows", "capture_max_edge": "1280",
            "history_days": 0, "ui_language": "ko"}, "profiles": [${profiles.joinToString()}],
            "modes": [{"id": "644dc636", "mode_name": "조사", "agent_mode": "normal", "fast_profile": "$acting", "planner_profile": "$planner",
            "use_for": "", "common_instructions": "짧게"}]}"""
        val good = profile("good", "https://a.example/v1")
        val foreign = profile("foreign", "only-on-a-pc://local")

        val idle = SettingsFile.read(file("good", "", good, foreign, profile("blank", "")), AgentSettings()).first
        assertEquals(listOf("good", "foreign", "blank"), idle.profiles.map { it.id })
        assertNull("only the profiles at work have to be complete", idle.unfinished)

        assertEquals("foreign", SettingsFile.read(file("foreign", "", foreign, good), AgentSettings()).first.unfinished?.id)
        val planning = SettingsFile.read(file("good", "foreign", foreign, good), AgentSettings()).first
        assertEquals("foreign", planning.unfinished?.id)
        val prefs = AppPreferences(fakePrefs(mutableMapOf()), FakeCipher())
        assertTrue(prefs.save(planning))
        assertEquals("it is kept with its address, for the way back to the PC", planning, prefs.load())

        val named = SettingsFile.read(file("good", "good", good), AgentSettings()).first
        assertEquals("good", SettingsFile.write(named, withKeys = false).getJSONObject("settings").getString("planner_profile"))

        val here = AgentSettings(profiles = listOf(LlmProfile(id = "here", name = "H", url = "https://h.example/v1", model = "m")))
        val (live, skipped) = SettingsFile.read(file("live", "", profile("live", "wss://x.example", "gemini_live")), here)
        assertEquals(1, skipped)
        val socket = SettingsFile.read(file("rt", "", profile("rt", "https://api.openai.com/v1/realtime", "openai_realtime")), here)
        assertEquals(0, socket.second)
        assertTrue("the other kind of realtime model works", socket.first.acting.isRealtime)
        assertEquals("a file with nothing but Gemini Live takes no agent away", here.copy(language = "ko", maxAgents = 99), live)
    }
}
