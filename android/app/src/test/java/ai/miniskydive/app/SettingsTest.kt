package ai.miniskydive.app

import ai.miniskydive.app.brain.AgentSettings
import ai.miniskydive.app.brain.AppPreferences
import ai.miniskydive.app.brain.LlmProfile
import ai.miniskydive.app.brain.SecretCipher
import ai.miniskydive.app.brain.SettingsFile
import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.lang.reflect.Proxy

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
        assertTrue(prefs.save(unreadable.copy(deepMode = true)))
        assertEquals(secrets, values["secrets"])
        assertFalse(prefs.save(unreadable.copy(deepMode = true).withKey(profile, "new-secret")))
        assertFalse(values.toString().contains("new-secret"))

        cipher.works = true
        assertEquals("secret", prefs.load().acting.key)
        assertTrue(prefs.load().deepMode)
    }

    @Test
    fun aFileFromTheWindowsAppIsImported() {
        val file = """{"app": "MiniSkydive", "settings": {"fast_profile": "p1", "planner_profile": "p2", "agent_mode": "deep",
            "common_instructions": "짧게\n말해", "asr_mode": "http", "wake_enabled": "1", "wake_words": "스카이, hey sky", "wake_idle": "60",
            "wake_standby": "0", "keep_requests": true, "route_min_actions": 2, "route_max_mb": 5, "theme": "dark", "virtual_cursor": true},
            "profiles": [
            {"id": "p1", "name": "Claude", "dialect": "openai", "url": "https://api.anthropic.com/v1", "model": "claude-opus-5-6", "effort": "max",
             "web_search": "1", "instructions": "", "token": "k1"},
            {"id": "p2", "name": "Live", "dialect": "gemini_live", "url": "wss://x.example", "model": "m", "effort": "", "web_search": "0", "instructions": ""}]}"""
        val (s, skipped) = SettingsFile.read(file, AgentSettings())
        assertEquals(1, skipped)
        assertEquals(listOf("Claude"), s.profiles.map { it.name })
        assertEquals("the planner that cannot be used here falls back to the acting one", s.actingProfile, s.planningProfile)
        assertTrue(s.deepMode && s.keepRequests && !s.autoStandby && s.acting.searchesWeb)
        assertEquals("remote", s.asrMode)
        assertEquals(listOf("스카이", "hey sky"), s.wakeWords)
        assertEquals("k1", s.acting.key)
        assertEquals("max", s.acting.effort)
        assertEquals(60.0, s.idleTimeoutS, 0.0)

        val withoutKeys = SettingsFile.write(s, withKeys = false)
        assertFalse("k1" in withoutKeys.toString())
        assertEquals(s.copy(planningId = ""), SettingsFile.read(SettingsFile.write(s, withKeys = true).toString(), AgentSettings()).first)
        assertNull(withoutKeys.getJSONArray("profiles").getJSONObject(0).opt("token"))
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

        val here = AgentSettings(profiles = listOf(LlmProfile(id = "here", name = "H", url = "https://h.example/v1", model = "m")), actingId = "here")
        val (live, skipped) = SettingsFile.read(file("live", "", profile("live", "wss://x.example", "gemini_live")), here)
        assertEquals(1, skipped)
        assertEquals("the rest of a file with nothing but realtime profiles counts", here.copy(commonInstructions = "짧게"), live)
    }
}
