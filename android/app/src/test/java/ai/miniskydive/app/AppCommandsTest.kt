package ai.miniskydive.app

import ai.miniskydive.app.brain.AgentProfile
import ai.miniskydive.app.brain.AgentSettings
import ai.miniskydive.app.brain.AppCommands
import ai.miniskydive.app.brain.AppControl
import ai.miniskydive.app.brain.LlmConfig
import ai.miniskydive.app.brain.LlmProfile
import java.io.IOException
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AppCommandsTest {

    private var settings = AgentSettings(
        profiles = listOf(LlmProfile("p1", "Sonnet", "https://api.anthropic.com/v1", "claude-sonnet-5-6"), LlmProfile("p2", "My GPT", "https://api.openai.com/v1", "gpt-6-luna")),
        agents = listOf(AgentProfile("a1", "Duo", actingId = "p1", planningId = "p2"), AgentProfile("a2", "Solo", deep = true, actingId = "p1")),
        agentId = "a1",
        keys = mapOf("https://api.openai.com:443" to "sk-secret", "p2@https://api.openai.com:443" to "sk-secret"),
    )
    private var listening = true
    private val commands = AppCommands(object : AppControl {
        override fun save(new: AgentSettings): String? {
            settings = new
            return null
        }

        override fun listen(on: Boolean) {
            listening = on
        }

        override fun openSettings() = Unit
        override suspend fun probe(llm: LlmConfig, test: Boolean) = if (test) throw IOException("HTTP 401") else "gpt-6-luna, gpt-6-sol"
    }) { settings }

    /** What the AI writes as `next_action_plan`. */
    private suspend fun app(plan: String) = commands.run(AppCommands.directive(plan)!!)

    @Test
    fun settingsAreChangedOneByOneAndStrangeOnesRefused() = runTest {
        val all = app("app settings")
        assertTrue(all, "\"history_days\":0" in all && "\"wake_enabled\":true" in all && "\"theme\":\"auto\"" in all)
        assertFalse("those belong to the agents", "fast_profile" in all)
        assertEquals(
            "`app settings set theme dark` -> {\"theme\":\"dark\"}\n`app settings set wake_enabled off` -> {\"wake_enabled\":false}\n" +
                "`app settings set history_days 30` -> {\"history_days\":30}",
            app("- `app settings set theme dark`\n- `app settings set wake_enabled off`\napp settings set history_days 30"),
        )
        assertEquals(listOf("dark", false, 30), listOf(settings.theme, settings.wakeEnabled, settings.historyDays))
        val before = settings
        for (bad in listOf("theme pink", "history_days soon", "wake_enabled maybe", "wake_idle x", "mode a2", "nothing 1")) {
            assertTrue(bad, "REFUSED" in app("app settings set $bad"))
        }
        assertEquals(before, settings)
        app("app listen off")
        assertFalse(listening)
        assertNull(AppCommands.directive("say \"app settings\""))
        assertNull(AppCommands.directive("open_app \"settings\""))
    }

    @Test
    fun profilesAndAgentsAreMadeChangedAndDeletedWithoutEverShowingAKey() = runTest {
        val made = app("app profile add \"GPT Sol\" --provider openai --model gpt-6-sol --effort high\napp agent add Thinker --acting \"gpt sol\" --use-for \"hard questions\"\napp agent use thinker")
        assertTrue(made, "\"has_key\":true" in made && "sk-secret" !in made && "REFUSED" !in made)
        assertEquals("Thinker" to true, settings.agent.run { name to deep })
        assertEquals("gpt-6-sol" to "high", settings.acting.run { model to effort })
        assertEquals("the server's key", "sk-secret", settings.acting.key)
        assertTrue("sk-secret" !in app("app profile list\napp agent list"))

        val stopped = app("app profile test \"GPT Sol\"\napp agent use Duo")
        assertTrue(stopped, "HTTP 401" in stopped && "not carried out" in stopped)
        assertEquals("Thinker", settings.agent.name)
        assertTrue("gpt-6-sol" in app("app profile models \"GPT Sol\""))

        app("app agent set thinker --planner Sonnet --name \"Two heads\" --instructions \"Be brief.\"")
        assertEquals(AgentProfile(settings.agentId, "Two heads", false, settings.actingProfile.id, "p1", "hard questions", "Be brief."), settings.agent)
        app("app profile set Sonnet --effort none --web-search on")
        assertTrue(settings.profiles[0].run { effort == "none" && webSearch })

        val before = settings
        for (bad in listOf(
            "agent delete \"Two heads\"", "profile delete Sonnet", "profile add sonnet --url https://x.y/v1 --model m", "profile add X --model m", "profile add X --url nowhere --model m",
            "profile set Sonnet --key abc", "profile set Sonnet --model claude-opus-5-6", "agent add B --acting nobody", "agent set Solo --method solo --planner Sonnet",
            "agent set Two heads --use-for x", "agent use", "profile set \"GPT Sol\" --model \"\"",
        )) assertTrue(bad, "REFUSED" in app("app $bad"))
        assertEquals(before, settings)

        app("app agent use Solo\napp agent delete \"Two heads\"\napp profile delete \"GPT Sol\"")
        assertEquals(listOf("Duo", "Solo") to listOf("Sonnet", "My GPT"), settings.agents.map { it.name } to settings.profiles.map { it.name })
    }
}
