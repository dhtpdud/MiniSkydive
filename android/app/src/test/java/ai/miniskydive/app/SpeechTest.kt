package ai.miniskydive.app

import ai.miniskydive.app.brain.AgentSettings
import ai.miniskydive.app.brain.Heard
import ai.miniskydive.app.brain.PreRoll
import ai.miniskydive.app.brain.SpeakerVerifier
import ai.miniskydive.app.brain.SpeechGate
import ai.miniskydive.app.brain.speechLanguage
import ai.miniskydive.app.brain.splitWakeWord
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Locale

class SpeechTest {

    private var now = 100.0
    private var settings = AgentSettings()
    private val gate = SpeechGate({ settings }, { now })

    /** Says something that takes a second, `after` seconds after the last thing. */
    private fun say(text: String, after: Double = 5.0, running: Boolean = false): Heard {
        val start = now + after
        now = start + 1.0
        return gate.judge(text, start, now, running)
    }

    @Test
    fun theWakeWordIsFoundHoweverItIsWritten() {
        val words = AgentSettings.DEFAULT_WAKE_WORDS
        assertEquals("" to "크롬 열어 줘", splitWakeWord("헤이스카이, 크롬 열어 줘", words))
        assertEquals("" to "크롬 열어 줘", splitWakeWord("헤이, 스카이야 크롬 열어 줘", words))
        assertEquals("음" to "", splitWakeWord("음, Hey Sky!", words))
        assertNull(splitWakeWord("hey skype", words))
        assertNull(splitWakeWord("크롬 열어 줘", words))
    }

    @Test
    fun theOrderOfTheWakeWordsDoesNotMatter() {
        val defaults = AgentSettings.DEFAULT_WAKE_WORDS
        for (words in listOf(listOf("스카이?") + defaults, defaults + "스카이?")) {
            assertEquals("" to "멈춰", splitWakeWord("헤이 스카이, 멈춰", words))
            assertEquals("" to "멈춰", splitWakeWord("스카이, 멈춰", words))
            assertEquals("" to "메모장에 헤이 스카이라고 적어 줘", splitWakeWord("스카이, 메모장에 헤이 스카이라고 적어 줘", words))

            settings = AgentSettings(wakeWords = words)
            say("헤이 스카이, 크롬 열어 줘")
            assertEquals("it ends a running task", Heard.Command("멈춰", false), say("헤이 스카이, 멈춰", after = 30.0, running = true))
        }
    }

    @Test
    fun onlyTheWakeWordStartsAnythingUntilItWasSaid() {
        assertEquals(Heard.Ignored, say("크롬 열어 줘"))
        assertEquals(Heard.Command("크롬 열어 줘", false), say("헤이 스카이, 크롬 열어 줘"))
        assertEquals("still awake", Heard.Command("유튜브 틀어 줘", false), say("유튜브 틀어 줘"))
        now += settings.idleTimeoutS + 1
        assertFalse("a task or speech keeps it awake", gate.sleepIfIdle(running = false, speaking = true))
        assertTrue(gate.sleepIfIdle(running = false, speaking = false))
        assertEquals(Heard.Ignored, say("크롬 열어 줘"))
        assertEquals(Heard.Called, say("헤이 스카이"))
        assertEquals(Heard.Command("크롬 열어 줘", false), say("크롬 열어 줘", after = 2.0))
        gate.standby()
        assertEquals(Heard.Ignored, say("노래 가사가 들립니다"))

        settings = settings.copy(wakeEnabled = false)
        assertEquals(Heard.Command("크롬 열어 줘", false), say("크롬 열어 줘"))
        assertFalse(gate.sleepIfIdle(running = false, speaking = false))
    }

    @Test
    fun aSentenceWithAPauseIsOneCommand() {
        settings = settings.copy(wakeEnabled = false)
        assertEquals(Heard.Command("카카오톡에서", false), say("카카오톡에서"))
        assertEquals(Heard.Ignored, say("음...", after = 1.5, running = true))
        assertEquals(Heard.Command("카카오톡에서 엄마한테 전화해 줘", true), say("엄마한테 전화해 줘", after = 1.5, running = true))
        assertEquals("a stop phrase never joins the sentence", Heard.Command("그만", false), say("그만", after = 0.5, running = true))
        assertEquals(Heard.Command("크롬 열어 줘", false), say("크롬 열어 줘", after = 0.5))
    }

    @Test
    fun whatIsSaidWhileATaskRunsDoesNotReplaceIt() {
        settings = settings.copy(wakeEnabled = false)
        say("크롬 열어 줘")
        assertEquals(Heard.Overheard("저녁 뭐 먹지"), say("저녁 뭐 먹지", running = true))
        assertEquals(Heard.Command("멈춰", false), say("멈춰", running = true))
        settings = settings.copy(wakeEnabled = true)
        assertEquals("called by name", Heard.Command("유튜브 열어 줘", false), say("헤이 스카이 유튜브 열어 줘", running = true))
    }

    @Test
    fun theSoundBeforeSpeechIsKeptWithoutThePreviousSpeech() {
        val sound = FloatArray(1000) { it + 1f }
        val roll = PreRoll(extra = 100, size = 600)
        roll.feed(sound)
        assertArrayEquals(sound.copyOfRange(600, 700), roll.before(700, sound.copyOfRange(700, 750)), 0f)
        assertArrayEquals("up to the end of the speech before", sound.copyOfRange(750, 800), roll.before(800, sound.copyOfRange(800, 900)), 0f)
        assertEquals("not at that position", 0, roll.before(950, FloatArray(20)).size)
        roll.since(980).let { (soFar, lead) ->
            assertArrayEquals("not what was already given out", sound.copyOfRange(970, 1000), soFar, 0f)
            assertEquals(10, lead)
        }
        roll.reset()
        roll.feed(sound.copyOf(50))
        assertEquals(30, roll.before(30, sound.copyOfRange(30, 50)).size)
    }

    @Test
    fun onlyOnePersonCanBeEnrolled() {
        val voice = floatArrayOf(1f, 0f, 0f)
        assertNotNull(SpeakerVerifier.averageVoice(listOf(voice, floatArrayOf(.9f, .436f, 0f), voice)))
        assertNull(SpeakerVerifier.averageVoice(listOf(voice, voice, voice, voice, floatArrayOf(0f, 1f, 0f))))
        assertNull(SpeakerVerifier.averageVoice(emptyList()))
    }

    @Test
    fun koreanIsFixedOnlyOnKoreanPhones() {
        assertEquals("ko", speechLanguage(Locale.KOREA))
        assertEquals("ko", speechLanguage(Locale("en", "KR")))
        assertEquals("", speechLanguage(Locale.US))
        assertEquals("", speechLanguage(Locale.CHINA))
    }
}
