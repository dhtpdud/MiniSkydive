package ai.miniskydive.app

import ai.miniskydive.app.brain.History
import ai.miniskydive.app.brain.ScreenSnapshot
import java.io.File
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.ZoneId
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

@OptIn(ExperimentalCoroutinesApi::class)
class HistoryTest {

    @get:Rule
    val folder = TemporaryFolder()

    private val cipher = FakeCipher()
    private var time = LocalDateTime.of(2026, 12, 16, 8, 25, 0).atZone(ZoneId.systemDefault()).toInstant().toEpochMilli()

    private fun TestScope.history(): History {
        val dispatcher = StandardTestDispatcher(testScheduler)
        return History(folder.root, cipher, TestScope(dispatcher), dispatcher) { time }
    }

    private fun screen(n: Int) = ScreenSnapshot(byteArrayOf(n.toByte()), 576, 1280, 1080, 2400, seq = 99, look = ByteArray(10) { (n * 40).toByte() })

    private suspend fun History.look(directive: String) = recall(History.directive(directive, LocalDate.of(2026, 12, 17))!!)

    @Test
    fun whatHappenedIsFoundAgainAfterARestart() = runTest {
        var h = history()
        assertEquals("", h.digest())
        h.add("USER", "유튜브에서 고양이 찾아 줘")
        assertEquals(1, h.shot(screen(1)).seq)
        assertEquals("the same screen is kept once", 1, h.shot(screen(1)).seq)
        h.add("SAY", "고양이 영상이에요")
        time += 60_000
        h.add("USER", "계산기 열어 줘")
        assertEquals(2, h.shot(screen(2)).seq)
        advanceUntilIdle()
        assertFalse("고양이" in File(folder.root, "log.dat").readText())

        File(folder.root, "log.dat").appendBytes(byteArrayOf(0, 0, 9)) // the app was ended while it wrote
        time += 3_600_000
        h = history()
        assertTrue(h.digest(), "User: 유튜브에서 고양이 찾아 줘 -> You: 고양이 영상이에요\n- [2026-12-16 08:26:00] User: 계산기 열어 줘\n" in h.digest())
        assertEquals(3, h.shot(screen(3)).seq)
        advanceUntilIdle()

        val cat = h.look("recall_history \"고양이\"")
        assertEquals(listOf(1), cat.shots.map { it.seq })
        assertEquals(1.toByte(), cat.shots[0].jpegBytes[0])
        assertTrue(cat.text, "[USER] 유튜브에서" in cat.text && "계산기" !in cat.text)
        for ((asked, shots) in listOf(
            "2026-12-16 08:25 2026-12-16 08:25" to listOf(1), "08:26-08:27" to listOf(2), "last 5m" to listOf(3), "yesterday" to listOf(1, 2, 3),
            "turns 4-5" to listOf(2), "seq 2-3" to listOf(2, 3), "today" to emptyList(), "어제 계산기" to listOf(2), "2026-12-16 08:26:00" to listOf(2, 3),
        )) assertEquals(asked, shots, h.look("`recall_history $asked`").shots.map { it.seq })
        assertNull(History.directive("open_app \"history\""))
    }

    @Test
    fun oldEntriesGoAndAnUnreadableKeyDestroysNothing() = runTest {
        var h = history()
        h.add("USER", "비밀")
        h.shot(screen(1))
        time += 10 * 86_400_000L
        h.add("USER", "새것")
        h.shot(screen(2))
        advanceUntilIdle()
        val before = File(folder.root, "log.dat").readBytes()

        cipher.works = false
        h = history()
        h.add("USER", "x")
        h.deleteOlderThan(7)
        advanceUntilIdle()
        assertEquals("", h.digest())
        assertTrue(before.contentEquals(File(folder.root, "log.dat").readBytes()))

        cipher.works = true
        h = history()
        h.deleteOlderThan(0)
        assertTrue("비밀" in h.look("recall_history turns 1-9").text)
        h.deleteOlderThan(7)
        val left = h.look("recall_history turns 1-9")
        assertTrue(left.text, "비밀" !in left.text && "새것" in left.text && "비밀" !in h.digest())
        assertEquals(listOf("2.dat"), File(folder.root, "shots").list()!!.toList())
        assertEquals("a number is never used again", 3, h.shot(screen(3)).seq)
    }
}
