package ai.miniskydive.app

import ai.miniskydive.app.brain.ActionParser
import ai.miniskydive.app.brain.MobilePrompts
import ai.miniskydive.app.ui.Box
import ai.miniskydive.app.ui.placeLabel
import ai.miniskydive.app.ui.smoothPath
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OverlayTest {

    @Test
    fun stylesAndLifetimesAreRead() {
        val label = ActionParser.parseLine("label 100 200 \"안녕\" size=48 color=#ff8800 font=serif ttl=forever")!!
        assertTrue(label.isOverlay)
        assertEquals("안녕", label.text)
        assertEquals(0L, label.ttlMs)
        assertEquals(48f, label.style.getValue("size").toFloat(), 0f)
        assertEquals("serif", label.style["font"])
        assertEquals("ten minutes at most", 600_000L, ActionParser.parseLine("label 1 2 \"a\" ttl=99999999")!!.ttlMs)
        assertEquals("long texts stay longer", listOf(10_000L, 20_000L), listOf(5, 200).map { ActionParser.parseLine("label 1 2 \"${"a".repeat(it)}\"")!!.ttlMs })
        assertFalse("nonsense is left out", "size" in ActionParser.parseLine("label 1 2 \"a\" size=huge")!!.style)
    }

    @Test
    fun aLabelMovesAwayFromWhatIsThereAndStaysOnTheScreen() {
        assertEquals(Box(10f, 10f, 110f, 60f), placeLabel(10f, 10f, 100f, 50f, 1000f, 1000f, emptyList()))
        assertEquals(Box(900f, 950f, 1000f, 1000f), placeLabel(5000f, 5000f, 100f, 50f, 1000f, 1000f, emptyList()))
        val taken = Box(0f, 0f, 200f, 100f)
        assertFalse(placeLabel(10f, 10f, 100f, 50f, 1000f, 1000f, listOf(taken)).overlaps(taken))
    }

    @Test
    fun aSmoothPathGoesThroughItsPointsAndKeepsCorners() {
        val square = listOf(0f to 0f, 100f to 0f, 100f to 100f, 0f to 100f, 0f to 0f)
        val path = smoothPath(square)
        assertTrue(path.closed)
        assertEquals(4, path.curves.size)
        for (c in path.curves) { // straight sides
            assertTrue((c[0] == c[2] && c[2] == c[4] && c[4] == c[6]) || (c[1] == c[3] && c[3] == c[5] && c[5] == c[7]))
        }
        val wave = smoothPath(listOf(0f to 0f, 50f to 20f, 100f to 0f, 150f to -20f))
        assertFalse(wave.closed)
        assertEquals(listOf(50f to 20f, 100f to 0f, 150f to -20f), wave.curves.map { it[6] to it[7] })
        assertEquals("a dot", 1, smoothPath(listOf(5f to 5f)).curves.size)
    }

    /** The model is told about commands in words, so nothing else notices when one of them is not understood. */
    @Test
    fun everyCommandInThePromptIsUnderstood() {
        val carriedOut = setOf(
            "say", "done", "noop", "standby", "escalate", "wait", "remember", "forget", "open_skill", "quick_open", // SkydiveMobileBrain
            "click", "double_click", "right_click", "drag", "stroke", "scroll", "type", "press", "open_app", "open_url", // accessibility service
            "pen", "marker", "label", "caption", "clear", // InkOverlayView
        )
        val section = MobilePrompts.SYSTEM_PROMPT.substringBefore("Rules for FAST_ACTION")
        val examples = section.lines().map { it.trim() }.filter { it.startsWith("- `") }
            .flatMap { line -> Regex("`([^`]+)`").findAll(line.substringBefore(" (").replace("` / `", "`\n`")).map { it.groupValues[1] } } +
            section.lines().map { it.trim() }.filter { it.startsWith("label ") }
        val commands = examples.flatMap { example ->
            val rest = example.substringAfter(' ', "").replace(Regex("\\b(C?[XY]\\d?|R[XY]?|D[XY]|MS)\\b"), "500").replace(" ...", "").replace(" [ANGLE]", "")
            example.substringBefore(' ').split('|').map { "$it $rest".trim() }
        }
        assertTrue("found only $commands", commands.size > 30)
        for (command in commands) {
            val parsed = ActionParser.parseLine(command)
            assertTrue(command, parsed != null && parsed.verb in carriedOut)
        }
    }
}
