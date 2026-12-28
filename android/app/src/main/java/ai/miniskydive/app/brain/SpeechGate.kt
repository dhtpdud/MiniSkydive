package ai.miniskydive.app.brain

private val PUNCTUATION = Regex("[\\s。，！？,.!?…~～、\"'“”‘’()（）\\[\\]【】]+")
private val CJK_OR_LATIN = Regex("[A-Za-z0-9\\u4e00-\\u9fff\\uac00-\\ud7a3]")
private val FILLER_WORDS = setOf(
    "嗯", "啊", "呃", "哦", "唉", "喂", "哈", "嗯哼", "好", "好的", "行", "是", "对", "嗯嗯",
    "음", "음음", "어", "어어", "아", "으", "흠", "오", "응", "응응", "네", "네네", "예", "그래",
    "uh", "um", "hm", "hmm", "ah", "oh", "ok", "okay", "yeah", "yep", "yes", "no", "hi"
)

fun isVoiceFiller(text: String): Boolean {
    val cleaned = PUNCTUATION.replace(text.trim(), "")
    if (cleaned.isEmpty() || cleaned.lowercase() in FILLER_WORDS) return true
    // Ignore short non-CJK/non-Latin background-music ASR hallucinations
    return cleaned.length <= 16 && !CJK_OR_LATIN.containsMatchIn(cleaned)
}

/** The text (before, after) the first wake word, or null if it was not said. */
fun splitWakeWord(text: String, words: List<String>): Pair<String, String>? {
    val hits = words.mapNotNull { word ->
        val letters = word.filter { it.isLetterOrDigit() }
        if (letters.isEmpty()) return@mapNotNull null
        // Speech recognition varies in spacing and punctuation ("헤이스카이", "헤이, 스카이야"), so only the letters have to match.
        val pattern = letters.toList().joinToString("[^\\p{L}\\p{N}]*") { Regex.escape(it.toString()) } +
            "(?:[야아](?![\\p{L}\\p{N}]))?(?![A-Za-z])"
        Regex(pattern, RegexOption.IGNORE_CASE).find(text)?.range
    }
    // The longest of those that start first: "스카이" must not leave the "헤이" of "헤이 스카이" as something said before.
    val hit = hits.minWithOrNull(compareBy({ it.first }, { -it.last })) ?: return null
    return text.substring(0, hit.first).trim { !it.isLetterOrDigit() } to
        text.substring(hit.last + 1).trimStart { !it.isLetterOrDigit() }
}

/** What to do with something that the open microphone heard. */
sealed interface Heard {
    /** Not said to the assistant. */
    object Ignored : Heard

    /** The wake word on its own: the command is still to come. */
    object Called : Heard

    /** Said while a task runs, perhaps not to the assistant: the task manager judges. */
    data class Overheard(val text: String) : Heard

    /** `continued`: `text` is the previous command plus what the user said next, not a separate command. */
    data class Command(val text: String, val continued: Boolean) : Heard
}

/** Wake word, standby, and which pieces of speech belong together. Times are in seconds. For one thread only. */
class SpeechGate(private val settings: () -> AgentSettings, private val now: () -> Double) {
    private var called = false
    private var awakeUntil = 0.0
    private var standbyAt = 0.0

    /** On standby only for a sound that has not been heard yet. */
    private var awaitsSound = false
    private var calledAt = Double.NEGATIVE_INFINITY
    private var command = ""
    private var commandBeganAt = 0.0
    private var commandEndedAt = 0.0

    /** Whether `text` is certainly the rest of the command `before`, even after a long silence. */
    var goesOn: (before: String, text: String) -> Boolean = { _, _ -> false }

    /** False = only the wake word starts anything. */
    val isAwake get() = called || !settings().wakeEnabled

    /** It would be asleep by now, if helpers were not at work. */
    val isOverdue get() = settings().wakeEnabled && now() >= awakeUntil

    fun wake() {
        called = true
        awaitsSound = false
        stayAwake()
    }

    /** Requires the wake word from now on, also while the current task goes on. `forSound`: see [taskEnded]. */
    fun standby(forSound: Boolean = false) {
        awaitsSound = forSound && (called || awaitsSound)
        called = false
        standbyAt = now()
    }

    /** What was said before is over, so nothing continues it. */
    fun forgetCommand() {
        command = ""
    }

    /** From now on it listens for the set time, also after a standby for sound if nothing `sounds`: the AI only expects sound, and may be wrong. */
    fun taskEnded(sounds: Boolean) {
        if (awaitsSound) {
            called = !sounds
            awaitsSound = !sounds // it may still be loading
        }
        stayAwake()
    }

    /** Call this regularly. True = it has just fallen asleep. `helped`: only helpers are at work. */
    fun sleepIfIdle(running: Boolean, speaking: Boolean, sounds: Boolean = false, helped: Boolean = false): Boolean {
        if (!called || !settings().wakeEnabled) return false
        if (running) stayAwake()
        val soundCame = awaitsSound && sounds // then `speaking` may be that sound
        if (running || (!soundCame && (helped || speaking || !isOverdue))) return false
        standby()
        return true
    }

    fun judge(said: String, startedAt: Double, endedAt: Double, running: Boolean): Heard {
        val cfg = settings()
        var text = said.trim()
        var addressed = false
        if (cfg.wakeEnabled) {
            val parts = splitWakeWord(text, cfg.wakeWords)
            if (parts == null && !isAwake && !finishesCommand(startedAt, running)) return Heard.Ignored
            if (parts != null && (!isAwake || isVoiceFiller(parts.first))) {
                addressed = true
                wake()
                forgetCommand()
                text = parts.second
                if (text.isEmpty()) {
                    calledAt = endedAt
                    return Heard.Called
                }
            }
        }
        val whole = withPrevious(text, startedAt)
        val continued = whole != text
        if (isVoiceFiller(text)) {
            if (continued) commandEndedAt = endedAt // "음..." between two parts of a sentence
            return Heard.Ignored
        }
        // While a task runs an AI judges, unless it is certain that this was meant for us: called by the wake word,
        // a stop phrase, or the rest of the command.
        if (running && !addressed && !continued && startedAt - calledAt > CALL_S && !endsCommand(text)) return Heard.Overheard(text)
        if (called) stayAwake()
        calledAt = Double.NEGATIVE_INFINITY
        if (!continued) commandBeganAt = startedAt
        command = if (endsCommand(whole)) "" else whole // what follows "stop" is a new command
        commandEndedAt = endedAt
        return Heard.Command(whole, continued)
    }

    /** What of `said` is for the assistant, and whether it was called by the wake word in it. Null = nothing so far. */
    fun meant(said: String): Pair<String, Boolean>? {
        val cfg = settings()
        val parts = if (cfg.wakeEnabled) splitWakeWord(said.trim(), cfg.wakeWords) else null
        val addressed = parts != null && (!isAwake || isVoiceFiller(parts.first))
        val text = if (addressed) parts!!.second else said.trim()
        return if (!addressed && !isAwake || isVoiceFiller(text)) null else text to addressed
    }

    /** The command that [judge] would find in `said` if it ended here, without keeping anything. Null = there is none, or a running task takes it. */
    fun peek(said: String, startedAt: Double, running: Boolean): Heard.Command? {
        val (text, addressed) = meant(said) ?: return null
        val whole = if (addressed) text else withPrevious(text, startedAt)
        return if (running && whole == text) null else Heard.Command(whole, continued = whole != text)
    }

    private fun stayAwake() {
        awakeUntil = now() + settings().idleTimeoutS
    }

    private fun endsCommand(text: String) =
        ActionParser.matchInstantStop(text) || ActionParser.matchInstantExit(text) || ActionParser.matchInstantClear(text) != null

    private fun withPrevious(text: String, startedAt: Double): String {
        if (command.isEmpty() || endsCommand(text)) return text
        val silence = startedAt - commandEndedAt
        val same = silence <= CONTINUE_S && startedAt - commandBeganAt <= SENTENCE_S || silence <= CALCULATION_S && goesOn(command, text)
        return if (same) "${command.trimEnd('.', '。', ' ')} $text" else text
    }

    /**
     * Speech from before `standby` is the rest of the command being worked on, not the sound that command starts.
     *
     * shortcut: if media was already playing, one of its utterances can still slip in per standby; an enrolled voice prevents that.
     */
    private fun finishesCommand(startedAt: Double, running: Boolean) =
        running && startedAt < standbyAt && command.isNotEmpty() && startedAt - commandEndedAt <= CONTINUE_S

    private companion object {
        /** Speech that resumes this soon after a command is the rest of the same sentence, spoken with a pause. */
        const val CONTINUE_S = 2.0

        /** No sentence takes longer than this: what still follows then is talk going on around the task. */
        const val SENTENCE_S = 12.0

        /** In a calculation the user may have to think. */
        const val CALCULATION_S = 30.0

        /** After the wake word on its own, the command is awaited this long. */
        const val CALL_S = 5.0
    }
}
