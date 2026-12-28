package ai.miniskydive.app.brain

import kotlinx.coroutines.delay
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.math.BigDecimal
import java.util.regex.Pattern

/** Arithmetic as far as it has been said. */
class Dictation(
    val namesIt: Boolean, // begins with the calculator
    val opens: Boolean, // and wants it opened
    val keys: String, // everything that was understood, "=" last if the result is asked for
    val settled: String, // only as far as the last operator: the number after it may still be growing
    val unfinished: Boolean, // waits for a number
    val rest: String, // from the first word that is not arithmetic
)

/**
 * Arithmetic dictated to the calculator app, typed and corrected while the user is still speaking, as in the desktop app (calculator.py).
 * Without the model: its answer takes a second or more and starts over at every pause, by when the user is two numbers ahead.
 */
class CalculatorDictation(
    private val bridge: ExecutorBridge,
    private val clock: () -> Double,
    /** Ends the task that reads out the result so far. */
    private val stopTask: () -> Unit,
    /** For the AI, which must not do it again. */
    private val note: (speech: String, did: String) -> Unit,
) {
    private var typed = "" // what the calculator holds from us, "" = unknown
    private var sentence = 0.0
    private var opened = false // once per sentence: one that stays in the background must not be opened again and again
    private var openedAt = Double.NEGATIVE_INFINITY
    private val lock = Mutex()

    /** Something else has touched the screen. */
    fun forget() {
        typed = ""
    }

    /** Whether `text` can only be the rest of the calculation `before`, however long the user has been thinking. */
    fun goesOn(before: String, text: String): Boolean {
        if (typed.isEmpty() && !opened) return false
        val said = parse(before)
        val both = parse("$before $text")
        return said.rest.isEmpty() &&
            2 * both.rest.length <= letters(text).length && // not "은행 열어줘", which also begins with "은"
            (GOES_ON.matcher(text).lookingAt() || said.unfinished && both.keys != said.keys)
    }

    /** False = `text` is not arithmetic, at least not yet. */
    fun concerns(text: String, ended: Boolean) = concerns(parse(text), ended)

    private fun concerns(said: Dictation, ended: Boolean) = said.settled.isNotEmpty() || said.namesIt && (ended || said.rest.length <= HALF_HEARD)

    /** Does what `text` dictates so far. True = nothing in it is left for the model. */
    suspend fun follow(text: String, startedAt: Double, continues: Boolean, ended: Boolean): Boolean {
        val said = parse(text)
        if (!concerns(said, ended)) return false
        return lock.withLock {
            if (!continues && startedAt != sentence) {
                sentence = startedAt
                opened = false
                typed = "" // the user may have used the calculator since
            }
            if (said.opens && !opened) {
                if (!bridge.calculatorInFront()) {
                    stopTask()
                    if (!bridge.executeAction(ActionCommand("open_app", OPEN, text = NAME), null)) return false
                    note(text, OPEN)
                    openedAt = clock()
                }
                opened = true
            }
            if (!bridge.calculatorInFront() && clock() - openedAt >= OPENS_S) {
                return !said.opens && said.settled.isEmpty() && !ended // "계산기 1": in a moment that will be "열고"
            }
            stopTask()
            val final = ended && said.rest.isEmpty() // of "193202 52" the first number is just as doubtful as the second
            val keys = if (final) said.keys else said.settled
            if (keys.isNotEmpty() && if (final) keys != typed else !typed.startsWith(keys)) {
                while (ended && !bridge.calculatorInFront()) {
                    if (clock() - openedAt >= OPENS_S) return false
                    delay(50L)
                }
                if (bridge.calculatorInFront() && !type(text, keys) && ended) return false
                if (ended && (said.rest.isNotEmpty() || keys.endsWith("="))) delay(SETTLE_MS) // the model takes over, and must see what was typed
            }
            !ended || final && !keys.endsWith("=") // it reads out a result, and does what is not arithmetic
        }
    }

    private suspend fun type(text: String, keys: String): Boolean {
        // Not every calculator replaces an operator by the next one, so a correction begins anew.
        val clear = typed.isEmpty() || !keys.startsWith(typed)
        val more = if (clear) keys else keys.drop(typed.length)
        typed = "" // in case this is interrupted
        if (!bridge.pressInCalculator(more, clear)) return false
        typed = keys
        note(text, "type \"$more\"")
        return true
    }

    companion object {
        private const val NAME = "계산기"
        private const val OPEN = "open_app \"$NAME\""
        private const val HALF_HEARD = 3 // so many letters at the end may be the beginning of the next word ("더", "불러", "난눔")
        private const val OPENS_S = 5.0 // it may take so long to appear
        private const val SETTLE_MS = 420L

        // shortcut: Korean and symbols only; other languages go to the model as before. Add their words here if they are needed.
        // The odd spellings are what the speech recognition really makes of these words.
        private const val LIKE_MINUS = "(?:[배백매애]기|배이)(?![가-힣])" // words of their own as well, so only right after a number in digits
        private val OPERATORS = linkedMapOf(
            '+' to "[더터]\\s*하\\s*기|[플블]러스|\\+",
            '-' to "빼\\s*기|$LIKE_MINUS|마이너스|[-−]",
            '*' to "곱\\s*하\\s*기|[×*]",
            '/' to "나누\\s*기|[÷/]",
        )
        private val OPERATOR = OPERATORS.values.joinToString("|") { "(?:$it)" }
        private const val NO = "아니(?:야|요|다|지|에요)?|아냐"
        private const val RESULT = "은요?|는요?|분|이야|얼\\s*마\\s*(?:이?야|이?에요|예요|지|죠|니|인가요?)?|계산\\s*(?:해|하)\\s*(?:줘|주세요|봐|면)?|해\\s*(?:줘|주세요|봐)|결과[는가]?|답은?|[?？]"
        private const val FILLER = "[\\s.,!~…。，、！]+|아+|어+|음+|흠+|(?:그|저|자|참)(?![가-힣])|원|그리고|잠깐만?"
        private val TOKEN = Pattern.compile("(?<no>$NO)|(?<operator>$OPERATOR)|(?<result>$RESULT)|(?<filler>$FILLER)|(?<digit>(?=[\\d영공일이삼사오육륙칠팔구십백천만억조]))")
        private val GOES_ON = Pattern.compile("(?:$FILLER)*(?:$NO|$OPERATOR|$RESULT)")
        private val CALCULATOR = Pattern.compile("[^\\p{L}\\p{N}]*계[산상]\\s*기\\s*(?:를|을|에서|에다|에|로)?\\s*(?:좀\\s*)?")
        private val OPENING = Pattern.compile("(?:열\\s*[고어]|켜(?!\\s*지)\\s*고?|띄우고|띄워|틀고|틀어|실행\\s*(?:하고|해))서?\\s*(?:줘요?|주세요|주고|줄래|봐)?")
        private val AFTER_DIGIT = Regex("\\d[^\\p{L}\\p{N}]*$")

        private val DIGITS = "영일이삼사오육칠팔구".withIndex().associate { (i, d) -> d to i } + mapOf('공' to 0, '륙' to 6)
        private val TENS = mapOf('십' to 10L, '백' to 100L, '천' to 1000L)
        private val MYRIADS = mapOf('만' to 10_000L, '억' to 100_000_000L, '조' to 1_000_000_000_000L)
        private val NUMBER_PART = Pattern.compile("\\s*(\\d[\\d,]*(?:\\s000)*(?:\\.\\d+)?|[영공일이삼사오육륙칠팔구십백천만억조])")

        private fun letters(text: String) = text.filter { it.isLetterOrDigit() }

        /** The number at `from` as digits, and where it ends: "5만 3천", "천구백삼십이" and "1,932" are one, "1932 52" are two. */
        private fun number(text: String, from: Int): Pair<String, Int> {
            var at = from
            var total = BigDecimal.ZERO
            var part = BigDecimal.ZERO
            var digit: BigDecimal? = null
            val m = NUMBER_PART.matcher(text)
            while (at < text.length && m.region(at, text.length).lookingAt()) {
                val piece = m.group(1)!!.filterNot { it == ',' || it.isWhitespace() } // "3 000" is how the recognition may write 3천
                val ten = TENS[piece[0]]
                val myriad = MYRIADS[piece[0]]
                when {
                    ten != null -> {
                        part += (digit ?: BigDecimal.ONE) * BigDecimal(ten)
                        digit = null
                    }
                    myriad != null -> {
                        total += (part + (digit ?: BigDecimal.ZERO)).let { if (it.signum() == 0) BigDecimal.ONE else it } * BigDecimal(myriad)
                        part = BigDecimal.ZERO
                        digit = null
                    }
                    digit != null -> break
                    else -> digit = DIGITS[piece[0]]?.let { BigDecimal(it) } ?: BigDecimal(piece)
                }
                at = m.end()
            }
            return (total + part + (digit ?: BigDecimal.ZERO)).stripTrailingZeros().toPlainString() to at
        }

        fun parse(text: String): Dictation {
            val named = CALCULATOR.matcher(text).run { if (lookingAt()) end() else -1 }
            var at = named.coerceAtLeast(0)
            val opened = named >= 0 && OPENING.matcher(text).region(at, text.length).run { lookingAt().also { if (it) at = end() } }
            val said = mutableListOf<String>()
            fun isOperator(i: Int) = said[i].length == 1 && said[i][0] in OPERATORS
            var corrects = false
            var asks = false
            val m = TOKEN.matcher(text)
            while (at < text.length && m.region(at, text.length).lookingAt()) {
                var afterOperator = said.isNotEmpty() && isOperator(said.lastIndex)
                var end = m.end()
                when {
                    m.group("no") != null -> corrects = said.isNotEmpty()
                    m.group("operator") != null -> {
                        val word = m.group()
                        if (Regex(LIKE_MINUS).matches(word) && !AFTER_DIGIT.containsMatchIn(text.substring(0, at))) break
                        val sign = OPERATORS.entries.first { Regex(it.value).matches(word) }.key
                        if (corrects && said.size >= 3 && !afterOperator) {
                            said.removeAt(said.lastIndex) // "더하기 52 아니 빼기 30" takes the 52 back as well
                            afterOperator = true
                        }
                        if (said.isEmpty() || corrects && !afterOperator) break // nothing to go on from
                        if (afterOperator) {
                            if (sign == '-' && !corrects) break // maybe a negative number, which takes other keys
                            said[said.lastIndex] = sign.toString()
                        } else {
                            said += sign.toString()
                        }
                        corrects = false
                        asks = false
                    }
                    m.group("result") != null -> asks = said.size >= 3 && !afterOperator
                    m.group("digit") != null -> {
                        val (number, until) = number(text, at)
                        if (said.isNotEmpty() && afterOperator == corrects) break // two numbers side by side, or "곱하기 아니 53": what is wrong there?
                        if (corrects) said[said.lastIndex] = number else said += number
                        end = until
                        corrects = false
                        asks = false
                    }
                }
                at = end
            }
            val last = said.indices.lastOrNull(::isOperator)?.plus(1) ?: 0
            return Dictation(
                namesIt = named >= 0,
                opens = opened || named >= 0 && last > 0,
                keys = said.joinToString("") + if (asks) "=" else "",
                settled = said.take(last).joinToString(""),
                unfinished = corrects || said.isEmpty() || isOperator(said.lastIndex),
                rest = letters(text.substring(at)),
            )
        }

        private val KEY_WORDS = mapOf(
            '+' to "+ 더하기 plus add 加 加号", '-' to "- − – 빼기 minus subtract 减 减号", '*' to "× * 곱하기 multiply times 乘 乘号",
            '/' to "÷ / 나누기 divide 除 除以 除号", '=' to "= 등호 같음 계산 equals equal 等于 等号", '.' to ". 소수점 point dot 点 小数点",
            'C' to "c ac 초기화 지우기 clear 清除 清空",
        ).flatMap { (key, words) -> words.split(' ').map { it to key } }.toMap()

        // Those of Google's and Samsung's calculators.
        private val KEY_IDS = mapOf(
            "op_add" to '+', "op_sub" to '-', "op_mul" to '*', "op_div" to '/', "eq" to '=', "dec_point" to '.', "clr" to 'C',
            "add" to '+', "sub" to '-', "mul" to '*', "div" to '/', "equal" to '=', "dot" to '.', "clear" to 'C',
        )
        private val DIGIT_ID = Regex("(?:digit_|0)([0-9])")

        /** The key of a calculator that a button on the screen is: a digit, an operator, `=`, `.`, or `C` for clear. */
        fun keyOf(viewId: String, text: String, description: String): Char? {
            for (label in listOf(text, description).map { it.trim().lowercase() }) {
                if (label.length == 1 && label[0] in '0'..'9') return label[0]
                KEY_WORDS[label]?.let { return it }
            }
            if (text.trim().toIntOrNull() != null) return null // "00"
            val id = viewId.substringAfterLast('/').removePrefix("calc_keypad_btn_")
            return KEY_IDS[id] ?: DIGIT_ID.matchEntire(id)?.groupValues?.get(1)?.single()
        }
    }
}
