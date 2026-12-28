package ai.miniskydive.app.brain

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

data class ActionCommand(
    val verb: String,
    val raw: String,
    val x: Float = 0f,
    val y: Float = 0f,
    val x2: Float = 0f,
    val y2: Float = 0f,
    val dx: Int = 0,
    val dy: Int = 0,
    val rx: Float = 0f,
    val ry: Float = 0f,
    val angle: Float = 0f,
    val text: String = "",
    val button: String = "left",
    val keys: List<String> = emptyList(),
    val points: List<Pair<Float, Float>> = emptyList(),
    val ms: Int = 250,
    val color: String = "coral",
    val width: Float = 0f, // in screenshot pixels, 0 = the tool's own
    /** 0 = until it is cleared. */
    val ttlMs: Long = 8000L,
    val isOverlay: Boolean = false,
    /** The checked styling options of an overlay command, such as `size`, `font`, `tool` and `fill`. */
    val style: Map<String, String> = emptyMap(),
    /** The saved note (`M3`) or learned route (`#2`) that `remember` or `forget` is about. */
    val noteId: String = "",
    /** What `open_app` opens when the user has given it the name in `text`: a package or a web address. */
    val target: String = "",
) {
    /** `done "resting"`: the prompt asks for these words when the user told the assistant to stop or rest. */
    val isResting get() = verb == "done" && text.trim().startsWith("resting", ignoreCase = true)
}

object ActionParser {
    private val STOP_PHRASES = setOf(
        "停", "停下", "停一下", "停下来", "暂停", "停止", "停止操作", "停止运行",
        "别动", "不要动", "别乱动", "别点了", "别操作了", "别执行了",
        "算了", "取消", "不用了", "不做了", "结束", "结束任务", "退出操作", "退出任务",
        "stop", "cancel", "halt", "abort", "pause", "end",
        "멈춰", "멈춰줘", "멈춰주세요", "그만", "그만해", "그만해줘", "중지", "중단", "정지", "스톱", "취소", "취소해", "취소해줘", "됐어",
        "작업중지", "작업종료", "실행중지"
    )
    private val STOP_PATTERN = Regex(
        "(?:아니야?|no|不)?(?:(?:멈춰|멈추|그만|취소|중지|정지|스톱)[가-힣]{0,4}|(?:stop|cancel)(?:it|that|this|now)?" +
            "|(?:停|停止|停下|取消|算了)[吧了]?|(?:止めて|やめて|キャンセル)(?:ください)?)"
    )
    private val EXIT_PHRASES = setOf(
        "退出", "退出悬浮窗", "关闭悬浮窗", "关掉悬浮窗", "退出助手", "关闭助手", "关闭",
        "exit", "quit", "closeoverlay", "quitapp",
        "종료", "종료해", "종료해줘", "종료해주세요", "앱종료", "앱종료해줘", "캡슐종료", "캡슐종료해줘", "캡슐닫아줘"
    )
    private val CLEAR_KEYWORDS = listOf(
        "清除画笔", "擦掉", "清除墨迹", "清屏", "把画擦掉", "clear ink", "clear screen", "erase ink"
    )
    // The Korean ones only as the whole utterance: "지워줘" alone may be about what is on the screen.
    private val CLEAR_PHRASES = setOf(
        "clear", "그림지워", "그림지워줘", "낙서지워", "낙서지워줘", "표시지워", "표시지워줘", "화면에그린거지워줘", "화면그림지워줘"
    )

    /** Art tools, each with the plain command that carries it. */
    private val INK_TOOLS = mapOf(
        "pencil" to "pen", "charcoal" to "pen", "crayon" to "pen", "brush" to "pen", "oil" to "pen", "calligraphy" to "pen",
        "neon" to "pen", "highlighter" to "marker", "watercolor" to "marker", "airbrush" to "marker",
    )
    private val COLORS = mapOf(
        "coral" to "#FF685C", "amber" to "#FFB547", "gold" to "#F5C451", "sky" to "#38BDF8", "cyan" to "#22D3EE",
        "mint" to "#34D399", "emerald" to "#10B981", "green" to "#22C55E", "lime" to "#00FF00", "teal" to "#008080",
        "rose" to "#F472B6", "pink" to "#EC4899", "magenta" to "#FF00FF", "red" to "#EF4444", "crimson" to "#DC143C",
        "maroon" to "#800000", "violet" to "#A78BFA", "purple" to "#9333EA", "indigo" to "#4B0082", "blue" to "#3B82F6",
        "navy" to "#000080", "orange" to "#FB923C", "peach" to "#FFCBA4", "yellow" to "#FACC15", "cream" to "#FFF5DC",
        "beige" to "#F5F5DC", "tan" to "#D2B48C", "brown" to "#92400E", "chocolate" to "#D2691E", "white" to "#F8FAFC",
        "silver" to "#C0C0C0", "gray" to "#94A3B8", "grey" to "#94A3B8", "ink" to "#162235", "black" to "#111827",
    )
    private val HEX_COLOR = Regex("#[0-9a-fA-F]{6}")
    private val ON = setOf("on", "true")
    private val OFF = setOf("off", "false", "none", "transparent")
    private val FOREVER = setOf("0", "forever", "infinite", "infinity", "inf", "permanent", "always")
    private const val MAX_TTL_MS = 600_000L
    private val NUMBER_OPTIONS = mapOf(
        "size" to 4f..10_000f, "wrap" to 10f..10_000f, "spacing" to -200f..1000f,
        "weight" to 100f..900f, "opacity" to 0.05f..1f, "rotate" to -360f..360f,
    )
    private val CHOICE_OPTIONS = mapOf(
        "align" to setOf("left", "center", "right"),
        "anchor" to setOf("nw", "n", "ne", "w", "center", "e", "sw", "s", "se"),
        "anim" to setOf("none", "fade", "pop", "slide", "pulse", "shake"),
        "tool" to INK_TOOLS.keys + setOf("pen", "marker"),
    )
    private val SWITCH_OPTIONS = setOf("italic", "underline", "strike")
    private val EFFECT_OPTIONS = setOf("outline", "shadow", "glow", "bg") // on, off or a color
    private val STYLE_OPTIONS = NUMBER_OPTIONS.keys + CHOICE_OPTIONS.keys + SWITCH_OPTIONS + EFFECT_OPTIONS + setOf("font", "gradient", "fill")
    private val OVERLAY_OPTIONS = STYLE_OPTIONS + setOf("color", "width", "ttl")

    /** #RRGGBB for a color name or code, null for anything else. */
    fun hexColor(name: String): String? = COLORS[name.lowercase()] ?: name.takeIf { HEX_COLOR.matches(it) }

    /** Null means unusable. The option is then left out, because a styling typo must not cost the user the text itself. */
    private fun styleOption(key: String, raw: String): String? {
        val value = raw.trim()
        val low = value.lowercase()
        val number = NUMBER_OPTIONS[key]
        return when {
            number != null -> {
                val n = if (key == "weight") mapOf("normal" to "400", "bold" to "700")[low] ?: low else low
                n.replace(Regex("(?:px|pt|deg|°)$"), "").toFloatOrNull()?.takeIf { it.isFinite() }?.coerceIn(number)?.toString()
            }
            key in CHOICE_OPTIONS -> low.takeIf { it in CHOICE_OPTIONS.getValue(key) }
            key == "font" -> value.take(64).ifEmpty { null }
            low in ON -> "on".takeIf { key in SWITCH_OPTIONS || key in EFFECT_OPTIONS }
            low in OFF -> "off".takeIf { key in SWITCH_OPTIONS || key in EFFECT_OPTIONS }
            key in SWITCH_OPTIONS -> null
            else -> hexColor(value)
        }
    }

    private val CODE_FENCE_RE = Regex("^```.*$")
    private val QUOTED_NAME = Regex("^([\"'])([^\"']*)\\1\\s*[:：]\\s*([\"']?)(.*)\\3$") // `"NAME": STEPS`, as models like to write a skill
    private val NOTE_ID = Regex("^(skill|[MS]\\d+)\\s+", RegexOption.IGNORE_CASE)
    private val LEADING_BULLET_RE = Regex("^(?:[-*•]|\\d+[.)])\\s+")

    fun matchInstantStop(utterance: String): Boolean {
        val norm = utterance.trim().lowercase()
            .replace(Regex("[\\s。，！？,.!?…~～、]+"), "")
        return norm in STOP_PHRASES || STOP_PATTERN.matches(norm)
    }

    fun matchInstantExit(utterance: String): Boolean {
        val norm = utterance.trim().lowercase()
            .replace(Regex("[\\s。，！？,.!?…~～、]+"), "")
        return norm in EXIT_PHRASES
    }

    fun matchInstantClear(utterance: String): ActionCommand? {
        val norm = utterance.trim().lowercase()
        if (norm.replace(Regex("[\\s。，！？,.!?…~～、]+"), "") in CLEAR_PHRASES || CLEAR_KEYWORDS.any { norm.contains(it) }) {
            return ActionCommand(verb = "clear", raw = "clear", isOverlay = true)
        }
        return null
    }

    // "카톡 좀 열어 줘", "open KakaoTalk please". Korean names the app right before the verb.
    private const val KO_LEAD = "(?:(?:어|음|자|야|그럼|그러면|일단|우선|먼저|지금|빨리|그냥)[\\s,.~…]+)*"
    private const val KO_BEFORE_VERB = "\\s*(?:앱|어플|프로그램|창|사이트|홈페이지)?(?:을|를)?\\s*(?:(?:좀|하나|빨리|다시)\\s*)?"
    private const val KO_THAT_IS_ALL =
        "\\s*(?:줘|주라|주세요|주십시오|줄래|주실래|주겠니|주시겠어|달라|봐|봐\\s*줘|라|줄\\s*수\\s*있(?:어|니|나|을까))?요?[\\s.,!?~…]*"
    private const val LEAD = "(?:(?:hey|ok|okay|now|please|can you|could you|请|帮我|麻烦)[\\s,，]*)*"
    private const val NAMING = "(?:\\s*(?:up|the|my|一下)(?![a-z]))*\\s*"
    private const val THAT_IS_ALL = "(?:[\\s,]*(?:app|site|website|now|please|for me|一下|吧))*[\\s.,!?~…。，！？]*"

    /**
     * What `text` asks to open, if it asks for nothing else: "카톡 열어줘" but not "카톡 열고 엄마한테 전화해 줘".
     * With `name`, one that the user has chosen, only that. Then "켜 줘" will do too: for "라디오 켜 줘" opening an app may not be enough.
     */
    fun matchOpen(text: String, name: String? = null): String? {
        val said = said(name)
        val korean = "열자|열어|띄워|실행\\s*(?:해|시켜)" + if (name == null) "" else "|켜"
        val others = "打开|启动|\\b(?:open|launch" + if (name == null) ")\\b" else "|start|go to|visit|switch to)\\b|切到|切换|进入|回到|进一下|开一下"
        val request = "$KO_LEAD($said)$KO_BEFORE_VERB(?:$korean)$KO_THAT_IS_ALL|$LEAD(?:$others)$NAMING($said)$THAT_IS_ALL"
        return Regex(request, RegexOption.IGNORE_CASE).matchEntire(text.trim())?.groupValues?.drop(1)?.firstOrNull { it.isNotEmpty() }?.trim()
    }

    private val NOT_BEFORE_THE_END = Regex(
        "删|清空|卸载|发送|发出|提交|付款|支付|关闭|退出|重启|关机|\\b(?:delete|remove|send|submit|pay|purchase|close|quit|exit|kill|shutdown)\\b|" +
            "삭제|지우|지워|닫|종료|끄|꺼|보내|전송|제출|결제|구매|송금",
        RegexOption.IGNORE_CASE,
    )
    private const val KO_OPENS = "(?:열고|열자|띄우고|실행\\s*(?:하고|시키고)|(?:열어|띄워|실행\\s*(?:해|시켜)__ON__)(?!\\s*(?:져|졌|진|둔|놓은|놨|도|봤)" +
        "|\\s*(?:줘|달라)?(?:라?고)?\\s*(?:하면|했|그랬)))" // "카톡 열어줘 했는데 왜 ..." talks about it

    /** What `text` asks to open first of all while the user is still speaking: "카톡 열고 엄마한테 ...", "open KakaoTalk and ...". `name` as in [matchOpen]. */
    fun matchOpening(text: String, name: String? = null): String? {
        if (NOT_BEFORE_THE_END.containsMatchIn(text)) return null
        val korean = KO_OPENS.replace("__ON__", if (name == null) "" else "|켜")
        val others = "打开|启动|\\b(?:open|launch)\\b"
        // Without a verb behind it, a name may still go on: "open YouTube Mu-".
        val request = "$KO_LEAD(${said(name)})$KO_BEFORE_VERB$korean|$LEAD(?:$others)$NAMING(${said(name)})(?:\\s*[,，]|\\s+(?:and|then)\\b|\\s*(?:然后|并|再))"
        return Regex(request, RegexOption.IGNORE_CASE).find(text.trim())?.takeIf { it.range.first == 0 }?.groupValues?.drop(1)?.firstOrNull { it.isNotEmpty() }?.trim()
    }

    private fun said(name: String?) = name?.codePoints()?.toArray()?.map { String(Character.toChars(it)) }?.filter { it.isNotBlank() }
        ?.joinToString("\\s*", postfix = "(?![a-z0-9])") { Regex.escape(it) } ?: ".+?"

    // `parseLine` is lenient: "Press Enter to submit" and "Type your answer in the box" are commands to it.
    private const val REMOTE_KEY = "(?:up|down|left|right|center|ok|select|back|home|recent|enter|play_pause|volume_up|volume_down|mute)"
    private val NOTHING_ELSE = Regex(
        "(?:press|key|hotkey)\\s+(?:\\S+|$REMOTE_KEY(?:\\s+$REMOTE_KEY)+)" +
            "|[a-z_]+(?:\\s+(?:\"(?:[^\"\\\\]|\\\\.)*\"|'(?:[^'\\\\]|\\\\.)*'|[-\\d.,()]+(?:ms)?|left|right|middle|skill|here|rest|off|[MS#]\\d+|\\w+=\\S+))*",
        RegexOption.IGNORE_CASE,
    )

    /** The commands in `text`, if it is nothing else but them. */
    fun commandLines(text: String): List<ActionCommand> =
        text.lines().filter { it.isNotBlank() && !it.trim().startsWith("```") }.map { line ->
            parseLine(line)?.takeIf { NOTHING_ELSE.matches(LEADING_BULLET_RE.replace(line.trim(), "").trim()) } ?: return emptyList()
        }

    private val TEXT_VERBS = setOf("say", "speak", "type", "input", "open_app", "launch", "open_url", "browse", "done", "finish", "escalate", "background", "watch")
    private val QUOTING_VERBS = setOf("remember", "caption", "label") // those may have something before or after the text
    private val QUOTE = Regex("(?<!\\\\)\"")
    private val TEXT_BEGINS = Regex("^(?:(?:skill|[MS]\\d+|[-\\d.,()]+|\\w+=\\S+)\\s+)*\"", RegexOption.IGNORE_CASE)

    fun oddQuotes(text: String) = QUOTE.findAll(text).count() % 2 == 1

    private fun verbAndRest(line: String) =
        LEADING_BULLET_RE.replace(line.trim(), "").trim().let { it.substringBefore(' ').lowercase() to it.substringAfter(' ', "").trim() }

    /** Whether the quoted text of a command goes on in the next line, as models write a long message. */
    fun leavesTextOpen(line: String): Boolean {
        val (verb, rest) = verbAndRest(line)
        if (verb !in TEXT_VERBS + QUOTING_VERBS || !TEXT_BEGINS.containsMatchIn(rest) || !oddQuotes(rest)) return false
        return rest == "\"" || !rest.endsWith("\"") || rest.endsWith("\\\"") // `say "a 5" pipe"` is whole
    }

    /** Whether the text that [leavesTextOpen] is closed in the last of these lines. */
    fun closesText(lines: String) = !oddQuotes(lines) && (lines.endsWith("\"") || verbAndRest(lines).first in QUOTING_VERBS)

    fun tokenize(line: String): List<String> {
        val out = mutableListOf<String>()
        val sb = StringBuilder()
        var quote: Char? = null
        var i = 0
        while (i < line.length) {
            val c = line[i]
            if (quote != null) {
                if (c == '\\' && i + 1 < line.length) {
                    val next = line[i + 1]
                    when (next) {
                        'n' -> sb.append('\n')
                        't' -> sb.append('\t')
                        '"', '\'', '\\' -> sb.append(next)
                        else -> {
                            sb.append('\\')
                            sb.append(next)
                        }
                    }
                    i += 2
                    continue
                } else if (c == quote) {
                    quote = null
                    i++
                    continue
                } else {
                    sb.append(c)
                }
            } else {
                when {
                    c == '"' || c == '\'' -> quote = c
                    c.isWhitespace() -> {
                        if (sb.isNotEmpty()) {
                            out.add(sb.toString())
                            sb.clear()
                        }
                    }
                    else -> sb.append(c)
                }
            }
            i++
        }
        if (sb.isNotEmpty()) {
            out.add(sb.toString())
        }
        return out
    }

    fun parseLine(rawLine: String): ActionCommand? {
        var line = rawLine.trim()
        if (line.isEmpty() || CODE_FENCE_RE.matches(line) || line.startsWith("#") || line.startsWith("//")) {
            return null
        }
        line = LEADING_BULLET_RE.replace(line, "").trim()
        if (line.isEmpty()) return null

        val tokens = tokenize(line)
        if (tokens.isEmpty()) return null
        val verbRaw = tokens[0].lowercase()
        val argsRaw = tokens.drop(1)

        // Separate trailing `key=value` style options for drawing/overlay commands
        val opts = mutableMapOf<String, String>()
        val pos = mutableListOf<String>()
        for (tok in argsRaw) {
            val eq = tok.indexOf('=')
            if (eq > 0 && tok.substring(0, eq).lowercase() in OVERLAY_OPTIONS) {
                opts[tok.substring(0, eq).lowercase()] = tok.substring(eq + 1)
            } else {
                pos.add(tok)
            }
        }
        val style = opts.filterKeys { it in STYLE_OPTIONS }
            .mapNotNull { (key, value) -> styleOption(key, value)?.let { key to it } }.toMap()
        val color = opts["color"]?.takeIf { hexColor(it) != null } ?: style["fill"] ?: if (verbRaw == "label") "" else "coral"
        // 0 = the tool's own width.
        val strokeW = opts["width"]?.lowercase()?.removeSuffix("px")?.toFloatOrNull()?.takeIf { it > 0f }?.coerceIn(1f, 400f) ?: 0f
        val ttl = opts["ttl"]?.lowercase()?.removeSuffix("ms").let { raw ->
            if (raw in FOREVER) 0L else raw?.toFloatOrNull()?.toLong()?.coerceIn(800L, MAX_TTL_MS)
        }
        val hasOverlayStyle = opts.isNotEmpty()

        return try {
            when (verbRaw) {
                "noop", "standby", "play" -> ActionCommand(verb = verbRaw, raw = line)
                "remember" -> { // `remember "text"`, `remember skill "text"`, or `remember M3 "text"` to replace M3
                    val rest = line.drop(tokens[0].length).trim()
                    val id = NOTE_ID.find(rest)?.value.orEmpty()
                    val quoted = rest.removePrefix(id).let { if (id.startsWith("s", ignoreCase = true)) it.replace(QUOTED_NAME, "$2: $4") else it }
                    val text = extractRestPayload(quoted, "", tokenize(quoted))
                    if (text.isBlank()) null else ActionCommand(verb = verbRaw, raw = line, text = text, noteId = id.trim().uppercase().let { if (it == "SKILL") "S" else it })
                }
                "forget", "open_skill", "move_old" -> if (pos.isEmpty()) null else ActionCommand(verb = verbRaw, raw = line, noteId = pos.joinToString(" ").uppercase())
                "quick_open" -> { // `quick_open "name, other name" here`, or an app's name or a web address instead of `here`
                    val names = pos.firstOrNull().orEmpty().split(",").map { it.trim() }.filter { it.isNotEmpty() }
                    val what = pos.drop(1).joinToString(" ").trim()
                    if (names.isEmpty() || what.isEmpty()) null else ActionCommand(verb = verbRaw, raw = line, keys = names, text = what)
                }
                "escalate", "find_old", "background", "watch" -> ActionCommand(verb = verbRaw, raw = line, text = pos.joinToString(" "))
                "clear" -> ActionCommand(verb = "clear", raw = line, isOverlay = true)
                "hold" -> { // a finger that stays down, mostly in games
                    val ms = (pos.getOrNull(2)?.removeSuffix("ms")?.toFloatOrNull()?.roundToInt() ?: 650).coerceIn(60, 5000)
                    ActionCommand(verb = "hold", raw = line, x = pos[0].trim(',').toFloat(), y = pos[1].trim(',').toFloat(), ms = ms)
                }
                "wait", "sleep" -> {
                    // `wait rest`: until the user has finished their sentence, which ends any wait
                    val ms = if (pos.firstOrNull().equals("rest", ignoreCase = true)) 4000 else (pos.firstOrNull()?.toFloatOrNull()?.roundToInt() ?: 350).coerceIn(0, 5000)
                    ActionCommand(verb = "wait", raw = line, ms = ms)
                }
                "say", "speak" -> {
                    val text = extractRestPayload(line, tokens[0], pos)
                    if (text.isBlank()) null else ActionCommand(verb = "say", raw = line, text = text)
                }
                "done", "finish" -> {
                    val text = extractRestPayload(line, tokens[0], pos)
                    ActionCommand(verb = "done", raw = line, text = text)
                }
                "caption" -> {
                    val text = pos.joinToString(" ").trim()
                    if (text.isBlank()) null else ActionCommand(
                        verb = "caption", raw = line, text = text, color = color,
                        ttlMs = if (ttl == 0L) 20_000L else (ttl ?: 10_000L).coerceIn(2000L, 20_000L), isOverlay = true
                    )
                }
                "label" -> {
                    if (pos.size < 3) return null
                    val text = pos.drop(2).joinToString(" ")
                    if (text.isBlank()) null else ActionCommand(
                        verb = "label",
                        raw = line,
                        x = pos[0].toFloat(),
                        y = pos[1].toFloat(),
                        text = text,
                        color = color,
                        ttlMs = ttl ?: (text.length * 100L).coerceIn(10_000L, 40_000L), // text needs time to be read
                        isOverlay = true,
                        style = style,
                    )
                }
                "click", "tap" -> {
                    if (pos.size < 2) return null
                    val btn = pos.getOrNull(2)?.lowercase() ?: "left"
                    ActionCommand(
                        verb = if (btn == "right") "right_click" else "click",
                        raw = line,
                        x = pos[0].toFloat(),
                        y = pos[1].toFloat(),
                        button = btn,
                    )
                }
                "double_click", "double", "double_tap" -> {
                    if (pos.size < 2) return null
                    ActionCommand(verb = "double_click", raw = line, x = pos[0].toFloat(), y = pos[1].toFloat())
                }
                "right_click", "long_press", "longpress" -> {
                    if (pos.size < 2) return null
                    ActionCommand(verb = "right_click", raw = line, x = pos[0].toFloat(), y = pos[1].toFloat(), button = "right")
                }
                "move" -> {
                    if (pos.size < 2) return null
                    ActionCommand(verb = "move", raw = line, x = pos[0].toFloat(), y = pos[1].toFloat())
                }
                "drag", "swipe" -> {
                    if (pos.size < 4) return null
                    ActionCommand(
                        verb = "drag",
                        raw = line,
                        x = pos[0].toFloat(),
                        y = pos[1].toFloat(),
                        x2 = pos[2].toFloat(),
                        y2 = pos[3].toFloat(),
                    )
                }
                "scroll" -> {
                    if (pos.size < 4) return null
                    ActionCommand(
                        verb = "scroll",
                        raw = line,
                        x = pos[0].toFloat(),
                        y = pos[1].toFloat(),
                        dx = pos[2].toFloat().roundToInt(),
                        dy = pos[3].toFloat().roundToInt(),
                    )
                }
                "type", "input" -> {
                    val text = extractRestPayload(line, tokens[0], argsRaw)
                    if (text.isEmpty()) null else ActionCommand(verb = "type", raw = line, text = text)
                }
                "press", "key", "hotkey" -> {
                    if (pos.isEmpty()) return null
                    val keys = pos.flatMap { it.split("+") }.map { it.trim().lowercase() }.filter { it.isNotEmpty() }
                    if (keys.isEmpty()) null else ActionCommand(verb = "press", raw = line, keys = keys)
                }
                "open_app", "launch" -> {
                    val app = extractRestPayload(line, tokens[0], pos)
                    if (app.isBlank()) null else ActionCommand(verb = "open_app", raw = line, text = app)
                }
                "open_url", "browse" -> {
                    val url = extractRestPayload(line, tokens[0], pos)
                    if (url.isBlank()) null else ActionCommand(verb = "open_url", raw = line, text = url)
                }
                "pen", "marker", "stroke", "curve", "line", in INK_TOOLS -> {
                    val nums = pos.mapNotNull { it.toFloatOrNull() }
                    if (nums.size < 4) return null
                    val pts = mutableListOf<Pair<Float, Float>>()
                    var idx = 0
                    while (idx + 1 < nums.size) {
                        pts.add(nums[idx] to nums[idx + 1])
                        idx += 2
                    }
                    val overlayOnly = verbRaw == "pen" || verbRaw == "marker" || verbRaw in INK_TOOLS || hasOverlayStyle
                    val tool = verbRaw.takeIf { it in INK_TOOLS } ?: style["tool"]
                    ActionCommand(
                        verb = if (overlayOnly) INK_TOOLS[tool] ?: if (verbRaw == "marker") "marker" else "pen" else "stroke",
                        raw = line,
                        points = pts,
                        color = color,
                        width = strokeW,
                        ttlMs = ttl ?: 10_000L,
                        isOverlay = overlayOnly,
                        style = if (tool == null) style else style + ("tool" to tool),
                    )
                }
                "circle" -> {
                    if (pos.size < 3) return null
                    val cx = pos[0].toFloat()
                    val cy = pos[1].toFloat()
                    val r = pos[2].toFloat().coerceAtLeast(2f)
                    val segs = (pos.getOrNull(3)?.toIntOrNull() ?: 28).coerceIn(12, 64)
                    val pts = (0..segs).map { i ->
                        val th = 2.0 * PI * i / segs
                        (cx + (r * cos(th)).toFloat()) to (cy + (r * sin(th)).toFloat())
                    }
                    ActionCommand(
                        verb = if (hasOverlayStyle) "pen" else "circle",
                        raw = line,
                        x = cx,
                        y = cy,
                        rx = r,
                        ry = r,
                        points = pts,
                        color = color,
                        width = strokeW,
                        ttlMs = ttl ?: 10_000L,
                        isOverlay = hasOverlayStyle,
                        style = style,
                    )
                }
                "ellipse" -> {
                    if (pos.size < 4) return null
                    val cx = pos[0].toFloat()
                    val cy = pos[1].toFloat()
                    val rx = pos[2].toFloat().coerceAtLeast(2f)
                    val ry = pos[3].toFloat().coerceAtLeast(2f)
                    val angDeg = pos.getOrNull(4)?.toFloatOrNull() ?: 0f
                    val rad = angDeg * PI / 180.0
                    val cs = cos(rad)
                    val sn = sin(rad)
                    val segs = 32
                    val pts = (0..segs).map { i ->
                        val th = 2.0 * PI * i / segs
                        val lx = rx * cos(th)
                        val ly = ry * sin(th)
                        val px = cx + (lx * cs - ly * sn).toFloat()
                        val py = cy + (lx * sn + ly * cs).toFloat()
                        px to py
                    }
                    ActionCommand(
                        verb = if (hasOverlayStyle) "pen" else "ellipse",
                        raw = line,
                        x = cx,
                        y = cy,
                        rx = rx,
                        ry = ry,
                        angle = angDeg,
                        points = pts,
                        color = color,
                        width = strokeW,
                        ttlMs = ttl ?: 10_000L,
                        isOverlay = hasOverlayStyle,
                        style = style,
                    )
                }
                else -> null
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun extractRestPayload(line: String, verbToken: String, fallbackTokens: List<String>): String {
        val afterVerb = line.removePrefix(verbToken).trim()
        if (afterVerb.length >= 2 && (
                (afterVerb.startsWith("\"") && afterVerb.endsWith("\"")) ||
                    (afterVerb.startsWith("'") && afterVerb.endsWith("'"))
                )
        ) {
            return tokenize(afterVerb).firstOrNull() ?: afterVerb.substring(1, afterVerb.length - 1)
        }
        return fallbackTokens.joinToString(" ").trim()
    }
}

/** Incremental SSE token chunk -> complete ActionCommand emitter. */
class LineActionParser {
    private val buffer = StringBuilder()

    /** The lines so far of a command whose quoted text is still open. */
    private val text = mutableListOf<String>()

    private fun consume(line: String): List<ActionCommand> {
        if (text.isEmpty()) {
            if (!ActionParser.leavesTextOpen(line)) return listOfNotNull(ActionParser.parseLine(line))
            text += line.trimEnd()
            return emptyList()
        }
        if (ActionParser.commandLines(line).isNotEmpty()) return closeText() + consume(line) // its quote was forgotten
        text += line.trimEnd()
        return if (ActionParser.closesText(text.joinToString("\n"))) closeText() else emptyList()
    }

    private fun closeText(): List<ActionCommand> {
        val line = text.joinToString("\\n")
        text.clear()
        return listOfNotNull(ActionParser.parseLine(if (ActionParser.oddQuotes(line)) "$line\"" else line))
    }

    fun feed(chunk: String): List<ActionCommand> {
        buffer.append(chunk)
        val out = mutableListOf<ActionCommand>()
        while (true) {
            val nl = buffer.indexOf("\n")
            if (nl < 0) break
            val line = buffer.substring(0, nl)
            buffer.delete(0, nl + 1)
            out.addAll(consume(line))
        }
        return out
    }

    fun flush(): List<ActionCommand> {
        val rest = if (buffer.isBlank()) emptyList() else consume(buffer.toString())
        buffer.clear()
        return if (text.isEmpty()) rest else rest + closeText()
    }
}
