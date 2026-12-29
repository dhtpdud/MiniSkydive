package ai.miniskydive.app.service

import ai.miniskydive.app.brain.ActionCommand
import ai.miniskydive.app.brain.AppPreferences
import ai.miniskydive.app.brain.CalculatorDictation
import ai.miniskydive.app.brain.CoordinateMapper
import ai.miniskydive.app.brain.ScreenSnapshot
import ai.miniskydive.app.ui.MainActivity
import ai.miniskydive.app.ui.isTelevision
import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.media.AudioManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.util.DisplayMetrics
import android.view.Display
import android.view.KeyEvent
import android.view.View
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import androidx.core.os.bundleOf
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import kotlin.coroutines.resume
import kotlin.math.max
import kotlin.math.roundToInt
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.android.awaitFrame
import kotlinx.coroutines.delay
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

class MiniSkydiveAccessibilityService : AccessibilityService() {

    private val screenshotExecutor = Executors.newSingleThreadExecutor()
    private val frameSeq = AtomicInteger(0)

    override fun onServiceConnected() {
        super.onServiceConnected()
        activeInstance = this
        connectedHook?.invoke()
        if (!MainActivity.wasOpened && AppPreferences(this).connecting != null) { // Android has ended the app in the middle of that; it goes on there
            startActivity(Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        }
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Event stream unused; MiniSkydive operates on explicit voice/text tasks
    }

    override fun onInterrupt() {}

    private val mainHandler = Handler(Looper.getMainLooper())
    private val backHeld = Runnable { backHeldHook?.invoke() }

    /** Only a TV sends the keys here, see `xml-television`. */
    override fun onKeyEvent(event: KeyEvent): Boolean {
        if (event.keyCode != KeyEvent.KEYCODE_BACK || backHeldHook == null) return false
        if (event.action == KeyEvent.ACTION_DOWN) {
            if (event.repeatCount == 0) mainHandler.postDelayed(backHeld, BACK_HELD_MS)
        } else if (mainHandler.hasCallbacks(backHeld)) {
            mainHandler.removeCallbacks(backHeld)
            performGlobalAction(GLOBAL_ACTION_BACK) // a short press after all, which the app has not seen yet
        }
        return true
    }

    override fun onDestroy() {
        if (activeInstance === this) {
            activeInstance = null
        }
        screenshotExecutor.shutdownNow()
        super.onDestroy()
    }

    fun currentPhysicalSize(): Pair<Int, Int> {
        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        return try {
            val bounds = wm.maximumWindowMetrics.bounds
            bounds.width().coerceAtLeast(1) to bounds.height().coerceAtLeast(1)
        } catch (_: Exception) {
            val dm = DisplayMetrics()
            @Suppress("DEPRECATION")
            wm.defaultDisplay.getRealMetrics(dm)
            dm.widthPixels.coerceAtLeast(1) to dm.heightPixels.coerceAtLeast(1)
        }
    }

    /** By [SystemClock.uptimeMillis]. Android refuses the next screenshot for a while. */
    private var lastShotAt = 0L

    suspend fun captureScreenSnapshot(maxEdge: Int, jpegQuality: Int): ScreenSnapshot? {
        delay(lastShotAt + SHOT_INTERVAL_MS - SystemClock.uptimeMillis())
        val rawBitmap = try {
            // Frames and not a fixed time, because a slow device needs longer until the capsule is off the screen.
            withTimeoutOrNull(1000L) {
                withContext(Dispatchers.Main) {
                    overlayVisibilityHook?.invoke(false)
                    repeat(HIDDEN_AFTER_FRAMES) { awaitFrame() }
                }
            }
            withTimeoutOrNull(2500L) {
                val deferred = CompletableDeferred<Bitmap?>()
                lastShotAt = SystemClock.uptimeMillis()
                takeScreenshot(
                    Display.DEFAULT_DISPLAY,
                    screenshotExecutor,
                    object : TakeScreenshotCallback {
                        override fun onSuccess(result: ScreenshotResult) {
                            val hwBuf = result.hardwareBuffer
                            val bmp = try {
                                val wrapped = Bitmap.wrapHardwareBuffer(hwBuf, result.colorSpace)
                                wrapped?.copy(Bitmap.Config.ARGB_8888, false).also { wrapped?.recycle() }
                            } catch (_: Exception) {
                                null
                            } finally {
                                hwBuf.close()
                            }
                            deferred.complete(bmp)
                        }

                        override fun onFailure(errorCode: Int) {
                            deferred.complete(null)
                        }
                    }
                )
                deferred.await()
            }
        } finally {
            mainHandler.post { overlayVisibilityHook?.invoke(true) }
        } ?: return null

        return withContext(Dispatchers.Default) {
            val physW = rawBitmap.width
            val physH = rawBitmap.height
            val longest = max(physW, physH)
            val scaled = if (longest > maxEdge) {
                val ratio = maxEdge.toFloat() / longest.toFloat()
                val sw = (physW * ratio).roundToInt().coerceAtLeast(2)
                val sh = (physH * ratio).roundToInt().coerceAtLeast(2)
                Bitmap.createScaledBitmap(rawBitmap, sw, sh, true).also {
                    if (it !== rawBitmap) rawBitmap.recycle()
                }
            } else {
                rawBitmap
            }
            val out = ByteArrayOutputStream(96 * 1024)
            scaled.compress(Bitmap.CompressFormat.JPEG, jpegQuality, out)
            val w = scaled.width
            val h = scaled.height
            val look = brightness(scaled)
            scaled.recycle()
            ScreenSnapshot(
                jpegBytes = out.toByteArray(),
                width = w,
                height = h,
                physWidth = physW,
                physHeight = physH,
                seq = frameSeq.incrementAndGet(),
                look = look,
            )
        }
    }

    suspend fun performCommand(
        cmd: ActionCommand,
        snap: ScreenSnapshot?,
        onTouchFeedback: ((Float, Float) -> Unit)? = null,
    ): Boolean {
        val (curW, curH) = currentPhysicalSize()
        val physW = snap?.physWidth ?: curW
        val physH = snap?.physHeight ?: curH
        val frameW = snap?.width ?: physW
        val frameH = snap?.height ?: physH

        return when (cmd.verb) {
            "click", "move" -> {
                val (px, py) = CoordinateMapper.toPhysical(cmd.x, cmd.y, frameW, frameH, physW, physH)
                onTouchFeedback?.invoke(px, py)
                (cmd.verb == "click" && isTelevision() && clickNodeAt(px.toInt(), py.toInt())) ||
                    dispatchSinglePath(Path().apply { moveTo(px, py) }, durationMs = 55L)
            }
            "double_click" -> {
                val (px, py) = CoordinateMapper.toPhysical(cmd.x, cmd.y, frameW, frameH, physW, physH)
                onTouchFeedback?.invoke(px, py)
                val p1 = Path().apply { moveTo(px, py) }
                val p2 = Path().apply { moveTo(px, py) }
                val g = GestureDescription.Builder()
                    .addStroke(GestureDescription.StrokeDescription(p1, 0L, 45L))
                    .addStroke(GestureDescription.StrokeDescription(p2, 105L, 45L))
                    .build()
                awaitGesture(g)
            }
            "right_click" -> {
                val (px, py) = CoordinateMapper.toPhysical(cmd.x, cmd.y, frameW, frameH, physW, physH)
                onTouchFeedback?.invoke(px, py)
                dispatchSinglePath(Path().apply { moveTo(px, py) }, durationMs = 650L)
            }
            "hold" -> {
                val (px, py) = CoordinateMapper.toPhysical(cmd.x, cmd.y, frameW, frameH, physW, physH)
                onTouchFeedback?.invoke(px, py)
                dispatchSinglePath(Path().apply { moveTo(px, py) }, durationMs = cmd.ms.toLong())
            }
            "drag" -> {
                val (x1, y1) = CoordinateMapper.toPhysical(cmd.x, cmd.y, frameW, frameH, physW, physH)
                val (x2, y2) = CoordinateMapper.toPhysical(cmd.x2, cmd.y2, frameW, frameH, physW, physH)
                onTouchFeedback?.invoke(x1, y1)
                val path = Path().apply {
                    moveTo(x1, y1)
                    lineTo(x2, y2)
                }
                dispatchSinglePath(path, durationMs = 280L)
            }
            "scroll" -> {
                val (ax, ay) = CoordinateMapper.toPhysical(cmd.x, cmd.y, frameW, frameH, physW, physH)
                val vec = CoordinateMapper.computeNaturalScrollSwipe(ax, ay, cmd.dx, cmd.dy, physW, physH)
                val path = Path().apply {
                    moveTo(vec.startX, vec.startY)
                    lineTo(vec.endX, vec.endY)
                }
                dispatchSinglePath(path, durationMs = vec.durationMs)
            }
            "stroke", "circle", "ellipse" -> {
                if (cmd.points.size < 2) return false
                val path = Path()
                cmd.points.forEachIndexed { idx, (fx, fy) ->
                    val (px, py) = CoordinateMapper.toPhysical(fx, fy, frameW, frameH, physW, physH)
                    if (idx == 0) path.moveTo(px, py) else path.lineTo(px, py)
                }
                dispatchSinglePath(path, durationMs = (cmd.points.size * 18L).coerceIn(180L, 1200L))
            }
            "type" -> injectText(cmd.text)
            // On a TV `press down down center` is three keys. It ends at one that fails, or the rest would hit something else.
            "press" -> (if (isTelevision()) cmd.keys else cmd.keys.takeLast(1)).all { key ->
                executeKeyAction(key).also { if (cmd.keys.size > 1) delay(KEY_GAP_MS) }
            }
            "open_app" -> when {
                cmd.target.isEmpty() -> launchAppByName(cmd.text)
                "://" in cmd.target -> openWebUrl(cmd.target)
                else -> launchPackage(cmd.target)
            }
            "open_url" -> openWebUrl(cmd.text)
            else -> false
        }
    }

    private suspend fun dispatchSinglePath(path: Path, durationMs: Long): Boolean {
        val gesture = GestureDescription.Builder()
            .addStroke(GestureDescription.StrokeDescription(path, 0L, durationMs))
            .build()
        return awaitGesture(gesture)
    }

    private suspend fun awaitGesture(gesture: GestureDescription): Boolean =
        withTimeoutOrNull(2500L + (0 until gesture.strokeCount).maxOf { gesture.getStroke(it).run { startTime + duration } }) {
            suspendCancellableCoroutine { cont ->
                val accepted = dispatchGesture(
                    gesture,
                    object : GestureResultCallback() {
                        override fun onCompleted(gestureDescription: GestureDescription?) {
                            if (cont.isActive) cont.resume(true)
                        }

                        override fun onCancelled(gestureDescription: GestureDescription?) {
                            if (cont.isActive) cont.resume(false)
                        }
                    },
                    null
                )
                if (!accepted && cont.isActive) {
                    cont.resume(false)
                }
            }
        } ?: false

    private fun injectText(text: String): Boolean {
        if (text.isEmpty()) return false
        val root = rootInActiveWindow
        val target = root?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)?.takeIf { it.isEditable }
            ?: findFirstEditableNode(root)
            ?: return false

        val args = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
        }
        if (target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) {
            return true
        }
        // Fallback via system clipboard + paste action
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("miniskydive", text))
        target.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
        return target.performAction(AccessibilityNodeInfo.ACTION_PASTE)
    }

    private fun findFirstEditableNode(node: AccessibilityNodeInfo?): AccessibilityNodeInfo? {
        if (node == null) return null
        if (node.isEditable && node.isVisibleToUser) return node
        for (i in 0 until node.childCount) {
            val found = findFirstEditableNode(node.getChild(i))
            if (found != null) return found
        }
        return null
    }

    /** Presses what an app says is at this point. Few TV apps take touches. */
    private fun clickNodeAt(x: Int, y: Int): Boolean {
        val box = Rect()
        fun find(node: AccessibilityNodeInfo?): AccessibilityNodeInfo? {
            node?.getBoundsInScreen(box) ?: return null
            if (!node.isVisibleToUser || !box.contains(x, y)) return null
            for (i in node.childCount - 1 downTo 0) find(node.getChild(i))?.let { return it }
            return node.takeIf { it.isClickable }
        }
        return find(rootInActiveWindow)?.performAction(AccessibilityNodeInfo.ACTION_CLICK) ?: false
    }

    private val calculators by lazy {
        val named = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_APP_CALCULATOR)
        CALCULATORS + packageManager.queryIntentActivities(named, 0).map { it.activityInfo.packageName }
    }

    /** The buttons of the calculator that is in front, by [CalculatorDictation.keyOf]. Null = there is none. */
    fun calculatorKeys(): Map<Char, AccessibilityNodeInfo>? {
        val root = rootInActiveWindow?.takeIf { it.packageName?.toString() in calculators } ?: return null
        val keys = mutableMapOf<Char, AccessibilityNodeInfo>()
        fun collect(node: AccessibilityNodeInfo) {
            if (node.isVisibleToUser && node.isClickable) {
                CalculatorDictation.keyOf(node.viewIdResourceName.orEmpty(), node.text?.toString().orEmpty(), node.contentDescription?.toString().orEmpty())?.let { keys.putIfAbsent(it, node) }
            }
            for (i in 0 until node.childCount) node.getChild(i)?.let(::collect)
        }
        collect(root)
        return keys
    }

    suspend fun pressInCalculator(keys: String): Boolean {
        val buttons = calculatorKeys() ?: return false
        val pressed = keys.map { buttons[it] ?: return false }
        return pressed.all { button -> button.performAction(AccessibilityNodeInfo.ACTION_CLICK).also { delay(20L) } }
    }

    private fun pressDpad(globalAction: Int, direction: Int): Boolean {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) return performGlobalAction(globalAction)
        // shortcut: older versions let nobody press these keys, so this fails in apps that hide their items from
        // accessibility services, such as games; it can go when minSdk is 33
        val root = rootInActiveWindow ?: return false
        val focused = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
        if (direction == 0) return focused?.performAction(AccessibilityNodeInfo.ACTION_CLICK) ?: false
        return (focused ?: root).focusSearch(direction)?.performAction(AccessibilityNodeInfo.ACTION_FOCUS) ?: false
    }

    private fun changeVolume(direction: Int): Boolean {
        val audio = getSystemService(AudioManager::class.java)
        audio.adjustStreamVolume(AudioManager.STREAM_MUSIC, direction, AudioManager.FLAG_SHOW_UI)
        return !audio.isVolumeFixed
    }

    private fun executeKeyAction(key: String): Boolean {
        return when (key) {
            "back", "esc", "escape" -> performGlobalAction(GLOBAL_ACTION_BACK)
            "home" -> performGlobalAction(GLOBAL_ACTION_HOME)
            "recent", "recents", "apps" -> performGlobalAction(GLOBAL_ACTION_RECENTS)
            "notifications" -> performGlobalAction(GLOBAL_ACTION_NOTIFICATIONS)
            "enter", "return", "search", "send" -> {
                val root = rootInActiveWindow
                val node = root?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT) ?: findFirstEditableNode(root)
                if (isTelevision() && node?.isEditable != true) return executeKeyAction("center")
                node?.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id) ?: false
            }
            "up" -> pressDpad(GLOBAL_ACTION_DPAD_UP, View.FOCUS_UP)
            "down" -> pressDpad(GLOBAL_ACTION_DPAD_DOWN, View.FOCUS_DOWN)
            "left" -> pressDpad(GLOBAL_ACTION_DPAD_LEFT, View.FOCUS_LEFT)
            "right" -> pressDpad(GLOBAL_ACTION_DPAD_RIGHT, View.FOCUS_RIGHT)
            "center", "ok", "select" -> pressDpad(GLOBAL_ACTION_DPAD_CENTER, 0)
            "volume_up" -> changeVolume(AudioManager.ADJUST_RAISE)
            "volume_down" -> changeVolume(AudioManager.ADJUST_LOWER)
            "mute" -> changeVolume(AudioManager.ADJUST_TOGGLE_MUTE)
            "play_pause" -> {
                val audio = getSystemService(AudioManager::class.java)
                for (action in listOf(KeyEvent.ACTION_DOWN, KeyEvent.ACTION_UP)) {
                    audio.dispatchMediaKeyEvent(KeyEvent(action, KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE))
                }
                true
            }
            else -> false
        }
    }

    /** Apps made for TVs often have no ordinary entry, and the settings of a TV have none at all. */
    private fun launchIntent(pkg: String): Intent? {
        if (!isTelevision()) return packageManager.getLaunchIntentForPackage(pkg)
        return packageManager.getLeanbackLaunchIntentForPackage(pkg) ?: packageManager.getLaunchIntentForPackage(pkg)
            ?: Intent(Settings.ACTION_SETTINGS).setPackage(pkg).takeIf { it.resolveActivity(packageManager) != null }
    }

    /**
     * Types `line` into a new shell of Termux, as a keyboard would, and leaves Termux once `done` returns something.
     * Null when it cannot type there (no prompt or no text field appears) or when that takes too long.
     */
    suspend fun <T : Any> runInTermux(line: String, timeoutMs: Long, done: suspend () -> T?): T? {
        // ACTION_RUN opens a new shell: one that is there already shows its text only once it prints something, and may be busy.
        // CLEAR_TASK, because Termux shows no text at all in a window from before this service was running.
        startActivity(
            Intent(Intent.ACTION_RUN).setClassName(TERMUX, "$TERMUX.app.TermuxActivity")
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK)
        )
        val result = withTimeoutOrNull(timeoutMs) {
            var typed = false
            var left = TERMUX_PROMPT_MS // it unpacks itself first when it is new
            while (!typed && left > 0) {
                delay(TERMUX_LOOK_MS)
                typed = LOCAL_PROMPT.containsMatchIn(termuxScreen()) && typeIntoTermux(line)
                if (rootInActiveWindow?.packageName == TERMUX) left -= TERMUX_LOOK_MS // else Android may be asking the user something about it
            }
            var found: T? = null
            left = TERMUX_ANSWER_MS
            while (typed && found == null && left > 0) {
                delay(TERMUX_LOOK_MS)
                found = done()
                left -= TERMUX_LOOK_MS
            }
            found
        }
        for (i in 1..3) { // the first one may only close the keyboard
            if (rootInActiveWindow?.packageName != TERMUX) break
            performGlobalAction(GLOBAL_ACTION_BACK)
            delay(500L)
        }
        return result
    }

    private fun termuxNode(id: String): AccessibilityNodeInfo? = rootInActiveWindow?.takeIf { it.packageName == TERMUX }
        ?.findAccessibilityNodeInfosByViewId("$TERMUX:id/$id")?.firstOrNull()

    private fun termuxScreen(): String = termuxNode("terminal_view")?.contentDescription?.toString().orEmpty().trimEnd()

    private fun typeIntoTermux(line: String): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
            // Only text fields can be filled there. Termux has one beside its row of extra keys.
            val field = termuxNode("terminal_toolbar_text_input")
            if (field?.isFocused != true) {
                termuxNode("terminal_toolbar_view_pager")?.performAction(AccessibilityNodeInfo.ACTION_SCROLL_FORWARD)
                return false // it is there the next time
            }
            field.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, bundleOf(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE to "$line\n"))
            return field.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id)
        }
        val keyboard = inputMethod?.takeIf { it.currentInputEditorInfo?.packageName == TERMUX }?.currentInputConnection ?: return false
        keyboard.commitText("$line\n", 1, null)
        return true
    }

    private fun launchPackage(pkg: String): Boolean {
        startActivity((launchIntent(pkg) ?: return false).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        return true
    }

    /** See [ai.miniskydive.app.brain.ExecutorBridge.findApp]. Never this app itself. */
    suspend fun findApp(name: String): String {
        if (name.isEmpty()) {
            val front = rootInActiveWindow?.packageName?.toString().orEmpty()
            val home = packageManager.resolveActivity(Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_HOME), 0)?.activityInfo?.packageName
            require(front.isNotEmpty() && front != packageName && front != home && launchIntent(front) != null) {
                "there is no app on the screen that could be opened again: open it first, or give its name"
            }
            return front
        }
        return withContext(Dispatchers.Default) { // reading all the labels takes a while
            val wanted = plain(name)
            val known = APP_PACKAGES[wanted].orEmpty() + if ('.' in name) listOf(name) else emptyList()
            known.firstOrNull { it != packageName && launchIntent(it) != null } ?: run {
                val entries = listOf(Intent.CATEGORY_LAUNCHER, Intent.CATEGORY_LEANBACK_LAUNCHER).flatMap {
                    packageManager.queryIntentActivities(Intent(Intent.ACTION_MAIN).addCategory(it), 0)
                }
                val apps = entries.map { it.activityInfo.packageName to it.loadLabel(packageManager).toString() }.distinct().filter { it.first != packageName }
                val called = apps.filter { plain(it.second) == wanted }.map { it.first }.distinct()
                val similar = apps.map { it.second }.filter { wanted in plain(it) }.distinct().sortedBy { it.length }.take(6)
                require(called.size == 1) {
                    if (called.size > 1) "several apps are called \"$name\": open the right one, then use `here`"
                    else "no app is called exactly \"$name\"" + (if (similar.isEmpty()) "" else ", but there is ${similar.joinToString(", ")}") +
                        ". Once it is open, use `here`; a site needs its https:// address"
                }
                called.single()
            }
        }
    }

    private fun launchAppByName(rawName: String): Boolean {
        val query = rawName.trim().trim('"', '\'')
        if (query.isEmpty()) return false
        val pm = packageManager

        val candidates = mutableListOf<String>()
        APP_PACKAGES[plain(query)]?.let { candidates.addAll(it) }
        if (query.contains('.') && !query.contains(' ')) {
            candidates.add(query)
        }
        if (candidates.any(::launchPackage)) return true

        // Dynamic search across installed launcher apps (exact label match first, then >=2-char substring)
        val low = query.lowercase()
        val apps = pm.getInstalledApplications(0)
        val matched = apps.firstOrNull { info ->
            pm.getApplicationLabel(info).toString().lowercase() == low
        } ?: if (low.length >= 2) {
            apps.firstOrNull { info ->
                val label = pm.getApplicationLabel(info).toString().lowercase()
                label.contains(low) || (label.length >= 2 && low.contains(label))
            }
        } else {
            null
        }
        return matched != null && launchPackage(matched.packageName)
    }

    private fun openWebUrl(rawUrl: String): Boolean {
        var url = rawUrl.trim().trim('"', '\'')
        if (url.isEmpty()) return false
        if (!url.contains("://")) {
            url = "https://$url"
        }
        return try {
            val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            startActivity(intent)
            true
        } catch (_: Exception) {
            false
        }
    }

    companion object {
        @Volatile
        var activeInstance: MiniSkydiveAccessibilityService? = null

        /** Call it on the main thread. */
        @Volatile
        var overlayVisibilityHook: ((Boolean) -> Unit)? = null

        /** The service is there, for the first time or again. */
        @Volatile
        var connectedHook: (() -> Unit)? = null

        /** For a TV: BACK is being held on the remote control. While this is null, that key is left alone. */
        @Volatile
        var backHeldHook: (() -> Unit)? = null

        const val TERMUX = "com.termux"
        private const val TERMUX_LOOK_MS = 250L
        private const val TERMUX_PROMPT_MS = 60_000L
        private const val TERMUX_ANSWER_MS = 20_000L

        /** Termux's own "~/some/folder $" at the end. */
        private val LOCAL_PROMPT = Regex("(^|\\n)[~/.][^\\n]* \\$$")

        /** What the system demands, and a little more. */
        private val SHOT_INTERVAL_MS = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) 350L else 1_020L

        private const val BACK_HELD_MS = 600L
        private const val HIDDEN_AFTER_FRAMES = 3 // the app draws, then the screen follows
        private const val KEY_GAP_MS = 180L // for the focus to arrive

        private val CALCULATORS = listOf("com.sec.android.app.popupcalculator", "com.google.android.calculator", "com.android.calculator2")
        private val CALENDARS = listOf("com.samsung.android.calendar", "com.google.android.calendar", "com.android.calendar")

        /** Names are compared without spaces and capitals. */
        private fun plain(name: String) = name.lowercase().filterNot { it.isWhitespace() }

        private val APP_PACKAGES: Map<String, List<String>> = mapOf(
            "微信" to listOf("com.tencent.mm"),
            "wechat" to listOf("com.tencent.mm"),
            "qq" to listOf("com.tencent.mobileqq"),
            "小红书" to listOf("com.xingin.xhs"),
            "rednote" to listOf("com.xingin.xhs"),
            "抖音" to listOf("com.ss.android.ugc.aweme"),
            "tiktok" to listOf("com.zhiliaoapp.musically", "com.ss.android.ugc.aweme"),
            "淘宝" to listOf("com.taobao.taobao"),
            "京东" to listOf("com.jingdong.app.mall"),
            "拼多多" to listOf("com.xunmeng.pinduoduo"),
            "美团" to listOf("com.sankuai.meituan"),
            "饿了么" to listOf("me.ele"),
            "支付宝" to listOf("com.eg.android.AlipayGphone"),
            "alipay" to listOf("com.eg.android.AlipayGphone"),
            "高德地图" to listOf("com.autonavi.minimap"),
            "高德" to listOf("com.autonavi.minimap"),
            "百度地图" to listOf("com.baidu.BaiduMap"),
            "bilibili" to listOf("tv.danmaku.bili"),
            "b站" to listOf("tv.danmaku.bili"),
            "哔哩哔哩" to listOf("tv.danmaku.bili"),
            "微博" to listOf("com.sina.weibo"),
            "知乎" to listOf("com.zhihu.android"),
            "网易云音乐" to listOf("com.netease.cloudmusic"),
            "qq音乐" to listOf("com.tencent.qqmusic"),
            "飞书" to listOf("com.ss.android.lark"),
            "lark" to listOf("com.ss.android.lark"),
            "钉钉" to listOf("com.alibaba.android.rimet"),
            "腾讯会议" to listOf("com.tencent.wemeet.app"),
            "携程" to listOf("ctrip.android.view"),
            "滴滴" to listOf("com.sdu.didi.psnger"),
            "유튜브" to listOf("com.google.android.youtube", "com.google.android.youtube.tv"),
            "넷플릭스" to listOf("com.netflix.mediaclient", "com.netflix.ninja"),
            "카톡" to listOf("com.kakao.talk"),
            "카카오톡" to listOf("com.kakao.talk"),
            "크롬" to listOf("com.android.chrome"),
            "구글크롬" to listOf("com.android.chrome"),
            "브라우저" to listOf("com.sec.android.app.sbrowser", "com.android.chrome"),
            "지메일" to listOf("com.google.android.gm"),
            "인스타" to listOf("com.instagram.android"),
            "인스타그램" to listOf("com.instagram.android"),
            "페이스북" to listOf("com.facebook.katana"),
            "플레이스토어" to listOf("com.android.vending"),
            "구글지도" to listOf("com.google.android.apps.maps"),
            "계산기" to CALCULATORS,
            "계상기" to CALCULATORS, // so the speech recognition writes it
            "calculator" to CALCULATORS,
            "计算器" to CALCULATORS,
            "캘린더" to CALENDARS,
            "달력" to CALENDARS,
            "calendar" to CALENDARS,
            "日历" to CALENDARS,
            "설정" to listOf("com.android.settings", "com.android.tv.settings"),
            "浏览器" to listOf("com.android.chrome", "com.huawei.browser", "com.android.browser"),
            "chrome" to listOf("com.android.chrome"),
            "设置" to listOf("com.android.settings", "com.android.tv.settings"),
            "settings" to listOf("com.android.settings", "com.android.tv.settings"),
            "相机" to listOf("com.android.camera", "com.huawei.camera"),
            "相册" to listOf("com.google.android.apps.photos", "com.android.gallery3d"),
        )

        /** Of a much smaller copy, which is enough to notice changes. */
        fun brightness(picture: Bitmap): ByteArray {
            val small = Bitmap.createScaledBitmap(picture, (picture.width / 8).coerceAtLeast(1), (picture.height / 8).coerceAtLeast(1), true)
            val pixels = IntArray(small.width * small.height)
            small.getPixels(pixels, 0, small.width, 0, 0, small.width, small.height)
            if (small !== picture) small.recycle()
            return ByteArray(pixels.size) { i -> ((Color.red(pixels[i]) * 77 + Color.green(pixels[i]) * 150 + Color.blue(pixels[i]) * 29) shr 8).toByte() }
        }

        fun annotateCrosshairOnJpeg(snapshot: ScreenSnapshot, frameX: Float, frameY: Float, jpegQuality: Int): ScreenSnapshot {
            val src = BitmapFactory.decodeByteArray(snapshot.jpegBytes, 0, snapshot.jpegBytes.size) ?: return snapshot
            val mutable = src.copy(Bitmap.Config.ARGB_8888, true) ?: return snapshot
            src.recycle()
            val canvas = Canvas(mutable)
            val cx = frameX.coerceIn(0f, (mutable.width - 1).toFloat())
            val cy = frameY.coerceIn(0f, (mutable.height - 1).toFloat())
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(255, 56, 64)
                style = Paint.Style.STROKE
                strokeWidth = 3.5f
            }
            canvas.drawCircle(cx, cy, 16f, paint)
            canvas.drawLine(cx - 24f, cy, cx + 24f, cy, paint)
            canvas.drawLine(cx, cy - 24f, cx, cy + 24f, paint)
            val out = ByteArrayOutputStream(snapshot.jpegBytes.size + 4096)
            mutable.compress(Bitmap.CompressFormat.JPEG, jpegQuality, out)
            mutable.recycle()
            return snapshot.copy(jpegBytes = out.toByteArray())
        }
    }
}
