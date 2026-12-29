package ai.miniskydive.app.service

import ai.miniskydive.app.R
import ai.miniskydive.app.brain.ActionCommand
import ai.miniskydive.app.brain.AgentSettings
import ai.miniskydive.app.brain.AppControl
import ai.miniskydive.app.brain.AppPreferences
import ai.miniskydive.app.brain.BrainState
import ai.miniskydive.app.brain.ExecutorBridge
import ai.miniskydive.app.brain.Heard
import ai.miniskydive.app.brain.LlmConfig
import ai.miniskydive.app.brain.OpenAICompatibleClient
import ai.miniskydive.app.brain.ScreenSnapshot
import ai.miniskydive.app.brain.SkydiveMobileBrain
import ai.miniskydive.app.brain.TermuxSetup
import ai.miniskydive.app.ui.Box
import ai.miniskydive.app.ui.InkOverlayView
import ai.miniskydive.app.ui.Look
import ai.miniskydive.app.ui.MainActivity
import ai.miniskydive.app.ui.addFocusRings
import ai.miniskydive.app.ui.inChosenLanguage
import ai.miniskydive.app.ui.isTelevision
import ai.miniskydive.app.ui.scaledForTelevision
import android.Manifest
import android.app.KeyguardManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.content.res.Configuration
import android.content.res.Resources
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.media.AudioManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.provider.Settings
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.ContextCompat
import kotlin.math.abs
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext

class FloatingCompanionService : Service(), ExecutorBridge, AppControl {

    private lateinit var prefs: AppPreferences
    private lateinit var windowManager: WindowManager
    private val mainHandler = Handler(Looper.getMainLooper())
    private val transport = OpenAICompatibleClient()
    private lateinit var brain: SkydiveMobileBrain
    private lateinit var voiceController: VoiceInputController

    private var inkView: InkOverlayView? = null
    private var rootContainer: LinearLayout? = null
    private var rootParams: WindowManager.LayoutParams? = null
    private var bubbleCard: TextView? = null
    private var capsule: LinearLayout? = null
    private var statusBadge: TextView? = null
    private var stopButton: TextView? = null
    private var inputDrawer: LinearLayout? = null
    private var promptInput: EditText? = null
    private var hideBubbleRunnable: Runnable? = null

    /** Actions follow at once, so a thought keeps its place long enough to be read. */
    private var progressStaysUntil = 0L

    /** So long nothing but an answer replaces the caption: the user is still speaking, or has to read an answer. */
    private var captionHeldUntil = 0L

    /** What the capsule shows only while it is unfolded. */
    private val foldedAway = mutableListOf<View>()
    private var unfolded = false

    /** This service lives longer than one choice of language. */
    private var translated: Context? = null

    /** The microphone also hears while another app is in front. */
    private var micInForeground = false

    override val isTv by lazy { isTelevision() }

    /** More than 0 while the assistant itself touches the screen. */
    private var agentTouches = 0

    private val power by lazy { getSystemService(Context.POWER_SERVICE) as PowerManager }
    private val keyguard by lazy { getSystemService(Context.KEYGUARD_SERVICE) as KeyguardManager }
    private val audio by lazy { getSystemService(Context.AUDIO_SERVICE) as AudioManager }

    /** Lets the AI finish its answer after the user has turned the screen off. */
    private val cpuLock by lazy {
        power.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "miniskydive:task").apply { setReferenceCounted(false) }
    }

    @Volatile
    private lateinit var settings: AgentSettings

    private val idleCheck = object : Runnable {
        override fun run() {
            brain.sleepIfIdle(voiceController.isBusy)
            if (!screenUsable()) screenWentOff = true
            mainHandler.postDelayed(this, 500L)
        }
    }

    override fun attachBaseContext(newBase: Context) = super.attachBaseContext(newBase.scaledForTelevision())

    override fun getResources(): Resources = translated?.resources ?: super.getResources()

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        isRunningService = true
        prefs = AppPreferences(this)
        settings = prefs.load()
        dress()
        windowManager = getSystemService(Context.WINDOW_SERVICE) as WindowManager

        brain = SkydiveMobileBrain(
            bridge = this,
            settingsProvider = { settings },
            transport = transport,
            dataDir = noBackupFilesDir,
            hands = if (HiddenPage.available) ({ HiddenPage(this, { settings.captureMaxEdge to settings.jpegQuality }, main = this) }) else null,
            control = this,
        )
        voiceController = VoiceInputController(
            context = this,
            settingsProvider = { settings },
            transport = transport,
            onTranscript = { text, startedAt, endedAt ->
                mainHandler.post {
                    if (!isRunningService || !brain.isLiveListening()) return@post
                    val heard = when (val h = brain.onSpeech(text, startedAt, endedAt)) {
                        is Heard.Command -> h.text
                        is Heard.Overheard -> h.text
                        else -> return@post // not said to the assistant, so it is not shown either
                    }
                    // A command that is carried out here at once has already shown its own answer.
                    if (settings.captions && brain.isRunning()) { // apart from the bubble, where an answer may still be read
                        progressStaysUntil = SystemClock.uptimeMillis() + 2500L
                        inkView?.showProgress("🎙 $heard")
                    }
                }
            },
            onPartial = { text, startedAt -> withContext(Dispatchers.Main) { isRunningService && brain.onPartialSpeech(text, startedAt) } },
            onNotice = { text, ms ->
                mainHandler.post {
                    if (isRunningService) showFloatingBubble(text, autoHideMs = ms)
                }
            }
        )

        promoteToForeground()

        installOverlayWindows()
        MiniSkydiveAccessibilityService.connectedHook = {
            // Its windows are gone each time that service ends, which a new system language also causes.
            if (rootParams?.type == WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY) removeOverlayWindows()
            installOverlayWindows()
            brain.refreshState()
        }
        if (isTv) MiniSkydiveAccessibilityService.backHeldHook = ::openForRemote

        MiniSkydiveAccessibilityService.overlayVisibilityHook = { visible ->
            // Not `visibility`: the system can take a third of a second to remove a window whose input field was just open.
            val alpha = if (visible) 1f else 0f
            rootContainer?.alpha = alpha
            inkView?.alpha = alpha
        }

        if (hasMicPermission()) voiceController.prewarmAsync() // many TVs have no microphone, and little memory for the speech model
        setVoiceLive(hasMicPermission())
        mainHandler.post(idleCheck)
    }

    private fun reload() {
        val before = settings
        settings = prefs.load() // the settings screen starts the service again after every change
        if (before.language != settings.language || before.theme != settings.theme) {
            dress()
            removeOverlayWindows()
            installOverlayWindows()
        }
        if (before.ignoreSpeaker != settings.ignoreSpeaker && brain.isLiveListening()) {
            voiceController.stop()
            voiceController.start()
        }
        brain.tidyHistory()
        brain.refreshState()
    }

    override fun save(new: AgentSettings): String? {
        if (MainActivity.isOpen) return "the settings are open on the screen, and nothing can be changed meanwhile. Leave them first (`press home`)"
        val saved = prefs.save(new)
        reload()
        return if (saved) null else getString(R.string.keys_not_saved)
    }

    override fun listen(on: Boolean) {
        if (on != brain.isLiveListening()) setVoiceLive(on)
    }

    override fun openSettings() = startActivity(Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))

    override suspend fun probe(llm: LlmConfig, test: Boolean): String {
        if (llm.isClaudeCode && llm.key.isNotEmpty()) wakeClaudeCode()
        return withContext(Dispatchers.IO) {
            if (test) transport.checkConnection(llm).run { "it works, ${ms} ms" + if (vision) "" else ", but it cannot see pictures, so it is of no use here" }
            else transport.listModels(llm).joinToString().ifEmpty { "the server gives no list" }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        reload()
        when (intent?.action) {
            ACTION_OPEN_INPUT -> openForRemote()
            ACTION_AGAIN -> intent.getStringExtra(EXTRA_REQUEST)?.let(brain::again)
            ACTION_ENROLL_VOICE -> {
                if (!brain.isLiveListening()) setVoiceLive(true)
                if (brain.isLiveListening()) voiceController.enrollVoice(wakeWord())
            }
            ACTION_STOP_SERVICE -> {
                shutdownAndExit()
                return START_NOT_STICKY
            }
            ACTION_INTERRUPT_TASK -> {
                closeInputDrawer()
                brain.interrupt("notification_stop")
            }
        }
        return START_NOT_STICKY
    }

    private fun dress() {
        translated = baseContext.inChosenLanguage(settings.language)
        Look.use(baseContext, settings.theme)
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        val look = Look.name
        dress()
        if (look == Look.name) return
        removeOverlayWindows()
        installOverlayWindows()
        brain.refreshState()
    }

    private fun shutdownAndExit() {
        isRunningService = false
        MiniSkydiveAccessibilityService.overlayVisibilityHook = null
        MiniSkydiveAccessibilityService.backHeldHook = null
        MiniSkydiveAccessibilityService.connectedHook = null
        mainHandler.removeCallbacksAndMessages(null)
        voiceController.release()
        brain.shutdown()
        cpuLock.release()
        removeOverlayWindows()
        try {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } catch (_: Exception) {
        }
        stopSelf()
    }

    override fun onDestroy() {
        isRunningService = false
        MiniSkydiveAccessibilityService.overlayVisibilityHook = null
        MiniSkydiveAccessibilityService.backHeldHook = null
        MiniSkydiveAccessibilityService.connectedHook = null
        mainHandler.removeCallbacksAndMessages(null)
        voiceController.release()
        brain.shutdown()
        cpuLock.release()
        removeOverlayWindows()
        try {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } catch (_: Exception) {
        }
        super.onDestroy()
    }

    private fun wakeWord(): String = settings.wakeWords.firstOrNull() ?: getString(R.string.app_name)

    private fun hasMicPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    private fun promoteToForeground(text: Int = R.string.notification_text, update: Boolean = false) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.notification_channel),
            NotificationManager.IMPORTANCE_LOW
        )
        nm.createNotificationChannel(channel)

        val openIntent = PendingIntent.getActivity(
            this,
            1,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val interruptIntent = PendingIntent.getService(
            this,
            3,
            Intent(this, FloatingCompanionService::class.java).setAction(ACTION_INTERRUPT_TASK),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, FloatingCompanionService::class.java).setAction(ACTION_STOP_SERVICE),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val notif = Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle(getString(R.string.app_name))
            .setContentText(getString(text))
            .setContentIntent(openIntent)
            .addAction(Notification.Action.Builder(null, getString(R.string.notification_stop), interruptIntent).build())
            .addAction(Notification.Action.Builder(null, getString(R.string.notification_exit), stopIntent).build())
            .setOngoing(true)
            .build()

        if (update) return nm.notify(NOTIF_ID, notif)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && hasMicPermission()) {
            try {
                startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
                micInForeground = true
                return
            } catch (_: Exception) {
            }
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            // Android 14 ends the app when it names the microphone without the permission for it.
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }

    private fun setVoiceLive(enable: Boolean) {
        if (enable && !hasMicPermission()) {
            brain.setLiveListening(false)
            showFloatingBubble(getString(R.string.bubble_need_mic), autoHideMs = 5000L)
            return
        }
        brain.setLiveListening(enable)
        if (enable) {
            if (!micInForeground) promoteToForeground() // the permission came later
            voiceController.start()
        } else {
            voiceController.stop()
        }
    }

    private fun installOverlayWindows() {
        if (rootContainer != null) return
        val type = if (Settings.canDrawOverlays(this)) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else { // many TVs have no screen for that permission, and the accessibility service needs none
            windowManager = MiniSkydiveAccessibilityService.activeInstance?.getSystemService(WindowManager::class.java) ?: return
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY
        }

        val ink = InkOverlayView(this)
        val inkLp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            type,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        )
        windowManager.addView(ink, inkLp)
        fun boxOf(view: View?) = view?.takeIf { it.isShown }?.let {
            val at = IntArray(2).also(it::getLocationOnScreen)
            val origin = IntArray(2).also(ink::getLocationOnScreen)
            val left = (at[0] - origin[0]).toFloat()
            val top = (at[1] - origin[1]).toFloat()
            Box(left, top, left + it.width, top + it.height)
        }
        ink.barBox = { boxOf(capsule) }
        ink.panelBox = { boxOf(rootContainer) }
        inkView = ink

        val container = object : LinearLayout(this) {
            override fun dispatchKeyEvent(event: KeyEvent?): Boolean {
                if (event?.keyCode == KeyEvent.KEYCODE_BACK && event.action == KeyEvent.ACTION_UP &&
                    inputDrawer?.visibility == View.VISIBLE
                ) {
                    closeInputDrawer()
                    return true
                }
                return super.dispatchKeyEvent(event)
            }
        }.apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setOnTouchListener { _, ev ->
                if (ev.actionMasked == MotionEvent.ACTION_OUTSIDE && agentTouches == 0) {
                    closeInputDrawer()
                    setUnfolded(false)
                }
                false
            }
        }

        val bubble = TextView(this).apply {
            visibility = View.GONE
            setTextColor(Look.color("#FFFFFF"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            maxLines = 12
            ellipsize = TextUtils.TruncateAt.END
            setPadding(dp(14), dp(10), dp(14), dp(10))
            background = roundedBg("#EE111827", "#6366F1", radiusDp = 16f, strokeDp = 1.3f)
            setOnClickListener { visibility = View.GONE }
        }
        val bubbleLp = LinearLayout.LayoutParams(dp(320), LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            bottomMargin = dp(8)
        }
        container.addView(bubble, bubbleLp)
        bubbleCard = bubble

        val drawer = buildTextInputDrawer()
        drawer.visibility = View.GONE
        val drawerLp = LinearLayout.LayoutParams(dp(320), LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            bottomMargin = dp(8)
        }
        container.addView(drawer, drawerLp)
        inputDrawer = drawer

        val capsule = LinearLayout(this).also { this.capsule = it }.apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(10), dp(7), dp(10), dp(7))
            background = roundedBg("#F00F172A", "#6366F1", radiusDp = 28f, strokeDp = 1.4f)
        }

        val badge = TextView(this).apply {
            text = getString(R.string.state_listening)
            setTextColor(Look.color("#10B981"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            paint.isFakeBoldText = true
            setPadding(dp(10), dp(5), dp(10), dp(5))
            background = roundedBg("#2610B981", "#10B981", radiusDp = 18f, strokeDp = 1f)
            setOnClickListener {
                if (!unfolded) {
                    setUnfolded(true)
                    if (brain.isLiveListening()) brain.wake() // opened by hand, so it need not be called as well
                } else if (brain.isRunning()) {
                    closeInputDrawer()
                    brain.interrupt("capsule_badge_stop")
                    setVoiceLive(false)
                } else if (brain.isLiveListening() && !brain.gate.isAwake) {
                    brain.wake()
                } else if (brain.isLiveListening()) {
                    setVoiceLive(false)
                } else {
                    setVoiceLive(true)
                }
            }
        }
        capsule.addView(badge)
        statusBadge = badge

        val stopBtn = TextView(this).apply {
            visibility = View.GONE
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            paint.isFakeBoldText = true
            setPadding(dp(10), dp(5), dp(10), dp(5))
            background = roundedBg("#E11D48", "#FB7185", radiusDp = 16f, strokeDp = 1f)
            setOnClickListener {
                closeInputDrawer()
                brain.interrupt("floating_stop_btn")
            }
        }
        val stopLp = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { leftMargin = dp(6) }
        capsule.addView(stopBtn, stopLp)
        stopButton = stopBtn

        val kbdBtn = pillIconButton("⌨") {
            toggleInputDrawer()
        }
        val setBtn = pillIconButton("⚙") {
            closeInputDrawer()
            val i = Intent(this, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            startActivity(i)
        }
        val closeBtn = TextView(this).apply {
            text = "✕"
            setTextColor(Look.color("#FDA4AF"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            paint.isFakeBoldText = true
            setPadding(dp(9), dp(5), dp(9), dp(5))
            background = roundedBg("#2AE11D48", "#FB7185", radiusDp = 15f, strokeDp = 1f)
            setOnClickListener { shutdownAndExit() }
        }
        if (!isTv) capsule.addView(kbdBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { leftMargin = dp(6) })
        capsule.addView(setBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { leftMargin = dp(5) })
        capsule.addView(closeBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { leftMargin = dp(5) })

        foldedAway += listOf(kbdBtn, setBtn, closeBtn)

        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            type,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply {
            // The keyboard of a TV fills the bottom of the screen.
            gravity = (if (isTv) Gravity.TOP else Gravity.BOTTOM) or Gravity.CENTER_HORIZONTAL
            x = 0
            y = dp(if (isTv) 24 else 46)
        }

        if (!isTv) {
            enableCapsuleDrag(capsule, container, lp)
            enableCapsuleDrag(badge, container, lp) // folded, there is little else to hold
        }
        container.addView(capsule)
        container.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> ink.invalidate() } // what is drawn beside it moves along
        if (isTv) container.addFocusRings()
        windowManager.addView(container, lp)
        rootContainer = container
        rootParams = lp
        setUnfolded(false)
    }

    private fun buildTextInputDrawer(): LinearLayout {
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(10), dp(8), dp(10), dp(8))
            background = roundedBg("#F2111827", "#38BDF8", radiusDp = 16f, strokeDp = 1.2f)
        }
        val input = EditText(this).apply {
            hint = getString(R.string.prompt_hint)
            setHintTextColor(Look.color("#94A3B8"))
            setTextColor(Look.color("#FFFFFF"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setSingleLine(true)
            imeOptions = EditorInfo.IME_ACTION_SEND
            background = null
        }
        promptInput = input
        box.addView(input, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))

        val sendBtn = pillIconButton(getString(R.string.prompt_send)) {
            val txt = input.text?.toString()?.trim().orEmpty()
            if (txt.isNotEmpty()) {
                input.setText("")
                closeInputDrawer()
                brain.onUserUtterance(txt)
            }
        }
        input.setOnEditorActionListener { _, _, _ -> sendBtn.performClick() }
        val closeDrawerBtn = pillIconButton("✕") {
            closeInputDrawer()
        }
        box.addView(sendBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { leftMargin = dp(6) })
        box.addView(closeDrawerBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { leftMargin = dp(5) })
        return box
    }

    private fun closeInputDrawer() {
        inputDrawer?.visibility = View.GONE
        if (isTv) setUnfolded(false) else setOverlayFocusable(false)
    }

    /** For a TV, where the remote control reaches the capsule only while its input field is open. Ends the running task. */
    private fun openForRemote() {
        if (brain.isRunning()) brain.interrupt("remote_back_held")
        if (brain.isLiveListening()) brain.wake()
        setUnfolded(true)
        openInputDrawer()
    }

    /** Folded, the capsule shows only its state, and the stop button while a task runs. */
    private fun setUnfolded(open: Boolean) {
        unfolded = open
        foldedAway.forEach { it.visibility = if (open) View.VISIBLE else View.GONE }
        setOverlayFocusable(false)
    }

    private fun toggleInputDrawer() {
        if (inputDrawer?.visibility == View.VISIBLE) closeInputDrawer() else openInputDrawer()
    }

    private fun openInputDrawer() {
        inputDrawer?.visibility = View.VISIBLE
        setOverlayFocusable(true)
        promptInput?.requestFocus()
    }

    private fun setOverlayFocusable(focusable: Boolean) {
        val container = rootContainer ?: return
        val lp = rootParams ?: return
        lp.flags = if (focusable) {
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL
        } else if (unfolded) {
            UNFOLDED_FLAGS
        } else {
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
        }
        try {
            windowManager.updateViewLayout(container, lp)
        } catch (_: Exception) {
        }
    }

    private fun enableCapsuleDrag(handle: View, container: View, lp: WindowManager.LayoutParams) {
        var startX = 0
        var startY = 0
        var touchX = 0f
        var touchY = 0f
        var dragging = false

        handle.setOnTouchListener { _, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    startX = lp.x
                    startY = lp.y
                    touchX = ev.rawX
                    touchY = ev.rawY
                    dragging = false
                    false
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (ev.rawX - touchX).toInt()
                    val dy = (touchY - ev.rawY).toInt()
                    if (!dragging && (abs(dx) > dp(6) || abs(dy) > dp(6))) {
                        dragging = true
                    }
                    if (dragging) {
                        lp.x = startX + dx
                        lp.y = (startY + dy).coerceAtLeast(dp(12))
                        try {
                            windowManager.updateViewLayout(container, lp)
                        } catch (_: Exception) {
                        }
                        true
                    } else {
                        false
                    }
                }
                else -> dragging
            }
        }
    }

    private fun pillIconButton(label: String, onClick: () -> Unit): TextView =
        TextView(this).apply {
            text = label
            setTextColor(Look.color("#E2E8F0"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setPadding(dp(9), dp(5), dp(9), dp(5))
            background = roundedBg("#1E293B", "#475569", radiusDp = 15f, strokeDp = 1f)
            setOnClickListener { onClick() }
        }

    private fun removeOverlayWindows() {
        rootContainer?.let {
            try {
                windowManager.removeView(it)
            } catch (_: Exception) {
            }
        }
        rootContainer = null
        capsule = null
        foldedAway.clear()
        inkView?.let {
            try {
                windowManager.removeView(it)
            } catch (_: Exception) {
            }
        }
        inkView = null
    }

    private fun showFloatingBubble(message: String, autoHideMs: Long = 8000L) {
        val card = bubbleCard ?: return
        inkView?.showProgress("")
        hideBubbleRunnable?.let { mainHandler.removeCallbacks(it) }
        card.text = message
        card.visibility = View.VISIBLE
        var left = autoHideMs // of the time in which somebody can see it
        val r = object : Runnable {
            override fun run() {
                left = if (screenUsable()) left - 500L else autoHideMs
                if (left > 0) mainHandler.postDelayed(this, 500L) else card.visibility = View.GONE
            }
        }
        hideBubbleRunnable = r
        mainHandler.postDelayed(r, 500L)
    }

    // MARK: - ExecutorBridge

    override val isLocked get() = keyguard.isKeyguardLocked

    override val soundPlays get() = audio.isMusicActive || audio.mode != AudioManager.MODE_NORMAL // the latter is a call

    override var screenWentOff = false
        get() = field || !screenUsable()
        private set

    private fun screenUsable() = power.isInteractive && !isLocked

    override suspend fun awaitScreen(): Boolean {
        if (screenUsable()) return true
        val since = SystemClock.elapsedRealtime()
        promoteToForeground(R.string.notification_waiting, update = true)
        try {
            while (!screenUsable()) delay(500L)
        } finally {
            if (isRunningService) promoteToForeground(update = true) // else it would bring back what the exit has removed
        }
        delay(700L) // for the app behind the lock screen to be drawn
        return SystemClock.elapsedRealtime() - since < GOES_ON_WITHIN_MS
    }

    override suspend fun captureScreen(): ScreenSnapshot? {
        val svc = MiniSkydiveAccessibilityService.activeInstance ?: return null
        screenWentOff = false
        return svc.captureScreenSnapshot(settings.captureMaxEdge, settings.jpegQuality)
    }

    override suspend fun executeAction(cmd: ActionCommand, snapshot: ScreenSnapshot?): Boolean {
        val svc = MiniSkydiveAccessibilityService.activeInstance ?: return false
        if (!screenUsable()) return false // or it would act on the lock screen
        agentTouches++
        try {
            return svc.performCommand(cmd, snapshot) { px, py ->
                if (settings.touchMarks) inkView?.showTouchRipple(px, py)
            }
        } finally {
            mainHandler.postDelayed({ agentTouches-- }, 300L) // the touch may be reported to us a little later
        }
    }

    override suspend fun calculatorInFront() = MiniSkydiveAccessibilityService.activeInstance?.calculatorKeys()?.containsKey('1') == true

    override suspend fun pressInCalculator(keys: String, clear: Boolean): Boolean =
        screenUsable() && MiniSkydiveAccessibilityService.activeInstance?.pressInCalculator((if (clear) "C" else "") + keys) == true

    override suspend fun wakeClaudeCode() {
        val svc = MiniSkydiveAccessibilityService.activeInstance ?: return
        suspend fun isUp() = withContext(Dispatchers.IO) { TermuxSetup.isUp() }
        if (isUp() || !screenUsable()) return
        onProgress(getString(R.string.connecting_termux))
        svc.runInTermux(TermuxSetup.START, 20_000L) { if (isUp()) true else null }
    }

    override fun clearTemporaryOverlay() {
        inkView?.clearTemporary()
    }

    override fun onOverlayCommand(cmd: ActionCommand, snapshot: ScreenSnapshot?) {
        inkView?.applyOverlayCommand(cmd, snapshot)
    }

    override fun onAssistantSay(text: String) {
        mainHandler.post {
            val ink = inkView
            if (ink != null && settings.captions && text.length <= CAPTION_CHARS && '\n' !in text) {
                bubbleCard?.visibility = View.GONE
                captionHeldUntil = SystemClock.uptimeMillis() + 4000L
                ink.showProgress(text)
            } else {
                showFloatingBubble(text, autoHideMs = 10_000L)
            }
        }
    }

    override fun onProgress(text: String) {
        mainHandler.post {
            val now = SystemClock.uptimeMillis()
            val thought = text.startsWith("💭")
            if (now < captionHeldUntil) return@post
            if (bubbleCard?.visibility == View.VISIBLE || (!thought && now < progressStaysUntil)) return@post
            if (thought) progressStaysUntil = now + 4000L
            inkView?.showProgress(text)
        }
    }

    override fun onHearing(text: String) {
        if (!settings.captions) return
        captionHeldUntil = SystemClock.uptimeMillis() + HEARING_MS
        // The newest words count: a caption that is too long loses its end.
        inkView?.showProgress("🎙 " + if (text.length > HEARING_CHARS) "…" + text.takeLast(HEARING_CHARS) else text, HEARING_MS)
    }

    override suspend fun findApp(name: String): String =
        (MiniSkydiveAccessibilityService.activeInstance ?: throw IllegalArgumentException("the accessibility service is off")).findApp(name)

    override fun appLabel(packageName: String): String = try {
        packageManager.getApplicationLabel(packageManager.getApplicationInfo(packageName, 0)).toString()
    } catch (_: PackageManager.NameNotFoundException) { // removed since
        packageName
    }

    private var state = BrainState.IDLE
    private var helpers = 0

    override fun onHelpers(working: Int) {
        helpers = working
        onStateChanged(state)
    }

    private var watching = false

    override fun onWatching(on: Boolean) {
        watching = on
        onStateChanged(state)
    }

    private var waiting = 0

    override fun onWaiting(requests: Int) {
        waiting = requests
        onStateChanged(state)
    }

    override fun onStateChanged(state: BrainState) {
        this.state = state
        mainHandler.post {
            // Else the keys that the assistant presses would go to the capsule.
            if (isTv && unfolded && brain.isRunning()) closeInputDrawer()
            val busy = state == BrainState.WORKING || state == BrainState.PLANNING
            rootContainer?.keepScreenOn = busy || watching
            if (helpers > 0) cpuLock.acquire(HELPERS_LOCK_MS) else if (busy) cpuLock.acquire(CPU_LOCK_MS) else cpuLock.release()
            val badge = statusBadge ?: return@post
            val (title, fg, border) = when (state) {
                BrainState.LISTENING -> Triple(getString(R.string.state_listening), "#10B981", "#10B981")
                BrainState.STANDBY -> Triple(getString(R.string.state_standby, wakeWord()), "#94A3B8", "#64748B")
                BrainState.WORKING -> Triple(getString(R.string.state_working), "#38BDF8", "#38BDF8")
                BrainState.PLANNING -> Triple(getString(R.string.state_planning), "#818CF8", "#818CF8")
                BrainState.PAUSED -> Triple(getString(R.string.state_paused), "#F59E0B", "#F59E0B")
                BrainState.IDLE -> Triple(getString(R.string.state_idle), "#94A3B8", "#64748B")
            }
            badge.text = title + (if (watching) "  👁" else "") + (if (helpers > 0) "  ⚙ $helpers" else "") + (if (waiting > 0) "  ⏭ $waiting" else "")
            badge.contentDescription = listOfNotNull(
                title, if (watching) getString(R.string.state_watching) else null, if (helpers > 0) getString(R.string.state_helpers, helpers) else null,
                if (waiting > 0) getString(R.string.state_waiting, waiting) else null,
            ).joinToString()
            badge.setTextColor(Look.color(fg))
            badge.background = roundedBg("#240F172A", border, radiusDp = 18f, strokeDp = 1f)
            stopButton?.visibility = if (busy || watching || helpers > 0 || waiting > 0) View.VISIBLE else View.GONE
            // Holding BACK opens the input field, and ends a running task, but not the helpers: the user may only want to ask for more.
            stopButton?.text = getString(if (isTv && brain.isRunning()) R.string.capsule_stop_tv else R.string.capsule_stop)
        }
    }

    override fun annotateCrosshair(snapshot: ScreenSnapshot, frameX: Float, frameY: Float): ScreenSnapshot =
        MiniSkydiveAccessibilityService.annotateCrosshairOnJpeg(snapshot, frameX, frameY, settings.jpegQuality)

    override fun onExitRequested() {
        mainHandler.post { shutdownAndExit() }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()

    private fun roundedBg(fillHex: String, strokeHex: String, radiusDp: Float, strokeDp: Float): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radiusDp * resources.displayMetrics.density
            setColor(Look.color(fillHex))
            setStroke((strokeDp * resources.displayMetrics.density).toInt().coerceAtLeast(1), Look.color(strokeHex))
        }

    companion object {
        /** Fits on the two lines of a caption. */
        private const val CAPTION_CHARS = 60

        /** ... also in Korean on a narrow phone. */
        private const val HEARING_CHARS = 40

        /** Longer than it takes to understand the next words, so that they only change. If it was nothing after all, they are soon gone. */
        private const val HEARING_MS = 2000L

        private const val CHANNEL_ID = "miniskydive_companion"
        private const val NOTIF_ID = 8790

        /** Longer than any answer of the AI takes, see `mostPatientClient`. */
        private const val CPU_LOCK_MS = 15 * 60_000L

        /** Longer than a helper may work on one job. */
        private const val HELPERS_LOCK_MS = 40 * 60_000L

        /** After more than this the user has something else in mind when they unlock the phone. */
        private const val GOES_ON_WITHIN_MS = 10 * 60_000L

        const val ACTION_STOP_SERVICE = "ai.miniskydive.app.STOP_COMPANION"
        const val ACTION_INTERRUPT_TASK = "ai.miniskydive.app.INTERRUPT_TASK"
        const val ACTION_ENROLL_VOICE = "ai.miniskydive.app.ENROLL_VOICE"
        const val ACTION_AGAIN = "ai.miniskydive.app.AGAIN"
        const val EXTRA_REQUEST = "request"
        const val ACTION_OPEN_INPUT = "ai.miniskydive.app.OPEN_INPUT"

        /** A touch anywhere else is reported to the capsule, which then folds. */
        private const val UNFOLDED_FLAGS = WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
            WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH

        @Volatile
        var isRunningService: Boolean = false
    }
}
