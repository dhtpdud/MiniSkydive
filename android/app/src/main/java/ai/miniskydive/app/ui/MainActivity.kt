package ai.miniskydive.app.ui

import ai.miniskydive.app.R
import ai.miniskydive.app.brain.AppPreferences
import ai.miniskydive.app.service.FloatingCompanionService
import ai.miniskydive.app.service.MiniSkydiveAccessibilityService
import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.text.InputType
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.cancel

class MainActivity : AppCompatActivity() {

    private lateinit var form: SettingsForm
    private val scope = MainScope()

    private lateinit var accStatusLabel: TextView
    private lateinit var overlayStatusLabel: TextView
    private lateinit var micStatusLabel: TextView
    private var restrictedTipView: View? = null
    private var headerStopBtn: TextView? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        Look.use(this, AppPreferences.option(this, "theme"))
        if (Look.isLight) setTheme(androidx.appcompat.R.style.Theme_AppCompat_Light_NoActionBar) // for the dialogs and switches
        super.onCreate(savedInstanceState)
        wasOpened = true
        if (Look.isGlass) window.run {
            setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
            addFlags(WindowManager.LayoutParams.FLAG_SHOW_WALLPAPER)
        }
        WindowCompat.getInsetsController(window, window.decorView).isAppearanceLightStatusBars = Look.isLight
        form = SettingsForm(this, scope, AppPreferences(this), ::reloadRunningService, ::launchCompanion, { launchCompanion(FloatingCompanionService.ACTION_AGAIN, it) }) {
            launchCompanion(FloatingCompanionService.ACTION_ENROLL_VOICE)
        }
        window.statusBarColor = Look.color("#0B0F19")
        setContentView(buildRootLayout())
    }

    override fun attachBaseContext(newBase: Context) = super.attachBaseContext(newBase.scaledForTelevision().inChosenLanguage())

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    override fun onResume() {
        super.onResume()
        refreshPermissionBadges()
        form.resume() // it may have been enrolled meanwhile
        isOpen = true
    }

    override fun onPause() {
        isOpen = false
        super.onPause()
    }

    private fun buildRootLayout(): View {
        val scroll = ScrollView(this).apply {
            id = android.R.id.list // so that it stays where it was when another language or look builds the screen anew
            setBackgroundColor(Look.color("#0B0F19"))
            isFillViewport = true
        }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val side = dp(if (isTelevision()) 40 else 18) // the edge of a TV picture may be cut off
            setPadding(side, dp(22), side, dp(140))
        }

        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, dp(16))
        }
        val logoView = ImageView(this).apply {
            setImageResource(R.drawable.brand_mark)
        }
        headerRow.addView(logoView, LinearLayout.LayoutParams(dp(46), dp(46)).apply {
            rightMargin = dp(12)
        })
        val titleCol = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        titleCol.addView(TextView(this).apply {
            text = "MiniSkydive"
            setTextColor(Look.color("#FFFFFF"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 22f)
            paint.isFakeBoldText = true
        })
        titleCol.addView(TextView(this).apply {
            text = "You Speak, I Act"
            setTextColor(Look.color("#94A3B8"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
        })
        headerRow.addView(titleCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        val topStop = TextView(this).apply {
            text = getString(R.string.stop_running)
            visibility = if (FloatingCompanionService.isRunningService) View.VISIBLE else View.GONE
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            paint.isFakeBoldText = true
            setPadding(dp(12), dp(7), dp(12), dp(7))
            background = cardDrawable("#E11D48", "#FB7185", 12f)
            setOnClickListener { stopCompanionService() }
        }
        headerStopBtn = topStop
        headerRow.addView(topStop)
        root.addView(headerRow)

        // 1. Permissions Card
        val permCard = sectionCard(getString(R.string.section_permissions))
        accStatusLabel = statusTag()
        permCard.addView(
            permissionRow(getString(R.string.perm_accessibility), getString(R.string.perm_accessibility_desc), accStatusLabel, getString(R.string.perm_enable)) {
                openSettings(Settings.ACTION_ACCESSIBILITY_SETTINGS)
            }
        )
        if (!isTelevision() && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val tipBtn = actionChip(getString(R.string.perm_restricted_tip)) {
                openSettings(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$packageName"))
            }
            restrictedTipView = tipBtn
            permCard.addView(tipBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(10)
            })
        }

        overlayStatusLabel = statusTag()
        permCard.addView(
            permissionRow(getString(R.string.perm_overlay), getString(R.string.perm_overlay_desc), overlayStatusLabel, getString(R.string.perm_enable)) {
                openSettings(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName"))
            }.also { if (isTelevision()) it.visibility = View.GONE } // the accessibility service is enough there
        )

        micStatusLabel = statusTag()
        permCard.addView(
            permissionRow(getString(R.string.perm_mic), getString(R.string.perm_mic_desc), micStatusLabel, getString(R.string.perm_grant)) {
                val perms = mutableListOf(Manifest.permission.RECORD_AUDIO)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    perms.add(Manifest.permission.POST_NOTIFICATIONS)
                }
                ActivityCompat.requestPermissions(this, perms.toTypedArray(), 101)
            }
        )
        root.addView(permCard, cardParams())

        // 2. Settings
        form.addTo(root)

        // 3. Launch / Stop Buttons
        val launchBtn = primaryButton(getString(R.string.save_and_start), "#4F46E5", "#06B6D4") {
            if (form.save()) launchCompanion(if (isTelevision()) FloatingCompanionService.ACTION_OPEN_INPUT else null)
        }
        val stopBtn = primaryButton(getString(R.string.stop_running), "#1E293B", "#475569") {
            stopCompanionService()
        }
        // First on a TV, where a remote control would need dozens of presses to get to the end.
        root.addView(launchBtn, if (isTelevision()) 1 else -1, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = dp(6)
            if (isTelevision()) bottomMargin = dp(14)
        })
        root.addView(stopBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = dp(10)
        })

        if (isTelevision()) root.addFocusRings()
        scroll.addView(root)
        return scroll
    }

    /** TVs leave some of these screens out, or answer with a stub that only says so. */
    internal fun hasSettings(screen: Intent) = screen.resolveActivity(packageManager)?.packageName?.contains("frameworkpackagestubs") == false

    internal fun openSettings(action: String, data: Uri? = null) {
        val screen = Intent(action, data)
        if (hasSettings(screen)) return startActivity(screen)
        if (action == Settings.ACTION_ACCESSIBILITY_SETTINGS) {
            Toast.makeText(this, getString(R.string.toast_find_accessibility), Toast.LENGTH_LONG).show()
        }
        startActivity(Intent(Settings.ACTION_SETTINGS))
    }

    private fun reloadRunningService() {
        if (FloatingCompanionService.isRunningService) startService(Intent(this, FloatingCompanionService::class.java))
    }

    private fun launchCompanion(action: String? = null, request: String? = null) {
        if (!isTelevision() && !Settings.canDrawOverlays(this)) {
            Toast.makeText(this, getString(R.string.toast_need_overlay), Toast.LENGTH_LONG).show()
            openSettings(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName"))
            return
        }
        if (!isAccessibilityEnabled()) {
            Toast.makeText(this, getString(R.string.toast_need_accessibility), Toast.LENGTH_LONG).show()
            openSettings(Settings.ACTION_ACCESSIBILITY_SETTINGS)
            return
        }

        val svcIntent = Intent(this, FloatingCompanionService::class.java).setAction(action).putExtra(FloatingCompanionService.EXTRA_REQUEST, request)
        ContextCompat.startForegroundService(this, svcIntent)
        headerStopBtn?.visibility = View.VISIBLE
        if (action == null) Toast.makeText(this, getString(R.string.toast_started), Toast.LENGTH_LONG).show()
        if (action == FloatingCompanionService.ACTION_AGAIN) moveTaskToBack(true) // it is hardly about these settings
        if (action == FloatingCompanionService.ACTION_OPEN_INPUT) {
            Toast.makeText(this, getString(R.string.toast_started_tv), Toast.LENGTH_LONG).show()
            moveTaskToBack(true) // the first request is hardly about these settings
        }
    }

    private fun stopCompanionService() {
        val stopIntent = Intent(this, FloatingCompanionService::class.java)
            .setAction(FloatingCompanionService.ACTION_STOP_SERVICE)
        try {
            if (FloatingCompanionService.isRunningService) {
                startService(stopIntent)
            }
        } catch (_: Exception) {
        }
        stopService(Intent(this, FloatingCompanionService::class.java))
        headerStopBtn?.visibility = View.GONE
        Toast.makeText(this, getString(R.string.toast_stopped), Toast.LENGTH_SHORT).show()
    }

    private fun refreshPermissionBadges() {
        val accOk = isAccessibilityEnabled()
        setBadgeState(accStatusLabel, accOk)
        restrictedTipView?.visibility = if (accOk) View.GONE else View.VISIBLE
        setBadgeState(overlayStatusLabel, Settings.canDrawOverlays(this))
        val micOk = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        setBadgeState(micStatusLabel, micOk)
        headerStopBtn?.visibility = if (FloatingCompanionService.isRunningService) View.VISIBLE else View.GONE
    }

    internal fun isAccessibilityEnabled(): Boolean {
        if (MiniSkydiveAccessibilityService.activeInstance != null) return true
        val expected = ComponentName(this, MiniSkydiveAccessibilityService::class.java).flattenToString()
        val expectedShort = ComponentName(this, MiniSkydiveAccessibilityService::class.java).flattenToShortString()
        val enabled = Settings.Secure.getString(contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES) ?: return false
        return enabled.split(':').any { it.equals(expected, ignoreCase = true) || it.equals(expectedShort, ignoreCase = true) }
    }

    private fun setBadgeState(tv: TextView, granted: Boolean) {
        tv.text = if (granted) getString(R.string.status_on) else getString(R.string.status_off)
        tv.setTextColor(Look.color(if (granted) "#10B981" else "#F59E0B"))
        tv.background = cardDrawable(if (granted) "#1A10B981" else "#1AF59E0B", if (granted) "#10B981" else "#F59E0B", 12f)
    }

    internal fun sectionCard(header: String, info: String = ""): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(15), dp(14), dp(15), dp(14))
            background = cardDrawable("#131B2E", "#26324D", 16f)
            val title = TextView(context).apply {
                text = header
                setTextColor(Look.color("#38BDF8"))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
                paint.isFakeBoldText = true
                setPadding(0, 0, 0, dp(10))
            }
            addView(if (info.isEmpty()) title else withInfo(title, info))
        }

    /** Puts an (i) beside the name of a setting, which explains it when tapped. */
    internal fun withInfo(name: TextView, info: String): TextView = name.apply {
        val title = text.toString()
        text = getString(R.string.name_with_info, title)
        contentDescription = getString(R.string.info_about, title)
        gravity = Gravity.CENTER_VERTICAL
        minHeight = dp(36)
        setOnClickListener { AlertDialog.Builder(context).setTitle(title).setMessage(info).setPositiveButton(android.R.string.ok, null).show() }
    }

    private fun permissionRow(
        title: String,
        desc: String,
        badge: TextView,
        btnLabel: String,
        onGrant: () -> Unit,
    ): View {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(6), 0, dp(10))
        }
        val left = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        left.addView(TextView(this).apply {
            text = title
            setTextColor(Look.color("#FFFFFF"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            paint.isFakeBoldText = true
        })
        left.addView(TextView(this).apply {
            text = desc
            setTextColor(Look.color("#94A3B8"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
        })
        row.addView(left, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        row.addView(badge, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            leftMargin = dp(8)
        })
        val btn = TextView(this).apply {
            text = btnLabel
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setPadding(dp(10), dp(6), dp(10), dp(6))
            background = cardDrawable("#312E81", "#6366F1", 10f)
            setOnClickListener { onGrant() }
        }
        row.addView(btn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            leftMargin = dp(8)
        })
        return row
    }

    internal fun labeledInputRow(label: String, field: EditText, info: String = ""): View {
        val wrap = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(4), 0, dp(8))
        }
        wrap.addView(if (info.isEmpty()) fieldLabel(label) else withInfo(fieldLabel(label), info))
        wrap.addView(field, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT))
        return wrap
    }

    internal fun fieldLabel(label: String): TextView =
        TextView(this).apply {
            text = label
            setTextColor(Look.color("#CBD5E1"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setPadding(0, 0, 0, dp(4))
        }

    internal fun inputBox(hintText: String, secret: Boolean = false): EditText =
        EditText(this).apply {
            hint = hintText
            setHintTextColor(Look.color("#64748B"))
            setTextColor(Look.color("#FFFFFF"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setSingleLine(true)
            setPadding(dp(12), dp(9), dp(12), dp(9))
            background = cardDrawable("#0F172A", "#334155", 10f)
            inputType = if (secret) {
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            } else {
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            }
        }

    private fun statusTag(): TextView =
        TextView(this).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(8), dp(4), dp(8), dp(4))
        }

    internal fun actionChip(textStr: String, onClick: () -> Unit): TextView =
        TextView(this).apply {
            text = textStr
            setTextColor(Look.color("#FCD34D"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(10), dp(7), dp(10), dp(7))
            background = cardDrawable("#1F2937", "#F59E0B", 10f)
            setOnClickListener { onClick() }
        }

    private fun primaryButton(label: String, c1: String, c2: String, onClick: () -> Unit): TextView =
        TextView(this).apply {
            text = label
            gravity = Gravity.CENTER
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            paint.isFakeBoldText = true
            setPadding(dp(16), dp(13), dp(16), dp(13))
            background = GradientDrawable(
                GradientDrawable.Orientation.LEFT_RIGHT,
                intArrayOf(Color.parseColor(c1), Color.parseColor(c2))
            ).apply {
                cornerRadius = dp(14).toFloat()
            }
            setOnClickListener { onClick() }
        }

    internal fun cardParams(): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            bottomMargin = dp(14)
        }

    private fun cardDrawable(fillHex: String, strokeHex: String, radiusDp: Float): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radiusDp * resources.displayMetrics.density
            setColor(Look.color(fillHex))
            setStroke((1.1f * resources.displayMetrics.density).toInt().coerceAtLeast(1), Look.color(strokeHex))
        }

    internal fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()

    companion object {
        /** On the screen now, so the user may be changing something. */
        var isOpen = false
            private set

        /** Since the app was started. */
        var wasOpened = false
            private set
    }
}
