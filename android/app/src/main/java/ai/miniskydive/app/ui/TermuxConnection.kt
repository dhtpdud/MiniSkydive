package ai.miniskydive.app.ui

import ai.miniskydive.app.R
import ai.miniskydive.app.brain.TermuxApk
import ai.miniskydive.app.brain.TermuxReports
import ai.miniskydive.app.brain.TermuxSetup
import ai.miniskydive.app.service.MiniSkydiveAccessibilityService
import ai.miniskydive.app.service.MiniSkydiveAccessibilityService.Companion.TERMUX
import android.app.PendingIntent
import android.content.ActivityNotFoundException
import android.content.BroadcastReceiver
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.DialogInterface.BUTTON_NEGATIVE
import android.content.DialogInterface.BUTTON_NEUTRAL
import android.content.DialogInterface.BUTTON_POSITIVE
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageInfo
import android.content.pm.PackageInstaller
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.net.ConnectivityManager
import android.net.Uri
import android.os.Build
import android.os.PersistableBundle
import android.provider.Settings
import android.text.format.Formatter
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.core.content.ContextCompat
import androidx.core.content.IntentCompat
import androidx.core.graphics.drawable.toDrawable
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import kotlin.coroutines.resume
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

/** Gets Termux onto the device and Claude Code into Termux. One dialog shows all of it, and only what Android or Claude asks is left to the user. */
class TermuxConnection(private val ui: MainActivity) {
    private val ownPackage = Uri.parse("package:${ui.packageName}")
    private val bar = ProgressBar(ui, null, android.R.attr.progressBarStyleHorizontal)
    private val code = ImageView(ui).apply { visibility = View.GONE }
    private val dialog = AlertDialog.Builder(ui).setTitle(R.string.termux_title).setMessage(R.string.connecting_termux).setCancelable(false)
        .setView(LinearLayout(ui).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(ui.dp(24), ui.dp(12), ui.dp(24), 0)
            addView(code, LinearLayout.LayoutParams(ui.dp(170), ui.dp(170)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                bottomMargin = ui.dp(12)
            })
            addView(bar)
        })
        .setPositiveButton(R.string.btn_retry, null).setNeutralButton(R.string.btn_see_termux, null).setNegativeButton(android.R.string.cancel, null)
        .create()

    /** True once Claude Code answers with `key`, false when the user gave up. `first`: it is not known to be there yet. */
    suspend fun connect(key: String, first: Boolean): Boolean = coroutineScope {
        dialog.window?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        dialog.show()
        val steps = async {
            val large = first || ui.packageManager.getLaunchIntentForPackage(TERMUX) == null
            if (large && ui.getSystemService(ConnectivityManager::class.java).isActiveNetworkMetered) confirm(ui.getString(R.string.termux_metered), R.string.btn_continue)
            while (true) {
                val problem = try {
                    attempt(key) ?: break
                } catch (_: IOException) {
                    ui.getString(R.string.termux_download_failed)
                }
                toFront()
                confirm(problem, R.string.btn_retry)
            }
            true
        }
        // These would close the dialog if the builder had them.
        dialog.getButton(BUTTON_NEUTRAL).setOnClickListener { showTermux() }
        dialog.getButton(BUTTON_NEGATIVE).setOnClickListener {
            it.isEnabled = false // the download may need a moment to end
            steps.cancel()
        }
        try {
            steps.await()
        } catch (_: CancellationException) {
            ensureActive()
            false
        } finally {
            dialog.dismiss()
        }
    }

    /** Null when all went well, else what the user has to know. */
    private suspend fun attempt(key: String): String? {
        step(R.string.connecting_termux)
        // Needed only afterwards, but then nobody expects to be asked for it.
        if (!ui.isTelevision()) allow(R.string.toast_need_overlay, Settings.ACTION_MANAGE_OVERLAY_PERMISSION) { Settings.canDrawOverlays(ui) }
        // It comes a little later than the app when both have just been started.
        if (ui.isAccessibilityEnabled()) withTimeoutOrNull(5_000L) { while (MiniSkydiveAccessibilityService.activeInstance == null) delay(LOOK_MS) }
        allow(R.string.toast_need_accessibility, Settings.ACTION_ACCESSIBILITY_SETTINGS, ui.getString(R.string.perm_restricted_tip)) { MiniSkydiveAccessibilityService.activeInstance != null }
        val installed = try {
            signers(ui.packageManager.getPackageInfo(TERMUX, PackageManager.GET_SIGNING_CERTIFICATES))
        } catch (_: PackageManager.NameNotFoundException) {
            null
        }
        if (installed != null && TermuxApk.GOOGLE_PLAY in installed) return ui.getString(R.string.termux_from_play)
        if (installed == null) installTermux()?.let { return it }
        return setUp(key)
    }

    // MARK: - The dialog

    private fun step(text: CharSequence, button: Int? = null, action: () -> Unit = {}) {
        dialog.setMessage(text)
        bar.visibility = View.VISIBLE
        bar.isIndeterminate = true
        code.visibility = View.GONE
        dialog.getButton(BUTTON_NEUTRAL).visibility = View.GONE
        dialog.getButton(BUTTON_POSITIVE).run {
            visibility = if (button == null) View.GONE else View.VISIBLE
            button?.let(::setText)
            setOnClickListener { action() }
        }
    }

    private fun step(text: Int) = step(ui.getString(text))

    private fun progress(percent: Int) {
        bar.isIndeterminate = false
        bar.progress = percent
    }

    /** Shows `text` until the user taps `button`. */
    private suspend fun confirm(text: String, button: Int) = suspendCancellableCoroutine { waiting ->
        step(text, button) { if (waiting.isActive) waiting.resume(Unit) }
        bar.visibility = View.GONE
    }

    private fun open(page: Intent): Boolean = try {
        ui.startActivity(page)
        true
    } catch (_: ActivityNotFoundException) { // so with some on many TVs
        false
    }

    /** Opens the page of the settings where the user can switch on what is missing, and comes back by itself after that. */
    private suspend fun allow(what: Int, page: String, tip: String = "", allowed: () -> Boolean) {
        if (allowed()) return
        fun ask() {
            Toast.makeText(ui, what, Toast.LENGTH_LONG).show()
            ui.openSettings(page, ownPackage.takeIf { page != Settings.ACTION_ACCESSIBILITY_SETTINGS })
        }
        step("${ui.getString(what)}\n\n$tip".trim(), R.string.btn_open_settings, ::ask)
        ask()
        while (!allowed()) delay(LOOK_MS)
        toFront()
    }

    private fun toFront() {
        if (MainActivity.isOpen) return
        (MiniSkydiveAccessibilityService.activeInstance ?: ui).startActivity(Intent(ui, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
    }

    private fun showTermux() = ui.packageManager.getLaunchIntentForPackage(TERMUX)?.let(::open)

    // MARK: - Termux

    private fun signers(app: PackageInfo?): List<String> = app?.signingInfo?.apkContentsSigners.orEmpty().map { signer ->
        MessageDigest.getInstance("SHA-256").digest(signer.toByteArray()).joinToString("") { "%02x".format(it) }
    }

    private suspend fun installTermux(): String? = coroutineScope {
        val needed = if (Build.SUPPORTED_64_BIT_ABIS.isEmpty()) 700_000_000L else 1_500_000_000L // Claude Code for Node is smaller
        if (ui.cacheDir.usableSpace < needed) return@coroutineScope ui.getString(R.string.need_space, Formatter.formatShortFileSize(ui, needed))
        val downloading = async(Dispatchers.IO) {
            var shown = -1
            TermuxApk.download(ui.cacheDir) { percent ->
                ensureActive()
                if (percent != shown) ui.runOnUiThread { progress(percent) }
                shown = percent
            }
        }
        // Meanwhile, so that nobody has to wait for it.
        val unknownApps = Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES
        if (ui.hasSettings(Intent(unknownApps, ownPackage))) allow(R.string.termux_allow, unknownApps) { // else Android asks by itself
            ui.packageManager.canRequestPackageInstalls()
        }
        step(R.string.termux_downloading)
        val apk = downloading.await()
        val sent = withContext(Dispatchers.IO) { ui.packageManager.getPackageArchiveInfo(apk.path, PackageManager.GET_SIGNING_CERTIFICATES) }
        if (sent?.packageName != TERMUX || signers(sent) != listOf(TermuxApk.FDROID)) {
            apk.delete()
            return@coroutineScope ui.getString(R.string.termux_not_genuine)
        }
        install(apk).also { if (it == null) apk.delete() }
    }

    /** Android asks the user, and this app must not answer for them. */
    private suspend fun install(apk: File): String? {
        step(R.string.termux_install)
        val answers = Channel<Intent>(Channel.UNLIMITED)
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(context: Context, intent: Intent) {
                answers.trySend(intent)
            }
        }
        ContextCompat.registerReceiver(ui, receiver, IntentFilter(INSTALLED), ContextCompat.RECEIVER_NOT_EXPORTED)
        val installer = ui.packageManager.packageInstaller
        var id = 0
        try {
            withContext(Dispatchers.IO) {
                id = installer.createSession(PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL).apply {
                    setAppPackageName(TERMUX)
                    setSize(apk.length())
                })
                installer.openSession(id).use { session ->
                    session.openWrite("termux", 0, apk.length()).use { out ->
                        apk.inputStream().use { it.copyTo(out) }
                        session.fsync(out)
                    }
                    val answer = Intent(INSTALLED).setPackage(ui.packageName)
                    session.commit(PendingIntent.getBroadcast(ui, id, answer, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_MUTABLE).intentSender)
                }
            }
            for (answer in answers) {
                when (answer.getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_FAILURE)) {
                    PackageInstaller.STATUS_PENDING_USER_ACTION -> IntentCompat.getParcelableExtra(answer, Intent.EXTRA_INTENT, Intent::class.java)?.let { question ->
                        step(ui.getString(R.string.termux_install), R.string.btn_ask_again) { open(question) } // for one who has left it
                        open(question)
                    }
                    PackageInstaller.STATUS_SUCCESS -> return null
                    PackageInstaller.STATUS_FAILURE_ABORTED -> return ui.getString(R.string.termux_not_confirmed)
                    else -> return ui.getString(R.string.termux_not_installed, answer.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE).orEmpty())
                }
            }
            return null
        } finally {
            ui.unregisterReceiver(receiver)
            try {
                installer.abandonSession(id) // and with it a question that is still open
            } catch (_: SecurityException) { // it is over already
            }
        }
    }

    // MARK: - Claude Code

    /** Types setup.sh into Termux and follows what it reports, from here, as the user may well be signing in elsewhere. */
    private suspend fun setUp(key: String): String? = coroutineScope {
        step(R.string.termux_preparing)
        val reports = withContext(Dispatchers.IO) { TermuxReports(key) }
        val said = Channel<String>(Channel.UNLIMITED)
        launch(Dispatchers.IO) { while (true) said.send(reports.next() ?: break) }
        try {
            val noBrowser = ui.isTelevision() || Intent(Intent.ACTION_VIEW, Uri.parse("https://claude.ai")).resolveActivity(ui.packageManager) == null
            // shortcut: login.py is only known to read the screen of the old Claude Code, so 64-bit devices sign in themselves until it was tried with a new one
            val byPhone = noBrowser && Build.SUPPORTED_64_BIT_ABIS.isEmpty()
            val command = TermuxSetup.command(key, reports.port, byPhone) { name -> ui.assets.open("termux/$name").reader().use { it.readText() } }
            var report = MiniSkydiveAccessibilityService.activeInstance?.runInTermux(command, TERMUX_START_MS) { said.tryReceive().getOrNull() }
            if (report == null) {
                paste(command)
                report = said.receive()
            }
            toFront()
            dialog.getButton(BUTTON_NEUTRAL).visibility = View.VISIBLE
            follow(report, said).also { toFront() }
        } finally {
            reports.close() // which ends setup.sh too
        }
    }

    private suspend fun follow(first: String, said: Channel<String>): String? {
        var report = first
        var size = 0L
        while (true) {
            val value = report.substringAfter(' ', "")
            when (report.substringBefore(' ')) {
                "size" -> {
                    size = value.toLongOrNull() ?: 0L
                    dialog.setMessage(ui.getString(R.string.claude_code_downloading))
                }
                "alive" -> {
                    val have = value.toLongOrNull()
                    if (have != null && have < size) progress((have * 100 / size).toInt()) else bar.isIndeterminate = true
                }
                "open" -> signIn(value)
                "scan" -> scan(value.substringBefore(' '), value.substringAfter(' ').split('/'))
                "end" -> return when (value) {
                    "OK" -> null
                    "offline" -> ui.getString(R.string.termux_download_failed)
                    "cannot-start" -> ui.getString(R.string.claude_code_cannot_start)
                    "signed-out" -> ui.getString(R.string.claude_code_signed_out)
                    else -> ui.getString(R.string.termux_failed, value)
                }
            }
            report = withTimeoutOrNull(SILENCE_MS) { said.receive() } ?: return ui.getString(R.string.termux_stopped)
        }
    }

    private fun signIn(url: String) {
        if (!url.startsWith("https://")) return
        fun show() {
            if (!open(Intent(Intent.ACTION_VIEW, Uri.parse(url)))) showTermux() // which says how to do it without a browser here
        }
        step(ui.getString(R.string.claude_code_sign_in), R.string.btn_open_page, ::show)
        dialog.getButton(BUTTON_NEUTRAL).visibility = View.VISIBLE
        show()
    }

    /** The page of login.py, for the user's phone. `rows` of 0 and 1 are its QR code. */
    private fun scan(address: String, rows: List<String>) {
        step(ui.getString(R.string.claude_code_scan, address))
        val size = rows.size + 8 // with the white edge that it needs
        val image = Bitmap.createBitmap(size, size, Bitmap.Config.RGB_565).apply { eraseColor(Color.WHITE) }
        rows.forEachIndexed { y, row -> row.forEachIndexed { x, dark -> if (dark == '1') image.setPixel(x + 4, y + 4, Color.BLACK) } }
        code.setImageDrawable(image.toDrawable(ui.resources).apply { isFilterBitmap = false })
        code.visibility = View.VISIBLE
    }

    /** Where this app cannot type, as with a shell that shows no usual prompt. */
    private fun paste(command: String) {
        val clip = ClipData.newPlainText("MiniSkydive", command)
        clip.description.extras = PersistableBundle().apply { putBoolean("android.content.extra.IS_SENSITIVE", true) }
        ui.getSystemService(ClipboardManager::class.java).setPrimaryClip(clip)
        step(ui.getString(R.string.setup_copied), R.string.btn_see_termux) { showTermux() }
        Toast.makeText(ui, R.string.setup_copied, Toast.LENGTH_LONG).show()
        showTermux()
    }

    private companion object {
        const val INSTALLED = "ai.miniskydive.app.TERMUX_INSTALLED"
        const val LOOK_MS = 300L
        const val TERMUX_START_MS = 300_000L // Android may ask something first, for example about notifications
        const val SILENCE_MS = 20_000L // it reports each second
    }
}
