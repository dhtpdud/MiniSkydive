package ai.miniskydive.app.service

import ai.miniskydive.app.brain.ActionCommand
import ai.miniskydive.app.brain.BrainState
import ai.miniskydive.app.brain.ExecutorBridge
import ai.miniskydive.app.brain.HelperBridge
import ai.miniskydive.app.brain.ScreenSnapshot
import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.os.SystemClock
import android.view.InputDevice
import android.view.MotionEvent
import android.view.View
import android.webkit.CookieManager
import android.webkit.JsPromptResult
import android.webkit.JsResult
import android.webkit.RenderProcessGoneDetail
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebStorage
import android.webkit.WebView
import android.webkit.WebViewClient
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import kotlin.coroutines.resume
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * A web page out of the user's sight, for one helper. It is in no window, so it takes neither the screen nor the user's touches,
 * and works while the screen is off as well. Used on the main thread.
 */
class HiddenPage(
    private val context: Context,
    /** For the longest side of a picture and its quality. */
    private val picture: () -> Pair<Int, Int>,
    private val main: ExecutorBridge,
) : HelperBridge {
    private val width = context.resources.displayMetrics.widthPixels
    private val height = context.resources.displayMetrics.heightPixels
    private var web: WebView? = null
    private var loading = false
    private var failure: String? = null
    private var address = ""
    private val notes = mutableListOf<String>()
    private var shots = 0

    init {
        open++
    }

    override fun takeNotes() = notes.joinToString("\n").also { notes.clear() }

    override suspend fun captureScreen(): ScreenSnapshot {
        val (maxEdge, quality) = picture()
        val ratio = (maxEdge.toFloat() / max(width, height)).coerceAtMost(1f)
        val bitmap = Bitmap.createBitmap((width * ratio).roundToInt(), (height * ratio).roundToInt(), Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.GRAY)
        web?.let { page ->
            awaitLoaded(3_000L)
            page.draw(Canvas(bitmap).apply {
                scale(ratio, ratio)
                translate(-page.scrollX.toFloat(), -page.scrollY.toFloat())
            })
            page.url?.takeIf { it != address }?.let {
                address = it
                notes += "Address of the page: ${it.take(500)}"
            }
        }
        return withContext(Dispatchers.Default) {
            val out = ByteArrayOutputStream(96 * 1024)
            bitmap.compress(Bitmap.CompressFormat.JPEG, quality, out)
            ScreenSnapshot(
                out.toByteArray(), bitmap.width, bitmap.height, width, height, seq = ++shots, look = MiniSkydiveAccessibilityService.brightness(bitmap),
            ).also { bitmap.recycle() }
        }
    }

    override suspend fun executeAction(cmd: ActionCommand, snapshot: ScreenSnapshot?): Boolean {
        val problem = if (cmd.verb == "open_url") open(cmd.text.trim()) else act(cmd, snapshot)
        if (problem != null) notes += "`${cmd.verb}`: $problem"
        return problem == null
    }

    /** Returns what went wrong. */
    private suspend fun open(what: String): String? {
        val url = if ("://" in what) what else "https://$what"
        if (!isWebPage(url)) return "only web pages can be opened"
        val page = web ?: try {
            create().also { web = it }
        } catch (e: RuntimeException) { // for example while the system updates its browser
            return "the hidden browser does not start: ${e.message}"
        }
        failure = null
        loading = true
        page.loadUrl(url)
        awaitLoaded(10_000L)
        return failure
    }

    /** Returns what went wrong. */
    private suspend fun act(cmd: ActionCommand, snapshot: ScreenSnapshot?): String? {
        val page = web ?: return "nothing is open yet, begin with `open_url`"
        val scale = width.toFloat() / (snapshot?.width ?: width)
        fun at(x: Float, y: Float) = (x * scale).coerceIn(0f, width - 1f) to (y * scale).coerceIn(0f, height - 1f)
        val start = at(cmd.x, cmd.y)
        val problem: String? = when (cmd.verb) {
            "click" -> null.also { page.touch(listOf(start), 60L) }
            "double_click" -> null.also { repeat(2) { page.touch(listOf(start), 40L) } }
            "right_click" -> null.also { page.touch(listOf(start), 650L) }
            "hold" -> null.also { page.touch(listOf(start), cmd.ms.toLong()) }
            "drag" -> {
                val end = at(cmd.x2, cmd.y2)
                null.also { page.touch((0..12).map { start.first + (end.first - start.first) * it / 12 to start.second + (end.second - start.second) * it / 12 }, 280L) }
            }
            "scroll" -> page.script("$SCROLL(${start.first / width}, ${start.second / height}, ${-cmd.dx}, ${-cmd.dy})")
            "type" -> page.script("$TYPE(${JSONObject.quote(cmd.text)})")
            "press" -> when (cmd.keys.lastOrNull()) {
                "back" -> if (page.canGoBack()) null.also { page.goBack() } else "there is no page to go back to"
                "enter", "return", "search" -> page.script("$ENTER()")
                else -> "only `press back` and `press enter` work here"
            }
            else -> "not possible here, only on web pages"
        }
        delay(SETTLE_MS)
        return problem
    }

    private suspend fun WebView.touch(path: List<Pair<Float, Float>>, ms: Long) {
        val began = SystemClock.uptimeMillis()
        fun finger(action: Int, at: Pair<Float, Float>) {
            val event = MotionEvent.obtain(began, SystemClock.uptimeMillis(), action, at.first, at.second, 0)
            event.source = InputDevice.SOURCE_TOUCHSCREEN
            dispatchTouchEvent(event)
            event.recycle()
        }
        finger(MotionEvent.ACTION_DOWN, path.first())
        for (at in path.drop(1)) {
            delay(ms / path.size)
            finger(MotionEvent.ACTION_MOVE, at)
        }
        if (path.size == 1) delay(ms)
        finger(MotionEvent.ACTION_UP, path.last())
        delay(80L)
    }

    /** Runs a script that returns what went wrong, or "". */
    private suspend fun WebView.script(script: String): String? {
        val result = withTimeoutOrNull(5_000L) {
            suspendCancellableCoroutine<String> { cont -> evaluateJavascript(script) { if (cont.isActive) cont.resume(it) } }
        } ?: return "the page does not answer"
        return JSONObject("{\"it\": $result}").optString("it").takeIf { it.isNotEmpty() && it != "null" }
    }

    private suspend fun awaitLoaded(limitMs: Long) {
        withTimeoutOrNull(limitMs) { while (loading) delay(50L) }
        delay(SETTLE_MS) // for what the page draws by itself
    }

    @SuppressLint("SetJavaScriptEnabled")
    private fun create() = WebView(context.applicationContext).apply {
        settings.javaScriptEnabled = true
        settings.domStorageEnabled = true
        settings.useWideViewPort = true
        settings.loadWithOverviewMode = true
        settings.allowFileAccess = false
        settings.allowContentAccess = false
        webViewClient = Pages()
        webChromeClient = Questions()
        setDownloadListener { url, _, _, _, _ -> notes += "nothing can be downloaded here: ${url.take(200)}" }
        measure(View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY), View.MeasureSpec.makeMeasureSpec(height, View.MeasureSpec.EXACTLY))
        layout(0, 0, this@HiddenPage.width, this@HiddenPage.height)
    }

    private inner class Pages : WebViewClient() {
        override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
            if (isWebPage(request.url.toString())) return false
            notes += "the page wanted to open an app, which is not possible here: ${request.url.toString().take(200)}"
            return true
        }

        override fun onPageStarted(view: WebView, url: String?, favicon: Bitmap?) {
            loading = true
        }

        override fun onPageFinished(view: WebView, url: String?) {
            loading = false
            view.evaluateJavascript(LISTS, null)
        }

        override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
            if (request.isForMainFrame) failure = "the page did not open: ${error.description}"
        }

        override fun onReceivedHttpError(view: WebView, request: WebResourceRequest, response: WebResourceResponse) {
            if (request.isForMainFrame && response.statusCode in REFUSALS) {
                failure = "this site does not let the hidden browser in (HTTP ${response.statusCode})"
            }
        }

        /** Without this, Android would end the whole app. */
        override fun onRenderProcessGone(view: WebView, detail: RenderProcessGoneDetail): Boolean {
            view.destroy()
            web = null
            loading = false
            failure = "the hidden browser has closed"
            notes += "the hidden browser has closed, open the page again"
            return true
        }
    }

    /** There is nobody to ask, and no window to ask in. */
    private inner class Questions : WebChromeClient() {
        override fun onJsAlert(view: WebView, url: String?, message: String?, result: JsResult): Boolean {
            notes += "the page said: ${message.orEmpty().take(300)}"
            result.confirm()
            return true
        }

        override fun onJsConfirm(view: WebView, url: String?, message: String?, result: JsResult): Boolean {
            notes += "the page asked (and was told no): ${message.orEmpty().take(300)}"
            result.cancel()
            return true
        }

        override fun onJsPrompt(view: WebView, url: String?, message: String?, defaultValue: String?, result: JsPromptResult) =
            onJsConfirm(view, url, message, result)

        override fun onJsBeforeUnload(view: WebView, url: String?, message: String?, result: JsResult): Boolean {
            result.confirm()
            return true
        }
    }

    override fun close() {
        open--
        web?.run {
            stopLoading()
            if (open == 0) clearCache(true)
            destroy()
        }
        web = null
        if (open == 0) { // all of them share these
            CookieManager.getInstance().removeAllCookies(null)
            WebStorage.getInstance().deleteAllData()
        }
    }

    override fun annotateCrosshair(snapshot: ScreenSnapshot, frameX: Float, frameY: Float) =
        MiniSkydiveAccessibilityService.annotateCrosshairOnJpeg(snapshot, frameX, frameY, picture().second)

    override fun getString(resId: Int, vararg formatArgs: Any?) = main.getString(resId, *formatArgs)
    override fun onOverlayCommand(cmd: ActionCommand, snapshot: ScreenSnapshot?) = Unit
    override fun onAssistantSay(text: String) = Unit
    override fun onStateChanged(state: BrainState) = Unit

    companion object {
        private const val SETTLE_MS = 400L
        private val REFUSALS = setOf(403, 429, 503)

        /** How many there are now. */
        private var open = 0

        val available get() = WebView.getCurrentWebViewPackage() != null

        private fun isWebPage(url: String) = url.startsWith("https://", ignoreCase = true) || url.startsWith("http://", ignoreCase = true)

        /** Of what is under the point (in shares of the picture), else of the page. */
        private const val SCROLL = """(function (fx, fy, dx, dy) {
  var v = window.visualViewport || { offsetLeft: 0, offsetTop: 0, width: innerWidth, height: innerHeight };
  var by = { left: dx, top: dy, behavior: 'instant' };
  for (var e = document.elementFromPoint(v.offsetLeft + fx * v.width, v.offsetTop + fy * v.height); e && e !== document.body && e !== document.documentElement; e = e.parentElement) {
    var x = e.scrollLeft, y = e.scrollTop;
    if (/auto|scroll/.test(getComputedStyle(e).overflow)) e.scrollBy(by);
    if (e.scrollLeft !== x || e.scrollTop !== y) return '';
  }
  scrollBy(by);
  return '';
})"""

        /** Instead of what is in the field, as on the screen. */
        private const val TYPE = """(function (text) {
  var e = document.activeElement;
  if (!e || !(e.isContentEditable || /^(input|textarea)$/i.test(e.tagName))) return 'no input field has the focus, click one first';
  if (e.select) e.select(); else document.execCommand('selectAll');
  if (document.execCommand('insertText', false, text)) return '';
  if (e.isContentEditable) e.textContent = text;
  else Object.getOwnPropertyDescriptor(Object.getPrototypeOf(e), 'value').set.call(e, text);
  e.dispatchEvent(new Event('input', { bubbles: true }));
  e.dispatchEvent(new Event('change', { bubbles: true }));
  return '';
})"""

        private const val ENTER = """(function () {
  var e = document.activeElement || document.body;
  var key = { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true };
  var goesOn = e.dispatchEvent(new KeyboardEvent('keydown', key)) && e.dispatchEvent(new KeyboardEvent('keypress', key));
  if (goesOn && /^textarea$/i.test(e.tagName)) document.execCommand('insertText', false, '\n');
  else if (goesOn && e.form) e.form.requestSubmit ? e.form.requestSubmit() : e.form.submit();
  else if (goesOn && /^(a|button)$/i.test(e.tagName)) e.click();
  e.dispatchEvent(new KeyboardEvent('keyup', key));
  return '';
})"""

        /** The system's list for a choice would need a window, so the page gets one of its own. */
        private const val LISTS = """(function () {
  if (window.miniSkydiveLists) return;
  window.miniSkydiveLists = true;
  window.print = function () {};
  document.addEventListener('mousedown', function (event) {
    var select = event.target.closest && event.target.closest('select');
    if (!select || select.multiple || select.size > 1 || select.disabled) return;
    event.preventDefault();
    var list = document.createElement('div');
    list.style.cssText = 'position:fixed;inset:8% 6%;z-index:2147483647;overflow:auto;background:#fff;color:#000;border:2px solid #333;font:16px sans-serif';
    Array.prototype.forEach.call(select.options, function (option) {
      if (option.disabled) return;
      var row = document.createElement('div');
      row.textContent = (option.selected ? '\u25cf ' : '') + option.text;
      row.style.cssText = 'padding:12px;border-bottom:1px solid #ccc';
      row.addEventListener('click', function (e) {
        e.stopPropagation();
        list.remove();
        select.value = option.value;
        select.dispatchEvent(new Event('input', { bubbles: true }));
        select.dispatchEvent(new Event('change', { bubbles: true }));
      });
      list.appendChild(row);
    });
    document.body.appendChild(list);
  }, true);
})()"""
    }
}
