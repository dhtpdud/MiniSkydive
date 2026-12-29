package ai.miniskydive.app.ui

import ai.miniskydive.app.brain.ActionCommand
import ai.miniskydive.app.brain.ActionParser
import ai.miniskydive.app.brain.CoordinateMapper
import ai.miniskydive.app.brain.ScreenSnapshot
import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.SystemClock
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import android.text.TextUtils
import android.util.Log
import android.view.View
import androidx.core.graphics.ColorUtils
import kotlin.math.max
import kotlin.math.min

class InkOverlayView(context: Context) : View(context) {

    /** Strokes that belong together. They share one picture and fade together. */
    private class Drawing(val sheet: Bitmap, val pinned: Boolean) {
        val canvas = Canvas(sheet)
        var lastStrokeMs = 0L
        var expiresMs = 0L
        var lasting = false
    }

    private class Label(
        val text: String,
        val at: Pair<Float, Float>, // as the model wrote it
        val image: Bitmap,
        val left: Float,
        val top: Float,
        val box: Box,
        val opacity: Float,
        val anim: String,
        val bornMs: Long,
        val expiresMs: Long,
    )

    private class Ripple(val x: Float, val y: Float, val startMs: Long)

    private val drawings = mutableListOf<Drawing>()
    private val labels = mutableListOf<Label>()
    private val ripples = mutableListOf<Ripple>()
    private var captionText: String = ""
    private var captionExpiresMs: Long = 0L

    /** Where the floating bar is, so that no label lands under it. */
    var barBox: () -> Box? = { null }

    /** The bar with the answer and the input field above it. */
    var panelBox: () -> Box? = { null }
    private var progress: StaticLayout? = null
    private var progressExpiresMs = 0L

    private val density = resources.displayMetrics.density.coerceAtLeast(1f)
    private val imagePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f * density
        color = Color.parseColor("#FF5A5F")
    }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 14f * density
        isFakeBoldText = true
        color = Color.WHITE
    }
    private val boxRect = RectF()
    private val progressPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 13f * this@InkOverlayView.density // TextPaint has a density of its own
        color = Color.WHITE
    }

    /** Beside the floating bar: what was heard, or what the AI thinks or does. "" removes it. */
    fun showProgress(text: String, ms: Long = 7000L) {
        post { // after a `clearTemporary` that was asked for before it
            val line = text.trim().replace(Regex("\\s+"), " ")
            val room = (width * 0.9f - 24f * density).coerceIn(1f, 480f * density).toInt()
            progress = if (line.isEmpty()) null else StaticLayout.Builder.obtain(line, 0, line.length, progressPaint, room)
                .setAlignment(Layout.Alignment.ALIGN_CENTER).setMaxLines(2).setEllipsize(TextUtils.TruncateAt.END).build()
            progressExpiresMs = SystemClock.uptimeMillis() + ms
            invalidate()
        }
    }

    fun showTouchRipple(physX: Float, physY: Float) {
        post {
            ripples.add(Ripple(physX, physY, SystemClock.uptimeMillis()))
            invalidate()
        }
    }

    fun applyOverlayCommand(cmd: ActionCommand, snap: ScreenSnapshot?) {
        post {
            val physW = (snap?.physWidth ?: width).coerceAtLeast(1)
            val physH = (snap?.physHeight ?: height).coerceAtLeast(1)
            val frameW = snap?.width ?: physW
            val frameH = snap?.height ?: physH
            val scale = max(physW, physH).toFloat() / max(frameW, frameH).coerceAtLeast(1)
            fun physical(x: Float, y: Float) = CoordinateMapper.toPhysical(x, y, frameW, frameH, physW, physH)
            try {
                when (cmd.verb) {
                    "clear" -> clear()
                    "caption" -> {
                        captionText = cmd.text
                        captionExpiresMs = SystemClock.uptimeMillis() + cmd.ttlMs
                    }
                    "label" -> addLabel(cmd, physical(cmd.x, cmd.y), scale)
                    "pen", "marker" -> addStroke(cmd, cmd.points.map { (x, y) -> physical(x, y) }, scale)
                }
            } catch (e: Exception) { // a drawing that fails must not take the whole assistant down
                Log.w(TAG, "Cannot draw ${cmd.verb}", e)
            }
            invalidate()
        }
    }

    /** Leaves what the user wanted to stay. */
    fun clearTemporary() {
        post {
            drawings.removeAll { !it.pinned }
            labels.removeAll { it.expiresMs != Long.MAX_VALUE }
            captionText = ""
            progress = null
            invalidate()
        }
    }

    private fun clear() {
        drawings.clear()
        labels.clear()
        captionText = ""
    }

    private fun addStroke(cmd: ActionCommand, points: List<Pair<Float, Float>>, scale: Float) {
        if (points.size < 2 || width <= 0 || height <= 0) return
        val now = SystemClock.uptimeMillis()
        val pinned = cmd.ttlMs == 0L
        val lasting = cmd.ttlMs > 20_000L
        val alike = drawings.lastOrNull { it.pinned == pinned && it.sheet.width == width && it.sheet.height == height }
        // A picture stays whole, however long it took to paint. Each one takes as much memory as the screen, so only a few exist.
        val drawing = alike?.takeIf { now - it.lastStrokeMs < 4000L || lasting && it.lasting || drawings.size >= 4 }
            ?: Drawing(Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888), pinned).also { drawings.add(it) }
        drawing.lastStrokeMs = now
        drawing.lasting = drawing.lasting || lasting
        drawing.expiresMs = if (pinned) Long.MAX_VALUE else max(drawing.expiresMs, now + cmd.ttlMs)
        fun color(name: String?) = name?.let(ActionParser::hexColor)?.let(Color::parseColor)
        drawInk(
            drawing.canvas, points,
            toolName = cmd.style["tool"] ?: cmd.verb,
            color = color(cmd.color) ?: DEFAULT_INK,
            width = cmd.width * scale,
            fill = color(cmd.style["fill"]),
            gradient = color(cmd.style["gradient"]),
            opacity = cmd.style["opacity"]?.toFloat() ?: 1f,
            density = density,
        )
    }

    private fun addLabel(cmd: ActionCommand, at: Pair<Float, Float>, scale: Float) {
        val now = SystemClock.uptimeMillis()
        val style = cmd.style
        fun color(name: String?) = name?.let(ActionParser::hexColor)?.let(Color::parseColor)
        fun dark(c: Int) = ColorUtils.calculateLuminance(c) < .2
        val ownPlate = color(style["bg"])
        val ink = color(cmd.color) ?: if (ownPlate != null && !dark(ownPlate)) DARK else LIGHT
        val contrast = if (dark(ink)) LIGHT else DARK
        val plate = if (style["bg"] == "off") null else ownPlate ?: contrast
        fun effect(key: String) = if (style[key] == "on") contrast else color(style[key])
        val outline = effect("outline")
        val glow = effect("glow")
        // Bare letters must stay readable on any background.
        val shadow = if (style["shadow"] == null && plate == null && outline == null && glow == null) contrast else effect("shadow")
        val (image, pad) = renderLabel(
            cmd.text, style["size"]?.toFloat()?.times(scale) ?: (16f * density), width, height,
            style["wrap"]?.toFloat()?.times(scale), (style["spacing"]?.toFloat() ?: 0f) * scale,
            LabelLook(ink, plate, color(style["gradient"]), outline, shadow, glow, style),
        )
        val w = (image.width - 2 * pad).toFloat()
        val h = (image.height - 2 * pad).toFloat()
        val anchor = style["anchor"]?.takeIf { it != "center" } ?: if (style["anchor"] == null) "nw" else ""
        val left = at.first - w * if ('w' in anchor) 0f else if ('e' in anchor) 1f else .5f
        val top = at.second - h * if ('n' in anchor) 0f else if ('s' in anchor) 1f else .5f
        val wanted = Box(left, top, left + w, top + h)
        val pinned = cmd.ttlMs == 0L
        // A label repeated on the spot, or a new one at the same point (a countdown), replaces the old one.
        // Passing text does not replace text the user asked to keep.
        labels.removeAll {
            it.at == cmd.x to cmd.y && (pinned || it.expiresMs != Long.MAX_VALUE) || it.text == cmd.text && it.box.overlaps(wanted)
        }
        val box = placeLabel(left, top, w, h, width.toFloat(), height.toFloat(), listOfNotNull(barBox()) + labels.map { it.box })
        labels.add(
            Label(
                cmd.text, cmd.x to cmd.y, image, box.left - pad, box.top - pad, box, style["opacity"]?.toFloat() ?: 1f,
                if (ValueAnimator.areAnimatorsEnabled()) style["anim"] ?: "fade" else "none",
                now, if (pinned) Long.MAX_VALUE else now + cmd.ttlMs,
            )
        )
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val now = SystemClock.uptimeMillis()
        var next = Long.MAX_VALUE // when something on screen changes again
        fun fade(expiresMs: Long): Float {
            next = min(next, max(now, expiresMs))
            return if (now <= expiresMs) 1f else 1 - (now - expiresMs) / FADE_MS.toFloat()
        }
        drawings.removeAll { it.expiresMs != Long.MAX_VALUE && now >= it.expiresMs + FADE_MS }
        labels.removeAll { it.expiresMs != Long.MAX_VALUE && now >= it.expiresMs + FADE_MS }
        ripples.removeAll { now >= it.startMs + RIPPLE_MS }

        for (d in drawings) {
            imagePaint.alpha = (255 * fade(d.expiresMs)).toInt()
            canvas.drawBitmap(d.sheet, 0f, 0f, imagePaint)
        }

        for (lb in labels) {
            val t = (now - lb.bornMs) / 1000f
            val m = labelMotion(lb.anim, t)
            if (t < .7f) next = now else if (lb.anim == "pulse") next = min(next, now + 33)
            imagePaint.alpha = (255 * m.opacity * lb.opacity * fade(lb.expiresMs)).toInt().coerceIn(0, 255)
            canvas.save()
            canvas.translate(m.dx * lb.image.height, m.dy * lb.image.height)
            canvas.scale(m.scale, m.scale, lb.left + lb.image.width / 2f, lb.top + lb.image.height / 2f)
            canvas.drawBitmap(lb.image, lb.left, lb.top, imagePaint)
            canvas.restore()
        }

        if (captionText.isNotBlank() && now >= captionExpiresMs + FADE_MS) captionText = ""
        if (captionText.isNotBlank()) {
            val fade = fade(captionExpiresMs)
            val tw = textPaint.measureText(captionText).coerceAtMost(width * 0.84f)
            val cx = width / 2f
            val by = height * 0.16f
            boxRect.set(cx - tw / 2f - 16f * density, by - 26f * density, cx + tw / 2f + 16f * density, by + 10f * density)
            fillPaint.color = Color.parseColor("#0F172A")
            fillPaint.alpha = (225 * fade).toInt()
            canvas.drawRoundRect(boxRect, 14f * density, 14f * density, fillPaint)
            textPaint.alpha = (255 * fade).toInt()
            canvas.drawText(captionText, boxRect.left + 16f * density, by - 3f * density, textPaint)
        }

        if (now >= progressExpiresMs + FADE_MS) progress = null
        progress?.let { drawProgress(canvas, it, fade(progressExpiresMs)) }

        for (rp in ripples) {
            next = now
            val p = (now - rp.startMs) / RIPPLE_MS.toFloat()
            strokePaint.alpha = ((1f - p) * 230).toInt()
            canvas.drawCircle(rp.x, rp.y, (10f + 28f * p) * density, strokePaint)
        }

        // What stays on screen for good must not redraw it for good.
        if (next <= now) postInvalidateOnAnimation() else if (next < Long.MAX_VALUE) postInvalidateDelayed(next - now)
    }

    private fun drawProgress(canvas: Canvas, text: StaticLayout, visible: Float) {
        val pad = 12f * density
        val gap = 8f * density
        val w = (0 until text.lineCount).maxOf(text::getLineWidth) + 2 * pad
        val h = text.height + pad
        val panel = panelBox() ?: Box(width / 2f, height * .85f, width / 2f, height * .85f)
        val cx = ((panel.left + panel.right) / 2).coerceIn(w / 2, max(w / 2, width - w / 2))
        val top = if (panel.top > height / 2f) panel.top - gap - h else panel.bottom + gap
        boxRect.set(cx - w / 2, top, cx + w / 2, top + h)
        fillPaint.color = Look.color("#111824")
        progressPaint.color = Look.color("#FFFFFF")
        fillPaint.alpha = ((if (Look.isGlass) 150 else 215) * visible).toInt()
        canvas.drawRoundRect(boxRect, pad, pad, fillPaint)
        progressPaint.alpha = (255 * visible).toInt()
        canvas.save()
        canvas.translate(cx - text.width / 2f, top + pad / 2)
        text.draw(canvas)
        canvas.restore()
    }

    private companion object {
        const val TAG = "InkOverlayView"
        const val FADE_MS = 1000L
        const val RIPPLE_MS = 520L
        val DARK = Color.parseColor("#111824")
        val LIGHT = Color.parseColor("#F8FAFC")
        val DEFAULT_INK = Color.parseColor("#FF685C")
    }
}
