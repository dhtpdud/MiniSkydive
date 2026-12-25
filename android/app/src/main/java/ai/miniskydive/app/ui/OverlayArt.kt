package ai.miniskydive.app.ui

import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PathMeasure
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import androidx.core.graphics.ColorUtils
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.random.Random

// Everything here draws on the canvas of a bitmap: blurred paint does not work on a hardware canvas before Android 9,
// and a stroke that is drawn once costs nothing in later frames.

/** BlurMaskFilter wants a radius where the numbers here, taken from the Windows app, are the blur's standard deviation. */
private fun blur(deviation: Float) = BlurMaskFilter(max(.5f, deviation * 1.7f), BlurMaskFilter.Blur.NORMAL)

/**
 * width: in dp; taper: how much the ends thin out; grain: how much paper shows through; bristles: hairs that leave
 * streaks; soft: blur, as a share of the width; alpha: opacity of the ink; fill: opacity of a filled area.
 */
private class InkTool(
    val width: Float,
    val alpha: Float = 1f,
    val fill: Float = alpha,
    val taper: Float = 0f,
    val grain: Float = 0f,
    val bristles: Int = 0,
    val soft: Float = 0f,
    val square: Boolean = false,
    val nib: Boolean = false,
    val wash: Boolean = false,
    val glow: Boolean = false,
    val relief: Boolean = false,
)

private val TOOLS = mapOf(
    "pen" to InkTool(4.5f),
    "marker" to InkTool(20f, alpha = .45f),
    "highlighter" to InkTool(23f, alpha = .4f, square = true),
    "pencil" to InkTool(3.6f, alpha = .9f, taper = .5f, grain = .3f),
    "charcoal" to InkTool(14f, alpha = .85f, taper = .35f, grain = .48f, soft = .03f),
    "crayon" to InkTool(12f, alpha = .95f, grain = .34f),
    "brush" to InkTool(18f, taper = .85f, bristles = 16),
    "oil" to InkTool(27f, taper = .25f, bristles = 22, relief = true),
    "calligraphy" to InkTool(14f, nib = true),
    "watercolor" to InkTool(40f, alpha = .75f, wash = true),
    "airbrush" to InkTool(54f, alpha = .8f, soft = .3f, grain = .12f),
    "neon" to InkTool(7f, glow = true, fill = .3f),
)

private val ERASE = PorterDuffXfermode(PorterDuff.Mode.DST_OUT)

/** A tile of random transparency: the more `grain`, the more of it is solid. */
private val noiseTiles = HashMap<Float, Bitmap>()
private fun noise(grain: Float): Bitmap = noiseTiles.getOrPut(grain) {
    val random = Random(7)
    val pixels = IntArray(128 * 128) { Color.argb((255 * ((grain - random.nextFloat()) * 3 + .5f).coerceIn(0f, 1f)).toInt(), 0, 0, 0) }
    Bitmap.createBitmap(pixels, 128, 128, Bitmap.Config.ARGB_8888)
}

/** Draw one `pen` or `marker` stroke. `width` is in pixels, 0 = the tool's own. */
fun drawInk(canvas: Canvas, points: List<Pair<Float, Float>>, toolName: String, color: Int, width: Float, fill: Int?, gradient: Int?, opacity: Float, density: Float) {
    val tool = TOOLS[toolName] ?: TOOLS.getValue("pen")
    val size = if (width > 0f) width else tool.width * density
    val smooth = smoothPath(if (fill != null) points + points.first() else points)
    val shape = smooth.closed || fill != null
    val path = Path()
    smooth.curves.forEachIndexed { i, c ->
        if (i == 0) path.moveTo(c[0], c[1])
        path.cubicTo(c[2], c[3], c[4], c[5], c[6], c[7])
    }
    val bounds = RectF()
    path.computeBounds(bounds, true)
    val first = smooth.curves.first()
    val last = smooth.curves.last()
    // Down a closed shape, along an open stroke.
    fun shader(from: Int): Shader? = gradient?.let {
        if (shape) LinearGradient(0f, bounds.top, 0f, max(bounds.bottom, bounds.top + 1), from, it, Shader.TileMode.CLAMP)
        else LinearGradient(first[0], first[1], last[6] + .01f, last[7], from, it, Shader.TileMode.CLAMP)
    }
    val pad = size * (.5f + 3 * max(tool.soft, if (tool.glow) .9f else 0f)) + 3
    val area = RectF(bounds).apply { inset(-pad, -pad) }

    fun layer(alpha: Float, draw: () -> Unit) {
        val saved = canvas.saveLayerAlpha(area, (255 * alpha).toInt().coerceIn(0, 255))
        draw()
        canvas.restoreToCount(saved)
    }

    fun paint(paintColor: Int, blend: Shader? = null) = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
        this.color = paintColor
        this.shader = blend
        strokeWidth = size
        strokeJoin = Paint.Join.ROUND
        strokeCap = if (tool.square && !shape) Paint.Cap.BUTT else Paint.Cap.ROUND
    }

    fun texture(filled: Boolean) {
        if (tool.wash) { // uneven pigment, and a darker rim where the water dries
            canvas.drawPath(path, paint(Color.argb(110, 0, 0, 0)).apply {
                xfermode = ERASE
                maskFilter = blur(size * .12f)
                style = if (filled) Paint.Style.FILL else Paint.Style.STROKE
                strokeWidth = size * .72f
            })
        }
        val grain = if (tool.wash) .3f else tool.grain
        if (grain <= 0f) return
        val tile = BitmapShader(noise(grain), Shader.TileMode.REPEAT, Shader.TileMode.REPEAT)
        val spot = density * if (tool.wash) 14f else .6f
        tile.setLocalMatrix(Matrix().apply { setScale(spot, spot) })
        canvas.drawRect(area, paint(Color.BLACK, tile).apply {
            xfermode = ERASE
            if (tool.wash) alpha = 90
        })
    }

    canvas.saveLayerAlpha(area, (255 * opacity).toInt())
    val sameInk = fill == color && !tool.glow
    if (fill != null) {
        layer(tool.fill) {
            canvas.drawPath(path, paint(fill, shader(fill)).apply { style = if (sameInk) Paint.Style.FILL_AND_STROKE else Paint.Style.FILL })
            texture(filled = true)
        }
    }
    if (tool.glow) {
        for ((spread, strength) in listOf(.9f to 255, .3f to 128)) {
            canvas.drawPath(path, paint(color, if (fill == null) shader(color) else null).apply {
                style = Paint.Style.STROKE
                maskFilter = blur(size * spread)
                alpha = strength
            })
        }
        canvas.drawPath(path, paint(ColorUtils.blendARGB(color, Color.WHITE, .75f)).apply {
            style = Paint.Style.STROKE
            strokeWidth = size * .7f
            maskFilter = blur(size * .08f)
        })
    } else if (!sameInk) {
        layer(tool.alpha) {
            val ink = paint(color, if (fill == null) shader(color) else null)
            if (tool.taper > 0f || tool.nib) {
                drawByHand(canvas, path, tool, size, shape, ink)
            } else {
                ink.style = Paint.Style.STROKE
                if (tool.soft > 0f) ink.maskFilter = blur(size * tool.soft)
                canvas.drawPath(path, ink)
            }
            texture(filled = false)
        }
    }
    canvas.restore()
}

/** Strokes whose width changes on the way: a slanted nib, pressure that eases off, and the hairs of a brush. */
private fun drawByHand(canvas: Canvas, path: Path, tool: InkTool, size: Float, closed: Boolean, ink: Paint) {
    val measure = PathMeasure(path, false)
    val count = ceil(measure.length / max(1.2f, size / 12)).toInt().coerceIn(2, 1500)
    val at = FloatArray(2)
    val ahead = FloatArray(2)
    val line = (0..count).map { i ->
        measure.getPosTan(measure.length * i / count, at, ahead)
        floatArrayOf(at[0], at[1], -ahead[1], ahead[0])
    }
    if (tool.nib) {
        val nx = cos(.7f) * size / 2
        val ny = -sin(.7f) * size / 2
        ink.style = Paint.Style.FILL_AND_STROKE
        ink.strokeWidth = max(1f, size * .1f)
        line.zipWithNext { a, b ->
            canvas.drawPath(Path().apply {
                moveTo(a[0] + nx, a[1] + ny)
                lineTo(a[0] - nx, a[1] - ny)
                lineTo(b[0] - nx, b[1] - ny)
                lineTo(b[0] + nx, b[1] + ny)
                close()
            }, ink)
        }
        return
    }
    val press = FloatArray(count + 1) { i ->
        val t = i / count.toFloat()
        if (closed) 1f else 1 - tool.taper * (1 - min(1f, t / .12f).pow(.6f) * min(1f, (1 - t) / .35f).pow(.7f))
    }
    fun hair(offset: Float, width: Float, until: Int, paint: Paint) {
        for (i in 0 until until) {
            val a = line[i]
            val b = line[i + 1]
            val oa = offset * press[i] * size / 2
            val ob = offset * press[i + 1] * size / 2
            paint.strokeWidth = max(1f, width * press[i])
            canvas.drawLine(a[0] + a[2] * oa, a[1] + a[3] * oa, b[0] + b[2] * ob, b[1] + b[3] * ob, paint)
        }
    }
    if (tool.bristles == 0) {
        hair(0f, size, count, ink)
        return
    }
    val random = Random(count)
    val width = size * 2.6f / tool.bristles
    val dry = Paint(ink).apply { alpha = if (tool.relief) 255 else 120 }
    hair(0f, size * .9f, count, dry)
    for (i in 0 until tool.bristles) {
        val offset = -1 + 2f * i / (tool.bristles - 1)
        val until = if (closed) count else max(2, (count * (1 - random.nextFloat() * tool.taper * .3f)).toInt())
        hair(offset * .92f, width, until, Paint(ink).apply { alpha = random.nextInt(110, 255) })
        if (tool.relief) { // thick paint catches the light on its ridges
            val light = if (random.nextBoolean()) Color.WHITE else Color.BLACK
            hair(offset * .92f, width * .5f, until, Paint(ink).apply {
                shader = null
                color = ColorUtils.setAlphaComponent(light, random.nextInt(15, 60))
            })
        }
    }
}

/** Colors are null when that part is not wanted. */
class LabelLook(
    val color: Int,
    val plate: Int?,
    val gradient: Int?,
    val outline: Int?,
    val shadow: Int?,
    val glow: Int?,
    val style: Map<String, String>,
)

/** The label as a picture, made smaller where needed to fit the screen, and the margin around it. */
fun renderLabel(text: String, wantedPx: Float, areaW: Int, areaH: Int, wrapPx: Float?, spacingPx: Float, look: LabelLook): Pair<Bitmap, Int> {
    val style = look.style
    val angle = Math.toRadians((style["rotate"]?.toFloat() ?: 0f).toDouble())
    val cos = abs(cos(angle)).toFloat()
    val sin = abs(sin(angle)).toFloat()
    val longest = min(areaW / max(cos, .01f), areaH / max(sin, .01f)) // the longest line that fits at this angle
    val paint = TextPaint(Paint.ANTI_ALIAS_FLAG or Paint.SUBPIXEL_TEXT_FLAG).apply {
        typeface = Typeface.create(Typeface.create(style["font"], Typeface.NORMAL), (style["weight"]?.toFloat() ?: 600f).toInt(), style["italic"] == "on")
        isUnderlineText = style["underline"] == "on"
        isStrikeThruText = style["strike"] == "on"
    }
    val align = when (style["align"]) {
        "center" -> Layout.Alignment.ALIGN_CENTER
        "right" -> Layout.Alignment.ALIGN_OPPOSITE
        else -> Layout.Alignment.ALIGN_NORMAL
    }
    fun lay(width: Int) = StaticLayout.Builder.obtain(text, 0, text.length, paint, width).setAlignment(align).setIncludePad(false).build()

    var px = max(8f, wantedPx)
    var insetX: Float
    var insetY: Float
    var layout: StaticLayout
    while (true) {
        paint.textSize = px
        paint.letterSpacing = spacingPx / px
        insetX = if (look.plate != null) px * .6f else 0f
        insetY = if (look.plate != null) px * .3f else 0f
        layout = lay(max(px, min(wrapPx ?: (px * 30), longest - 2 * insetX)).toInt())
        layout = lay(ceil((0 until layout.lineCount).maxOf { layout.getLineWidth(it) }).toInt().coerceIn(1, layout.width))
        val w = layout.width + 2 * insetX
        val h = layout.height + 2 * insetY
        val over = max((w * cos + h * sin) / areaW, (w * sin + h * cos) / areaH)
        if (over <= 1f || px <= 8f) break
        px = max(8f, px * over.pow(-.5f).coerceIn(.5f, .95f))
    }

    val pad = ceil(px * if (look.glow != null) .5f else .25f).toInt() + 4
    val image = Bitmap.createBitmap(
        ceil(layout.width + 2 * insetX).toInt() + 2 * pad, ceil(layout.height + 2 * insetY).toInt() + 2 * pad, Bitmap.Config.ARGB_8888,
    )
    val canvas = Canvas(image)
    look.plate?.let {
        val box = RectF(pad.toFloat(), pad.toFloat(), (image.width - pad).toFloat(), (image.height - pad).toFloat())
        val radius = min(px * 1.1f, box.height() / 2)
        canvas.drawRoundRect(box, radius, radius, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = ColorUtils.setAlphaComponent(it, 228) })
    }
    canvas.translate(pad + insetX, pad + insetY)
    fun pass(color: Int, spread: Float = 0f, line: Float = 0f) {
        paint.color = color
        paint.maskFilter = if (spread > 0f) blur(spread) else null
        paint.style = if (line > 0f) Paint.Style.FILL_AND_STROKE else Paint.Style.FILL
        paint.strokeWidth = line
        paint.strokeJoin = Paint.Join.ROUND
        layout.draw(canvas)
    }
    val rim = if (look.outline != null) px * .11f else 0f
    look.glow?.let {
        pass(it, px * .14f, rim + px * .06f)
        pass(it, px * .05f, rim)
    }
    look.shadow?.let {
        canvas.save()
        canvas.translate(0f, max(1f, px * .035f))
        pass(it, max(1.2f, px * .05f), rim + px * .03f)
        canvas.restore()
    }
    look.outline?.let { pass(it, line = rim) }
    look.gradient?.let {
        paint.shader = LinearGradient(0f, 0f, 0f, layout.height.toFloat(), look.color, it, Shader.TileMode.CLAMP)
    }
    pass(look.color)
    val turn = style["rotate"]?.toFloat() ?: return image to pad
    return Bitmap.createBitmap(image, 0, 0, image.width, image.height, Matrix().apply { setRotate(turn) }, true) to pad
}
