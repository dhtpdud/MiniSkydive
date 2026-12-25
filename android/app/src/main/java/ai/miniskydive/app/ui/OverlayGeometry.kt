package ai.miniskydive.app.ui

import kotlin.math.PI
import kotlin.math.IEEErem
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin

/** Left, top, right, bottom. Not `android.graphics.RectF`, so that this file runs in plain unit tests. */
data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    fun overlaps(o: Box) = left < o.right && right > o.left && top < o.bottom && bottom > o.top
}

/** Each curve is x0 y0, two control points, x1 y1. */
class SmoothPath(val curves: List<FloatArray>, val closed: Boolean)

// A sharper turn than this is a corner to keep, not a curve to smooth. Shapes have more real corners than lines.
private val LINE_CORNER = Math.toRadians(70.0)
private val SHAPE_CORNER = Math.toRadians(50.0)

fun smoothPath(raw: List<Pair<Float, Float>>): SmoothPath {
    var points = raw.filterIndexed { i, p -> i == 0 || p != raw[i - 1] }
    if (points.size == 1) points = points + points
    val closed = points.size > 3 && distance(points.first(), points.last()) < 4f
    if (closed) points = points.dropLast(1) + points.first()

    fun isCorner(i: Int): Boolean {
        val a = points[if (i > 0) i - 1 else points.size - 2]
        val b = points[i]
        val c = points[if (i + 1 < points.size) i + 1 else 1]
        val turn = atan2(c.second - b.second, c.first - b.first) - atan2(b.second - a.second, b.first - a.first)
        return abs(turn.toDouble().IEEErem(2 * PI)) > if (closed) SHAPE_CORNER else LINE_CORNER
    }

    var corners = (1 until points.size - 1).filter(::isCorner)
    if (closed && corners.isNotEmpty() && !isCorner(0)) { // start at a corner, so the seam does not become one
        val first = corners.first()
        points = points.subList(first, points.size - 1) + points.subList(0, first + 1)
        corners = (1 until points.size - 1).filter(::isCorner)
    }
    val ends = listOf(0) + corners + (points.size - 1)
    return SmoothPath(ends.zipWithNext().flatMap { (from, to) -> curve(points.subList(from, to + 1), closed && corners.isEmpty()) }, closed)
}

/** Bends scale with each segment, so uneven spacing does not make the line bulge. */
private fun curve(p: List<Pair<Float, Float>>, closed: Boolean): List<FloatArray> {
    fun unit(x: Float, y: Float) = max(1e-6f, hypot(x, y)).let { x / it to y / it }
    val step = p.zipWithNext { a, b -> unit(b.first - a.first, b.second - a.second) }
    // The direction through point i. Number 0 joins the two ends.
    val turn = step.indices.map { i ->
        val before = step[if (i > 0) i - 1 else step.size - 1]
        unit(step[i].first + before.first, step[i].second + before.second)
    }
    fun away(s: Pair<Float, Float>, t: Pair<Float, Float>) = 2 * s.first - t.first to 2 * s.second - t.second
    val (first, last) = when {
        closed -> turn[0] to turn[0]
        step.size > 1 -> away(step[0], turn[1]) to away(step.last(), turn.last())
        else -> step[0] to step[0]
    }
    val heading = listOf(first) + turn.drop(1) + last
    return p.zipWithNext().mapIndexed { i, (a, b) ->
        val third = distance(a, b) / 3
        floatArrayOf(
            a.first, a.second,
            a.first + heading[i].first * third, a.second + heading[i].second * third,
            b.first - heading[i + 1].first * third, b.second - heading[i + 1].second * third,
            b.first, b.second,
        )
    }
}

private fun distance(a: Pair<Float, Float>, b: Pair<Float, Float>) = hypot(a.first - b.first, a.second - b.second)

/** The free spot nearest to the requested one, on screen and clear of the `taken` boxes. */
fun placeLabel(x: Float, y: Float, w: Float, h: Float, areaW: Float, areaH: Float, taken: List<Box>): Box {
    val gap = 8f
    fun at(left: Float, top: Float): Box {
        val l = left.coerceIn(0f, max(0f, areaW - w))
        val t = top.coerceIn(0f, max(0f, areaH - h))
        return Box(l, t, l + w, t + h)
    }
    val spots = listOf(at(x, y)) + taken.flatMap {
        listOf(at(it.left - w - gap, y), at(it.right + gap, y), at(x, it.top - h - gap), at(x, it.bottom + gap))
    }
    val free = spots.filter { spot -> taken.none(spot::overlaps) }
    return free.ifEmpty { spots.take(1) }.minBy { hypot(it.left - x, it.top - y) }
}

/** dx and dy are in units of the label's height. */
class Motion(val scale: Float = 1f, val dx: Float = 0f, val dy: Float = 0f, val opacity: Float = 1f)

/** Where a label is `t` seconds after it appeared. */
fun labelMotion(anim: String, t: Float): Motion {
    val p = min(1f, t / .35f)
    val fade = min(1f, t / .18f)
    return when (anim) {
        "none" -> Motion()
        "pop" -> Motion(scale = 1 + .45f * (2.7f * (p - 1).pow(3) + 1.7f * (p - 1).pow(2)), opacity = fade)
        "slide" -> Motion(dy = .6f * (1 - p).pow(3), opacity = fade)
        "shake" -> Motion(dx = .12f * sin(t * 42) * max(0f, 1 - t / .6f), opacity = fade)
        "pulse" -> Motion(opacity = fade * (.7f + .3f * cos(t * 4.5f)))
        else -> Motion(opacity = fade)
    }
}
