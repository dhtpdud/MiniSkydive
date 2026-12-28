package ai.miniskydive.app.ui

import android.content.Context
import android.content.res.Configuration
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.StateListDrawable
import android.view.ViewGroup
import androidx.core.view.descendants

fun Context.isTelevision(): Boolean =
    resources.configuration.uiMode and Configuration.UI_MODE_TYPE_MASK == Configuration.UI_MODE_TYPE_TELEVISION

/** Everything a quarter larger on a TV, which is looked at from across the room. */
fun Context.scaledForTelevision(): Context =
    if (!isTelevision()) this else createConfigurationContext(
        Configuration().apply { densityDpi = this@scaledForTelevision.resources.configuration.densityDpi * 5 / 4 }
    )

/** Shows which of the things in here the remote control has selected. */
fun ViewGroup.addFocusRings() {
    val density = resources.displayMetrics.density
    for (view in descendants.filter { it.isClickable }) {
        val ring = GradientDrawable().apply {
            cornerRadius = 12f * density
            setColor(Color.parseColor("#33FFFFFF"))
            setStroke((3f * density).toInt(), Color.WHITE)
        }
        view.foreground = StateListDrawable().apply { addState(intArrayOf(android.R.attr.state_focused, android.R.attr.state_window_focused), ring) }
    }
}
