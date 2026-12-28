package ai.miniskydive.app.ui

import ai.miniskydive.app.brain.AppPreferences
import android.content.Context
import android.content.res.Configuration
import android.graphics.Color
import java.util.Locale

/** The colours of the app. The code names those of the dark look, and the other looks replace them here. */
object Look {
    private val LIGHT = mapOf(
        "#0B0F19" to "#F1F4F9", "#131B2E" to "#FFFFFF", "#26324D" to "#D5DCE8", // the page and its cards
        "#0F172A" to "#F8FAFC", "#334155" to "#B6C1D1", // input fields
        "#FFFFFF" to "#0F172A", "#CBD5E1" to "#334155", "#94A3B8" to "#475569", "#38BDF8" to "#0369A1", // text
        "#FCD34D" to "#92400E", "#1F2937" to "#FFF7E6", "#F59E0B" to "#B45309", "#10B981" to "#047857", // buttons and states
        "#1E293B" to "#E8EDF5", "#475569" to "#B6C1D1", "#E2E8F0" to "#1E293B", "#FDA4AF" to "#BE123C", "#818CF8" to "#4F46E5",
        "#EE111827" to "#F7FFFFFF", "#F2111827" to "#F7FFFFFF", "#F00F172A" to "#F7FFFFFF", "#240F172A" to "#140F172A", // over other apps
        "#111824" to "#FFFFFF",
    )
    private val GLASS = mapOf(
        "#0B0F19" to "#590B0F19", "#131B2E" to "#A6131B2E", "#26324D" to "#59FFFFFF", "#0F172A" to "#800F172A", "#334155" to "#59FFFFFF",
        "#1F2937" to "#801F2937", "#1E293B" to "#661E293B", "#94A3B8" to "#D3DCE8", "#64748B" to "#B4C0D0",
        "#EE111827" to "#A6111827", "#F2111827" to "#B3111827", "#F00F172A" to "#8C0F172A", "#6366F1" to "#8CFFFFFF",
    )

    @Volatile
    var name = "dark"
        private set

    val isLight get() = name == "light"
    val isGlass get() = name == "glass"

    /** `theme` as in the settings: "auto" follows the system. */
    fun use(context: Context, theme: String) {
        val night = context.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK == Configuration.UI_MODE_NIGHT_YES
        name = if (theme == "auto") (if (night || context.isTelevision()) "dark" else "light") else theme
    }

    fun hex(dark: String) = when (name) {
        "light" -> LIGHT[dark] ?: dark
        "glass" -> GLASS[dark] ?: dark
        else -> dark
    }

    fun color(dark: String): Int = Color.parseColor(hex(dark))
}

/** With the texts in the language that the user has chosen for this app. */
fun Context.inChosenLanguage(language: String = AppPreferences.option(this, "ui_language")): Context =
    if (language == "auto") this else createConfigurationContext(Configuration().apply { setLocale(Locale.forLanguageTag(language)) })
