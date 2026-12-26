package ai.miniskydive.app.brain

import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlin.math.ln

/** A way that worked for an earlier task, in words. */
data class Route(val id: Int, val task: String, val steps: String) {
    val line get() = "#$id $task: $steps"
}

/** Routes, so that a similar request needs no trial and error. One JSON object per line, the one that was useful last at the end. */
class TaskRoutes(private val file: File) {
    private class Saved(var nextId: Int, var routes: List<Route>)

    fun all(): List<Route> = try {
        read().routes
    } catch (_: IOException) {
        emptyList()
    }

    /**
     * Saves a route, in place of the one with the same task name. False if it is not fit to keep.
     * The file stays within `maxBytes`: the routes unused for longest make room.
     */
    fun save(task: String, steps: String, typed: List<String>, maxBytes: Long): Boolean {
        fun clean(text: String) = typed.map { oneLine(it) }.filter { it.length >= 3 }.sortedByDescending { it.length }
            .fold(oneLine(text)) { rest, secret -> rest.replace(secret, "…", ignoreCase = true) } // it may be a password or a message
        val name = clean(task)
        val way = clean(steps)
        if (listOf(name, way).any { it.trim('…', ' ').isEmpty() } || name.length > MAX_TASK_CHARS || way.length > MAX_STEPS_CHARS) return false
        update { saved ->
            val old = saved.routes.firstOrNull { it.task.equals(name, ignoreCase = true) }
            val route = Route(old?.id ?: saved.nextId, name, way)
            saved.nextId = maxOf(saved.nextId, route.id + 1)
            var room = maxBytes - size(nextIdRow(saved.nextId))
            saved.routes = (saved.routes.filter { it != old } + route).takeLastWhile {
                room -= size(json(it))
                room >= 0
            }
        }
        return true
    }

    /** It worked again: the routes at the front are the first to go when the file is full. */
    fun touch(id: Int) = update { saved -> saved.routes = saved.routes.sortedBy { it.id == id } }

    fun drop(id: Int) = update { saved -> saved.routes = saved.routes.filter { it.id != id } }

    /** Raises IOException if the file exists but cannot be read. */
    private fun read(): Saved {
        val saved = Saved(1, emptyList())
        if (!file.exists()) return saved
        saved.routes = file.readLines().mapNotNull { line ->
            val o = try {
                JSONObject(line)
            } catch (_: JSONException) {
                return@mapNotNull null
            }
            saved.nextId = maxOf(saved.nextId, o.optInt("next_id"), o.optInt("id") + 1)
            Route(o.optInt("id"), o.optString("task"), o.optString("steps")).takeIf { it.id > 0 && it.task.isNotEmpty() && it.steps.isNotEmpty() }
        }
        return saved
    }

    @Synchronized
    private fun update(change: (Saved) -> Unit) {
        try {
            val saved = read()
            change(saved)
            file.replaceWith((listOf(nextIdRow(saved.nextId)) + saved.routes.map { json(it) }).joinToString("") { "$it\n" }.toByteArray())
        } catch (_: IOException) { // a hint is never worth failing the user's task
        }
    }

    companion object {
        private const val MAX_TASK_CHARS = 80
        private const val MAX_STEPS_CHARS = 300

        private fun oneLine(text: String) = text.trim().replace(Regex("\\s+"), " ")
        private fun nextIdRow(id: Int) = JSONObject().put("next_id", id)
        private fun json(route: Route) = JSONObject().put("id", route.id).put("task", route.task).put("steps", route.steps)
        private fun size(o: JSONObject) = "$o\n".toByteArray().size

        /**
         * As many as fit: the most similar to the request first, then those that were useful last.
         * Similar = shares letter pairs that few other routes have. Works for Korean endings and languages without spaces.
         */
        fun <T> pick(routes: List<T>, request: String, maxBytes: Int, line: (T) -> String): List<T> {
            // shortcut: a route worded with entirely different letters is found only while it is among the latest ones;
            // compare meanings (embeddings) if people collect more than fits
            fun letters(text: String) = text.lowercase().filterNot { it.isWhitespace() }
            val wanted = letters(request).windowed(2).toSet()
            val shared = routes.reversed().associateWith { route -> letters(line(route)).let { text -> wanted.filter { it in text } } }
            val weight = shared.values.flatten().groupingBy { it }.eachCount().mapValues { ln(routes.size.toDouble() / it.value) }
            var room = maxBytes
            return shared.keys.sortedByDescending { route -> shared.getValue(route).sumOf { weight.getValue(it) } }.takeWhile {
                room -= line(it).toByteArray().size
                room >= 0
            }
        }
    }
}

/** A crash while writing leaves the old content in place. */
fun File.replaceWith(bytes: ByteArray) {
    val part = File(parentFile, "$name.part")
    part.writeBytes(bytes)
    Files.move(part.toPath(), toPath(), StandardCopyOption.REPLACE_EXISTING)
}
