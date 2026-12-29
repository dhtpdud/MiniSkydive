package ai.miniskydive.app.brain

import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONException
import org.json.JSONObject

/** Termux as F-Droid builds and signs it. The one on GitHub is smaller, but signed with a key that everybody has. */
object TermuxApk {
    /** SHA-256 of the certificates, as Termux itself lists them in TermuxConstants. */
    const val FDROID = "228fb2cfe90831c1499ec3ccaf61e96e8e1ce70766b9474672ce427334d41c42"
    const val GOOGLE_PLAY = "738f0a30a04d3c8a1be304af18d0779bcf3ea88fb60808f657a3521861c2ebf9"

    private const val KNOWN_VERSION = 1002 // 0.118.3, should F-Droid not tell
    private val REPOS = listOf("https://f-droid.org/repo", "https://mirror.fcix.net/fdroid/repo")

    /** The newest stable one. What an earlier call left unfinished goes on. The caller has to check the signature. */
    fun download(dir: File, http: OkHttpClient = OkHttpClient(), progress: (percent: Int) -> Unit): File {
        val version = newest(http)
        val apk = File(dir, "termux-$version.apk")
        if (apk.exists()) return apk
        val part = File(dir, "termux-$version.part")
        var failure: IOException? = null
        for (repo in REPOS + REPOS) {
            try {
                fetch(http, "$repo/com.termux_$version.apk", part, progress)
                if (!part.renameTo(apk)) throw IOException("Cannot write to $dir")
                return apk
            } catch (e: IOException) {
                failure = e
            }
        }
        throw failure ?: IOException("No download address")
    }

    private fun newest(http: OkHttpClient): Int = try {
        http.newCall(Request.Builder().url("https://f-droid.org/api/v1/packages/com.termux").build()).execute().use {
            JSONObject(it.body?.string().orEmpty()).getInt("suggestedVersionCode")
        }
    } catch (_: IOException) {
        KNOWN_VERSION
    } catch (_: JSONException) {
        KNOWN_VERSION
    }

    private fun fetch(http: OkHttpClient, url: String, part: File, progress: (Int) -> Unit) {
        val have = part.length()
        http.newCall(Request.Builder().url(url).header("Range", "bytes=$have-").build()).execute().use { resp ->
            if (resp.code == 416) part.delete() // whatever is there, it is no beginning of this file
            val body = resp.body
            if (!resp.isSuccessful || body == null) throw IOException("HTTP ${resp.code}")
            val goesOn = resp.code == 206
            var size = if (goesOn) have else 0L
            val total = size + body.contentLength()
            FileOutputStream(part, goesOn).use { out ->
                val buffer = ByteArray(1 shl 16)
                val input = body.byteStream()
                while (true) {
                    val n = input.read(buffer)
                    if (n < 0) break
                    out.write(buffer, 0, n)
                    size += n
                    progress((size * 100 / total.coerceAtLeast(size)).toInt())
                }
            }
        }
    }
}
