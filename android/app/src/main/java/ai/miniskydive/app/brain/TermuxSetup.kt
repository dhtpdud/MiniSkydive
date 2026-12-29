package ai.miniskydive.app.brain

import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.security.SecureRandom
import java.util.Base64
import java.util.zip.GZIPOutputStream

/** What setup.sh says while it runs: `alive BYTES` each second, `size BYTES` of Claude Code, `open URL`, `scan URL QR`, and `end OK` or `end REASON`. */
class TermuxReports(private val key: String) : Closeable {
    private val server = ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"))
    val port get() = server.localPort

    /** Waits for the next one, null once this is closed. Any app may connect here, so one without the key is ignored. */
    fun next(): String? {
        while (true) {
            val said = try {
                server.accept().use {
                    it.soTimeout = 2_000
                    String(it.getInputStream().readUpTo(MAX), Charsets.UTF_8)
                }
            } catch (_: IOException) {
                if (server.isClosed) return null else continue
            }
            if (said.startsWith("$key ")) return said.removePrefix("$key ").trim()
        }
    }

    override fun close() = server.close()

    private fun InputStream.readUpTo(max: Int): ByteArray {
        val buffer = ByteArray(max)
        var size = 0
        while (size < max) size += read(buffer, size, max - size).also { if (it < 0) return buffer.copyOf(size) }
        return buffer
    }

    private companion object {
        const val MAX = 8192
    }
}

/** The command that sets up termux/bridge.py. It is typed into Termux, as this app may not run anything there. */
object TermuxSetup {
    private val KEY = Regex("[A-Za-z0-9_-]{20,}")

    /** `saved` if this made it, else a new one: a key from an imported file could carry shell commands. */
    fun key(saved: String): String =
        if (KEY.matches(saved)) saved
        else Base64.getUrlEncoder().withoutPadding().encodeToString(ByteArray(24).also(SecureRandom()::nextBytes))

    /** Closes the shell when it worked, unless it is the last one, without which Termux would end. The app has to see the result before. */
    private const val CLOSE = " && sleep 1 && [ $(pgrep -P \$PPID | wc -l) -gt 1 ] && exit 0"

    /** Starts the bridge again. With a space at the start, a line stays out of the shell's history. */
    const val START = " . ~/.miniskydive/start.sh$CLOSE"

    /** Whether something listens where the bridge should. */
    fun isUp(): Boolean = try {
        Socket().use { it.connect(InetSocketAddress("127.0.0.1", CLAUDE_CODE_PORT), 500) }
        true
    } catch (_: IOException) {
        false
    }

    /** Whether the bridge there takes `key`, as setup.sh checks it too. One from an earlier setup may have another. */
    fun takes(key: String): Boolean = try {
        (URL("http://127.0.0.1:$CLAUDE_CODE_PORT/").openConnection() as HttpURLConnection).run {
            setRequestProperty("x-api-key", key)
            connectTimeout = 500
            readTimeout = 2_000
            responseCode == 404
        }
    } catch (_: IOException) {
        false
    }

    /** One line, because a paste of several would be run piece by piece. `byPhone`: the user signs in there, not here. */
    fun command(key: String, port: Int, byPhone: Boolean, readFile: (String) -> String): String {
        val script = readFile("setup.sh").replace("@BRIDGE@", readFile("bridge.py")).replace("@TRANSPORT@", readFile("claude_code.py"))
            .replace("@LOGIN@", readFile("login.py")).replace("@PHONE@", if (byPhone) "1" else "")
            .replace("@KEY@", key).replace("@PORT@", "$port").replace("\r", "") // which a checkout on Windows adds
        val packed = ByteArrayOutputStream().also { out -> GZIPOutputStream(out).use { it.write(script.toByteArray()) } }.toByteArray()
        return " bash -c \"$(echo ${Base64.getEncoder().encodeToString(packed)} | base64 -d | gzip -d)\"$CLOSE"
    }
}
