package ai.miniskydive.app.brain

import android.content.res.AssetManager
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.util.Locale

/** `lead` = how many of the samples come before the speech itself. `ageS` = how many seconds ago the speech began. */
class Utterance(val samples: FloatArray, val lead: Int, val ageS: Double)

/**
 * "ko" if the phone's language or region is Korean, else "" (detect).
 *
 * Detection is as accurate as a fixed language for English, Japanese and Chinese, but mishears short Korean;
 * fixing "ko" for everyone would garble short English and Japanese instead.
 */
fun speechLanguage(locale: Locale = Locale.getDefault()): String = if (locale.language == "ko" || locale.country == "KR") "ko" else ""

/**
 * Remembers the last seconds of sound. Speech is noticed late, and without what came right before it a soft first
 * consonant (the "h" of "hey") would be lost. Positions count the samples since [reset], as the detector does.
 */
class PreRoll(private val extra: Int = 4800, size: Int = 12 * 16000) {
    private val ring = FloatArray(size)
    private var previousEnd = 0L
    var fed = 0L
        private set

    fun reset() {
        fed = 0L
        previousEnd = 0L
    }

    fun feed(samples: FloatArray) {
        for (s in samples) ring[(fed++ % ring.size).toInt()] = s
    }

    /** All since `start`, and right before it as in [before]. Also how many of them come before it. */
    fun since(start: Long): Pair<FloatArray, Int> {
        val from = maxOf(start - extra, previousEnd, fed - ring.size, 0L)
        return FloatArray((fed - from).toInt()) { at(from + it) } to (start - from).toInt().coerceAtLeast(0)
    }

    private fun at(position: Long) = ring[(position % ring.size).toInt()]

    /** The sound right before `speech`, but nothing that belongs to the speech before it. */
    fun before(start: Long, speech: FloatArray): FloatArray {
        val oldest = maxOf(fed - ring.size, 0L)
        val from = maxOf(start - extra, previousEnd, oldest)
        previousEnd = start + speech.size
        // If the detector ever counts differently, no lead-in is better than a wrong one.
        val known = start in oldest until fed && (0 until minOf(64L, speech.size.toLong(), fed - start)).all { at(start + it) == speech[it.toInt()] }
        return if (known && from < start) FloatArray((start - from).toInt()) { at(from + it) } else FloatArray(0)
    }
}

/**
 * Bundled zero-download offline speech detector & recognizer backed by pre-packaged APK assets:
 * - `models/silero_vad.onnx`
 * - `models/sensevoice/model.int8.onnx` + `models/sensevoice/tokens.txt`
 */
class LocalSpeechEngine(private val assets: AssetManager) {

    @Volatile
    private var vadInstance: Vad? = null

    @Volatile
    private var recognizerInstance: OfflineRecognizer? = null

    private companion object {
        /** Speech is only taken for some after `minSpeechDuration`. */
        const val NOTICED_AFTER = 2880L + 512L
    }

    private val initLock = Any()
    private val vadLock = Any()
    private val asrLock = Any()
    private val preRoll = PreRoll()
    private var speechFrom = -1L // where the speech that still goes on began, -1 = there is none

    fun ensureInitialized() {
        if (vadInstance != null && recognizerInstance != null) return
        synchronized(initLock) {
            if (vadInstance == null) {
                val silero = SileroVadModelConfig().apply {
                    model = "models/silero_vad.onnx"
                    threshold = 0.58f
                    minSilenceDuration = 0.40f
                    minSpeechDuration = 0.18f
                    maxSpeechDuration = 8.0f
                    windowSize = 512
                }
                val vadCfg = VadModelConfig().apply {
                    sileroVadModelConfig = silero
                    sampleRate = 16000
                    numThreads = 1
                    provider = "cpu"
                    debug = false
                }
                synchronized(vadLock) {
                    vadInstance = Vad(assets, vadCfg)
                }
            }
            if (recognizerInstance == null) {
                val sv = OfflineSenseVoiceModelConfig().apply {
                    model = "models/sensevoice/model.int8.onnx"
                    language = speechLanguage()
                    useInverseTextNormalization = true
                }
                val modelCfg = OfflineModelConfig().apply {
                    senseVoice = sv
                    tokens = "models/sensevoice/tokens.txt"
                    numThreads = 3
                    provider = "cpu"
                    debug = false
                }
                val recCfg = OfflineRecognizerConfig().apply {
                    modelConfig = modelCfg
                }
                synchronized(asrLock) {
                    recognizerInstance = OfflineRecognizer(assets, recCfg)
                }
            }
        }
    }

    fun resetVad() {
        synchronized(vadLock) {
            vadInstance?.reset()
            vadInstance?.clear()
            preRoll.reset()
            speechFrom = -1L
        }
    }

    /**
     * Feed a 512-sample 16 kHz mono float window (`-1f..1f`) into local Silero VAD.
     * Returns `(inSpeech, completedUtterances)`.
     */
    fun feedWindow(samples512: FloatArray): Pair<Boolean, List<Utterance>> {
        ensureInitialized()
        synchronized(vadLock) {
            val vad = vadInstance ?: return (false to emptyList())
            preRoll.feed(samples512)
            vad.acceptWaveform(samples512)
            val speaking = vad.isSpeechDetected()
            if (!speaking || !vad.empty()) speechFrom = -1L
            if (speaking && speechFrom < 0) speechFrom = maxOf(preRoll.fed - NOTICED_AFTER, 0L)
            if (vad.empty()) return (speaking to emptyList())
            val done = mutableListOf<Utterance>()
            while (!vad.empty()) {
                val seg = vad.front()
                vad.pop()
                if (seg.samples.size >= 1600) {
                    val start = seg.start.toLong()
                    val lead = preRoll.before(start, seg.samples)
                    done.add(Utterance(lead + seg.samples, lead.size, (preRoll.fed - start).coerceAtLeast(0L) / 16000.0))
                }
            }
            return (speaking to done)
        }
    }

    /** The speech that still goes on, so far. */
    fun unfinished(): Utterance? = synchronized(vadLock) {
        if (speechFrom < 0) return null
        val (samples, lead) = preRoll.since(speechFrom)
        Utterance(samples, lead, (preRoll.fed - speechFrom) / 16000.0)
    }

    fun decodeFloatSamples(samples: FloatArray, sampleRate: Int = 16000): String {
        if (samples.size < 1600) return ""
        ensureInitialized()
        synchronized(asrLock) {
            val rec = recognizerInstance ?: return ""
            val stream = rec.createStream()
            return try {
                stream.acceptWaveform(samples, sampleRate)
                rec.decode(stream)
                rec.getResult(stream).text.trim()
            } finally {
                stream.release()
            }
        }
    }

    fun close() {
        synchronized(vadLock) {
            try {
                vadInstance?.release()
            } catch (_: Exception) {
            }
            vadInstance = null
        }
        synchronized(asrLock) {
            try {
                recognizerInstance?.release()
            } catch (_: Exception) {
            }
            recognizerInstance = null
        }
    }
}
