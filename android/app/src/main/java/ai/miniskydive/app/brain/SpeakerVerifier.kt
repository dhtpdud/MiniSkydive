package ai.miniskydive.app.brain

import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractor
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlin.math.sqrt

/** Checks that an utterance was spoken by the enrolled user. Only an averaged voice vector is stored, on this phone. */
class SpeakerVerifier(private val dir: File) {
    private val profile = File(dir, "voice_profile")
    private var extractor: SpeakerEmbeddingExtractor? = null

    val enrolled get() = profile.exists()

    /** Loads the model, downloading it (about 27 MB) on first use. */
    @Synchronized
    fun prepare() {
        if (extractor != null) return
        val model = File(dir, MODEL)
        if (!model.exists()) download(model)
        extractor = SpeakerEmbeddingExtractor(null, SpeakerEmbeddingExtractorConfig(model.path, 2, false, "cpu"))
    }

    /** Null = too short to tell. */
    @Synchronized
    private fun embed(samples: FloatArray): FloatArray? {
        prepare()
        val extractor = extractor ?: return null
        val stream = extractor.createStream()
        try {
            stream.acceptWaveform(samples, 16000)
            stream.inputFinished()
            return if (extractor.isReady(stream)) unit(extractor.compute(stream)) else null
        } finally {
            stream.release()
        }
    }

    fun isMyVoice(samples: FloatArray): Boolean {
        if (!enrolled) return true
        val voice = embed(samples) ?: return false
        val bytes = ByteBuffer.wrap(profile.readBytes())
        val mine = FloatArray(bytes.remaining() / 4) { bytes.getFloat() }
        return mine.size == voice.size && dot(voice, mine) >= THRESHOLD
    }

    /** False = nothing stored, because they do not sound like one person. */
    fun enroll(samples: List<FloatArray>): Boolean {
        val voice = averageVoice(samples.map { embed(it) ?: return false }) ?: return false
        profile.replaceWith(ByteBuffer.allocate(voice.size * 4).apply { voice.forEach { putFloat(it) } }.array())
        return true
    }

    fun delete() {
        profile.delete()
    }

    @Synchronized
    fun close() {
        extractor?.release()
        extractor = null
    }

    private fun download(target: File) {
        val part = File(dir, "$MODEL.part")
        var failure: IOException? = null
        for (url in MIRRORS) {
            try {
                OkHttpClient().newCall(Request.Builder().url(url).build()).execute().use { resp ->
                    val body = resp.body
                    if (!resp.isSuccessful || body == null) throw IOException("HTTP ${resp.code}")
                    part.outputStream().use { body.byteStream().copyTo(it) }
                }
                Files.move(part.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
                return
            } catch (e: IOException) {
                failure = e
                part.delete()
            }
        }
        throw failure ?: IOException("No download address")
    }

    companion object {
        private const val THRESHOLD = 0.5f
        private const val MODEL = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
        private val MIRRORS = listOf(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/$MODEL",
            "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/$MODEL",
        )

        private fun dot(a: FloatArray, b: FloatArray): Float = a.indices.sumOf { (a[it] * b[it]).toDouble() }.toFloat()

        private fun unit(v: FloatArray): FloatArray {
            val length = sqrt(dot(v, v)).coerceAtLeast(1e-9f)
            return FloatArray(v.size) { v[it] / length }
        }

        /** Null when one of the vectors (each of length 1) is too far from the others to be the same person. */
        fun averageVoice(voices: List<FloatArray>): FloatArray? {
            if (voices.isEmpty()) return null
            val mean = unit(FloatArray(voices[0].size) { i -> voices.map { it[i] }.average().toFloat() })
            return mean.takeIf { voices.all { dot(it, mean) >= THRESHOLD } }
        }
    }
}
