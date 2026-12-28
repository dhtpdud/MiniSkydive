package ai.miniskydive.app.service

import ai.miniskydive.app.R
import ai.miniskydive.app.brain.AgentSettings
import ai.miniskydive.app.brain.LlmTransport
import ai.miniskydive.app.brain.LocalSpeechEngine
import ai.miniskydive.app.brain.SpeakerVerifier
import ai.miniskydive.app.brain.Utterance
import ai.miniskydive.app.brain.speechLanguage
import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import android.os.PowerManager
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread
import kotlin.math.log10
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeout

class VoiceInputController(
    private val context: Context,
    private val settingsProvider: () -> AgentSettings,
    private val transport: LlmTransport,
    /** Times are in seconds, by [System.nanoTime]. */
    private val onTranscript: (text: String, startedAt: Double, endedAt: Double) -> Unit,
    /** The same for speech that still goes on. False = no more of it is wanted before its end. */
    private val onPartial: suspend (text: String, startedAt: Double) -> Boolean,
    private val onNotice: (text: String, ms: Long) -> Unit,
) {
    /** One piece of speech that still goes on. */
    private class Hearing {
        var job: Job? = null

        @Volatile
        var over = false // it has ended, or no more of it is wanted
    }

    private val appContext = context.applicationContext
    private val powerManager = appContext.getSystemService(Context.POWER_SERVICE) as PowerManager
    private val audioManager = appContext.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val localSpeech = LocalSpeechEngine(appContext.assets)
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val listeningEnabled = AtomicBoolean(false)
    private var sessionJob: Job? = null
    private var captureJob: Job? = null
    private val speaker = SpeakerVerifier(appContext.noBackupFilesDir) // the voice stays on this phone
    private var enrollJob: Job? = null

    /** Where utterances go while the user enrolls their voice. */
    @Volatile
    private var enrollment: Channel<FloatArray>? = null

    @Volatile
    private var speaking = false
    private val decoding = AtomicInteger(0)

    /** Someone is speaking, or what they said is still being recognized. */
    val isBusy get() = speaking || decoding.get() > 0

    private fun onStatusError(text: String) = onNotice(text, 6000L)

    fun isListening(): Boolean = listeningEnabled.get() && captureJob?.isActive == true

    fun prewarmAsync() {
        scope.launch {
            try {
                localSpeech.ensureInitialized()
            } catch (e: Throwable) {
                onStatusError(context.getString(R.string.voice_model_load_failed, e.message ?: "unknown"))
            }
        }
    }

    @SuppressLint("MissingPermission")
    fun start() {
        if (isListening()) return
        listeningEnabled.set(true)
        sessionJob?.cancel()
        val activeSession = SupervisorJob(scope.coroutineContext[Job])
        sessionJob = activeSession
        val sessionScope = CoroutineScope(activeSession + Dispatchers.IO)
        captureJob = sessionScope.launch {
            try {
                localSpeech.ensureInitialized()
                localSpeech.resetVad()
            } catch (e: Throwable) {
                onStatusError(context.getString(R.string.voice_engine_init_failed, e.message ?: "unknown"))
                return@launch
            }

            val sampleRate = 16000
            val minBuf = AudioRecord.getMinBufferSize(
                sampleRate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            )
            if (minBuf <= 0) {
                onStatusError(context.getString(R.string.voice_mic_init_failed))
                return@launch
            }
            val shortWin = ShortArray(512)
            val floatWin = FloatArray(512)
            var reopenBackoffMs = 350L

            // Outer recovery loop: automatically re-acquires AudioRecord if a video/media app
            // preempts or silences the background microphone stream on Android 10+.
            while (isActive && listeningEnabled.get()) {
                val recorder = try {
                    AudioRecord.Builder()
                        // For calls, the phone itself takes out what its speaker plays.
                        .setAudioSource(if (settingsProvider().ignoreSpeaker) MediaRecorder.AudioSource.VOICE_COMMUNICATION else MediaRecorder.AudioSource.VOICE_RECOGNITION)
                        .setPrivacySensitive(false) // or no other app could record meanwhile
                        .setAudioFormat(
                            AudioFormat.Builder().setSampleRate(sampleRate).setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                                .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build()
                        )
                        .setBufferSizeInBytes((minBuf * 2).coerceAtLeast(sampleRate * 2))
                        .build()
                } catch (e: Exception) {
                    onStatusError(context.getString(R.string.voice_mic_open_failed, e.message))
                    delay(reopenBackoffMs)
                    reopenBackoffMs = (reopenBackoffMs * 2).coerceAtMost(2500L)
                    continue
                }

                if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                    recorder.release()
                    delay(reopenBackoffMs)
                    reopenBackoffMs = (reopenBackoffMs * 2).coerceAtMost(2500L)
                    continue
                }

                // Attach hardware Acoustic Echo Cancellation (AEC) & Noise Suppression (NS)
                // without switching AudioManager mode so loudspeaker video playback stays normal.
                var aec: AcousticEchoCanceler? = null
                var ns: NoiseSuppressor? = null
                try {
                    if (AcousticEchoCanceler.isAvailable()) {
                        aec = AcousticEchoCanceler.create(recorder.audioSessionId)?.apply { enabled = true }
                    }
                } catch (_: Exception) {
                }
                try {
                    if (NoiseSuppressor.isAvailable()) {
                        ns = NoiseSuppressor.create(recorder.audioSessionId)?.apply { enabled = true }
                    }
                } catch (_: Exception) {
                }

                var consecutiveReadErrors = 0
                var consecutiveZeroWindows = 0
                var needReopen = false
                var hearing = Hearing()

                try {
                    recorder.startRecording()
                    reopenBackoffMs = 350L
                    localSpeech.resetVad()

                    while (isActive && listeningEnabled.get()) {
                        var offset = 0
                        var readFailed = false
                        while (offset < 512 && isActive) {
                            val n = recorder.read(shortWin, offset, 512 - offset)
                            if (n <= 0) {
                                readFailed = true
                                break
                            }
                            offset += n
                        }
                        if (readFailed || offset < 512) {
                            consecutiveReadErrors++
                            if (consecutiveReadErrors >= 12) {
                                needReopen = true
                                break
                            }
                            delay(40L)
                            continue
                        }
                        consecutiveReadErrors = 0

                        // Never process ambient audio or trigger screen actions while the phone screen is off/locked
                        if (!powerManager.isInteractive) {
                            if (speaking) {
                                speaking = false
                                localSpeech.resetVad()
                            }
                            continue
                        }

                        var sumSq = 0.0
                        for (i in 0 until 512) {
                            val f = shortWin[i] / 32768.0f
                            floatWin[i] = f
                            sumSq += (f * f).toDouble()
                        }

                        // Detect Android OS privacy silencing (e.g. after video/call app preempts mic):
                        // 120 consecutive all-zero windows (~3.8s) while interactive -> re-open AudioRecord.
                        if (sumSq == 0.0) {
                            consecutiveZeroWindows++
                            if (consecutiveZeroWindows >= 120) {
                                needReopen = true
                                break
                            }
                            continue
                        }
                        consecutiveZeroWindows = 0

                        // During video playback, require closer/louder user speech
                        val segmentThreshold = if (audioManager.isMusicActive) -38.0 else -44.0

                        val (inSpeech, completed) = localSpeech.feedWindow(floatWin)
                        speaking = inSpeech
                        if (!inSpeech || completed.isNotEmpty()) {
                            hearing.over = true
                            hearing = Hearing()
                        } else if (hearing.job?.isActive != true && !hearing.over && rmsDbfsFromMeanSq(sumSq / 512) >= segmentThreshold) {
                            // Only while it is loud: once it may have ended, the whole of it must not have to wait for this.
                            val current = hearing
                            localSpeech.unfinished()?.takeIf { it.ageS >= PARTIAL_FROM_S && segmentRmsDbfs(it.samples, from = it.lead) >= segmentThreshold }
                                ?.let { soFar -> current.job = sessionScope.launch { understandSoFar(soFar, current, sampleRate) } }
                        }
                        for (utterance in completed) {
                            if (listeningEnabled.get() && segmentRmsDbfs(utterance.samples, from = utterance.lead) >= segmentThreshold) {
                                dispatchSegment(sessionScope, utterance, sampleRate)
                            }
                        }
                    }
                } catch (_: Exception) {
                    needReopen = true
                } finally {
                    speaking = false
                    try {
                        aec?.release()
                    } catch (_: Exception) {
                    }
                    try {
                        ns?.release()
                    } catch (_: Exception) {
                    }
                    try {
                        recorder.stop()
                    } catch (_: Exception) {
                    }
                    recorder.release()
                }

                if (needReopen && isActive && listeningEnabled.get()) {
                    delay(reopenBackoffMs)
                    reopenBackoffMs = (reopenBackoffMs * 2).coerceAtMost(2000L)
                }
            }
        }
    }

    private suspend fun understandSoFar(utterance: Utterance, hearing: Hearing, sampleRate: Int) {
        val now = System.nanoTime() / 1e9
        if (enrollment != null || settingsProvider().asrMode == "remote") return // each would cost a request there
        try {
            if (speaker.isMyVoice(utterance.samples)) {
                val text = localSpeech.decodeFloatSamples(utterance.samples, sampleRate)
                if (text.isNotBlank() && !hearing.over && listeningEnabled.get() && !onPartial(text.trim(), now - utterance.ageS)) hearing.over = true
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) { // all of it comes soon
            Log.w("VoiceInput", "Partial speech: ${e.javaClass.simpleName}: ${e.message}")
        }
        delay(PARTIAL_PAUSE_MS)
    }

    private fun dispatchSegment(targetScope: CoroutineScope, utterance: Utterance, sampleRate: Int) {
        enrollment?.let {
            it.trySend(utterance.samples)
            return
        }
        val samples = utterance.samples
        val endedAt = System.nanoTime() / 1e9
        decoding.incrementAndGet()
        targetScope.launch {
            val cfg = settingsProvider()
            try {
                if (!speaker.isMyVoice(samples)) return@launch
                val text = if (cfg.asrMode == "remote" && cfg.asrEndpoint.isNotBlank()) {
                    val pcm = floatsToPcm16Le(samples)
                    transport.transcribeWav(cfg, pcm, sampleRate, speechLanguage())
                } else {
                    localSpeech.decodeFloatSamples(samples, sampleRate)
                }
                if (!listeningEnabled.get() || !isActive) return@launch
                if (text.isNotBlank()) onTranscript(text.trim(), endedAt - utterance.ageS, endedAt)
            } catch (e: Exception) {
                if (listeningEnabled.get() && isActive) {
                    onStatusError(context.getString(R.string.voice_asr_error, (e.message ?: "unknown").take(90)))
                }
            }
        }.invokeOnCompletion { decoding.decrementAndGet() }
    }

    /** Stores the user's voice from their next utterances. The microphone has to be on. */
    fun enrollVoice(wakeWord: String) {
        enrollJob?.cancel()
        enrollJob = scope.launch {
            var result = R.string.enroll_failed
            val heard = Channel<FloatArray>(Channel.UNLIMITED)
            try {
                onNotice(context.getString(R.string.enroll_preparing), ENROLL_MS)
                speaker.prepare()
                enrollment = heard
                val samples = mutableListOf<FloatArray>()
                withTimeout(ENROLL_MS) {
                    while (samples.size < ENROLL_COUNT) {
                        onNotice(context.getString(R.string.enroll_listening, samples.size + 1, ENROLL_COUNT, wakeWord), ENROLL_MS)
                        samples += heard.receive().takeIf { it.size >= ENROLL_MIN_SAMPLES } ?: continue
                    }
                }
                result = if (speaker.enroll(samples)) R.string.enroll_saved else R.string.enroll_mismatch
            } catch (e: Exception) { // also when the time is up, or the user stopped the microphone
                Log.w("VoiceInput", "Enrollment failed: ${e.javaClass.simpleName}: ${e.message}")
            } finally {
                if (enrollment === heard) enrollment = null
                onStatusError(context.getString(result))
            }
        }
    }

    fun stop() {
        listeningEnabled.set(false)
        captureJob?.cancel()
        captureJob = null
        sessionJob?.cancel()
        sessionJob = null
        enrollJob?.cancel()
        enrollJob = null
    }

    fun release() {
        stop()
        scope.cancel()
        localSpeech.close()
        thread { speaker.close() } // it may have to wait for a download
    }

    companion object {
        /** Less is hardly ever the name of an app and what to do with it. */
        private const val PARTIAL_FROM_S = 0.7
        private const val PARTIAL_PAUSE_MS = 250L
        private const val ENROLL_COUNT = 5
        private const val ENROLL_MS = 60_000L

        /** 1.2 s, about half of it speech: anything shorter says little about a voice. */
        private const val ENROLL_MIN_SAMPLES = 19_200

        fun rmsDbfsFromMeanSq(meanSq: Double): Double {
            if (meanSq <= 1e-12) return -120.0
            return 20.0 * log10(sqrt(meanSq))
        }

        fun segmentRmsDbfs(samples: FloatArray, from: Int = 0): Double {
            if (samples.size <= from) return -120.0
            var sumSq = 0.0
            for (i in from until samples.size) {
                sumSq += (samples[i] * samples[i]).toDouble()
            }
            return rmsDbfsFromMeanSq(sumSq / (samples.size - from))
        }

        fun floatsToPcm16Le(samples: FloatArray): ByteArray {
            val buf = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
            for (f in samples) {
                val s = (f.coerceIn(-1f, 1f) * 32767f).roundToInt().coerceIn(-32768, 32767).toShort()
                buf.putShort(s)
            }
            return buf.array()
        }
    }
}
