package ai.miniskydive.app.brain

import ai.miniskydive.app.R
import android.content.Context
import android.content.SharedPreferences
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Log
import org.json.JSONObject
import java.security.KeyStore
import java.util.Base64
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/** Both functions raise an exception of any kind when they fail. */
interface SecretCipher {
    fun encrypt(plain: String): String
    fun decrypt(stored: String): String
}

/** AES-GCM with a key that never leaves the phone's Keystore. A backup restored on another phone cannot be read there. */
class KeystoreCipher : SecretCipher {
    override fun encrypt(plain: String): String {
        val cipher = Cipher.getInstance(TRANSFORMATION).apply { init(Cipher.ENCRYPT_MODE, key()) }
        return Base64.getEncoder().encodeToString(cipher.iv + cipher.doFinal(plain.toByteArray()))
    }

    override fun decrypt(stored: String): String {
        val bytes = Base64.getDecoder().decode(stored)
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.DECRYPT_MODE, key(), GCMParameterSpec(128, bytes, 0, IV_BYTES))
        return String(cipher.doFinal(bytes, IV_BYTES, bytes.size - IV_BYTES))
    }

    private fun key(): SecretKey {
        val store = KeyStore.getInstance(PROVIDER).apply { load(null) }
        (store.getKey(ALIAS, null) as? SecretKey)?.let { return it }
        val spec = KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256)
            .build()
        return KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, PROVIDER).run {
            init(spec)
            generateKey()
        }
    }

    private companion object {
        const val PROVIDER = "AndroidKeyStore"
        const val ALIAS = "miniskydive_keys"
        const val TRANSFORMATION = "AES/GCM/NoPadding"
        const val IV_BYTES = 12
    }
}

class AppPreferences(
    private val prefs: SharedPreferences,
    private val cipher: SecretCipher,
    private val normalName: String = "Normal",
    private val deepName: String = "Deep",
) {
    constructor(context: Context) : this(
        context.applicationContext.getSharedPreferences(FILE, Context.MODE_PRIVATE),
        KeystoreCipher(),
        context.getString(R.string.agent_mode_normal),
        context.getString(R.string.agent_mode_deep),
    )

    fun named(s: AgentSettings) = s.named(normalName, deepName)

    fun load() = named(stored())

    private fun stored(): AgentSettings {
        val stored = prefs.getString(SETTINGS, null) ?: return if (prefs.contains("llm_base_url")) migrate() else AgentSettings()
        val base = AgentSettings(keys = readKeys().orEmpty())
        return try {
            SettingsFile.read(stored, base).first
        } catch (e: IllegalArgumentException) {
            Log.w(TAG, "Saved settings cannot be read", e)
            base
        }
    }

    /** False when the keys could not be encrypted. They are then not saved at all, never in plain text. */
    fun save(s: AgentSettings): Boolean {
        val edit = prefs.edit().putString(SETTINGS, SettingsFile.write(s, withKeys = false).toString())
        val saved = try {
            // Keys this phone cannot read stay until new ones are entered.
            if (s.keys.isNotEmpty() || readKeys() != null) edit.putString(SECRETS, cipher.encrypt(JSONObject(s.keys).toString()))
            LEGACY_FIELDS.forEach { edit.remove(it) }
            true
        } catch (e: Exception) {
            Log.w(TAG, "Keys were not saved: ${e.javaClass.simpleName}")
            false
        }
        edit.apply()
        saves++
        return saved
    }

    /** Null when there are keys that this phone cannot decrypt: they have to be entered again. */
    /**
     * The profile that Termux is being connected for, and whether to act with it then. It is still there when Android has ended the app
     * meanwhile, as Android 11 does once the user lets the app install others. After a while nobody expects that to go on.
     */
    var connecting: Pair<String, Boolean>?
        get() = prefs.getString(CONNECTING, null)?.split(' ', limit = 3)
            ?.takeIf { (since) -> System.currentTimeMillis() - since.toLong() in 0..CONNECTING_MS }?.let { (_, use, id) -> id to use.toBoolean() }
        set(value) = prefs.edit().putString(CONNECTING, value?.let { (id, use) -> "${System.currentTimeMillis()} $use $id" }).apply()

    private fun readKeys(): Map<String, String>? {
        val stored = prefs.getString(SECRETS, null) ?: return emptyMap()
        return try {
            val o = JSONObject(cipher.decrypt(stored))
            o.keys().asSequence().associateWith { o.getString(it) }
        } catch (e: Exception) {
            Log.w(TAG, "This phone cannot read the saved keys: ${e.javaClass.simpleName}")
            null
        }
    }

    /** Versions up to 0.2.1 saved one model, and its key in plain text. */
    private fun migrate(): AgentSettings {
        fun old(key: String, default: String) = sanitizeAsciiField(prefs.getString(key, null) ?: default)
        val url = old("llm_base_url", PRESETS[0].url)
        val profile = LlmProfile(name = SettingsFile.defaultName(url), url = url, model = old("llm_model", "gpt-4o"))
        val defaults = AgentSettings()
        val settings = defaults.copy(
            profiles = listOf(profile),
            asrMode = old("asr_mode", defaults.asrMode),
            asrEndpoint = old("asr_endpoint", defaults.asrEndpoint),
            asrModel = old("asr_model", defaults.asrModel),
        ).withKey(profile, old("llm_api_key", "")).withAsrKey(old("asr_api_key", ""))
        try {
            // Only when this worked is the plain text removed.
            val secrets = cipher.encrypt(JSONObject(settings.keys).toString())
            val edit = prefs.edit().putString(SECRETS, secrets)
                .putString(SETTINGS, SettingsFile.write(settings, withKeys = false).toString())
            LEGACY_FIELDS.forEach { edit.remove(it) }
            edit.apply()
        } catch (e: Exception) {
            Log.w(TAG, "Old settings stay as they are: ${e.javaClass.simpleName}")
        }
        return settings
    }

    companion object {
        /** So many times they have been saved, by the user or the AI. */
        var saves = 0
            private set
        private const val TAG = "AppPreferences"
        private const val FILE = "miniskydive_prefs"
        private const val SETTINGS = "settings"
        private const val CONNECTING = "connecting"
        private const val CONNECTING_MS = 600_000L
        private const val SECRETS = "secrets"
        private val LEGACY_FIELDS = listOf(
            "llm_base_url", "llm_model", "llm_api_key", "asr_mode", "asr_endpoint", "asr_model", "asr_api_key",
            "early_action_on_partial", "max_steps",
        )
        private val UNICODE_DASHES = Regex("[\\u2010-\\u2015\\u2212\\uFE58\\uFE63\\uFF0D]")
        private val NON_VISIBLE_ASCII = Regex("[^\\x21-\\x7E]+")

        /** One setting of a word, for a moment when nothing else can be read yet. */
        fun option(context: Context, key: String): String = try {
            val stored = context.getSharedPreferences(FILE, Context.MODE_PRIVATE).getString(SETTINGS, null)
            stored?.let { JSONObject(it).optJSONObject("settings")?.optString(key) }.orEmpty().ifEmpty { "auto" }
        } catch (_: org.json.JSONException) {
            "auto"
        }

        /** Convert Chinese/mobile IME smart dashes (`–`, `—`, `－`) to ASCII `-` and strip non-ASCII/invisible chars. */
        fun sanitizeAsciiField(raw: String): String =
            raw.replace(UNICODE_DASHES, "-")
                .replace('：', ':')
                .replace('／', '/')
                .replace(NON_VISIBLE_ASCII, "")
    }
}
