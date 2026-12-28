package ai.miniskydive.app.ui

import ai.miniskydive.app.R
import ai.miniskydive.app.brain.AgentProfile
import ai.miniskydive.app.brain.AgentSettings
import ai.miniskydive.app.brain.AgentTeam
import ai.miniskydive.app.brain.AppPreferences
import ai.miniskydive.app.brain.ClaudeCodeClosed
import ai.miniskydive.app.brain.EFFORTS
import ai.miniskydive.app.brain.LANGUAGES
import ai.miniskydive.app.brain.LlmProfile
import ai.miniskydive.app.brain.OpenAICompatibleClient
import ai.miniskydive.app.brain.PRESETS
import ai.miniskydive.app.brain.Preset
import ai.miniskydive.app.brain.SettingsFile
import ai.miniskydive.app.brain.SkydiveMobileBrain
import ai.miniskydive.app.brain.SpeakerVerifier
import ai.miniskydive.app.brain.TaskItem
import ai.miniskydive.app.brain.TermuxSetup
import ai.miniskydive.app.brain.isClaudeCode
import ai.miniskydive.app.brain.urlOrigin
import ai.miniskydive.app.service.FloatingCompanionService
import ai.miniskydive.app.service.MiniSkydiveAccessibilityService
import ai.miniskydive.app.service.MiniSkydiveAccessibilityService.Companion.TERMUX
import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.os.PersistableBundle
import android.text.InputType
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.ActivityResultLauncher
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import java.io.IOException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONException

/** The cards with the settings. Everything changes only `draft` until the user saves. Create it in `onCreate`. */
class SettingsForm(
    private val ui: MainActivity,
    private val scope: CoroutineScope,
    private val prefs: AppPreferences,
    private val onSaved: () -> Unit,
    private val onStart: () -> Unit,
    private val onAgain: (request: String) -> Unit,
    private val onEnroll: () -> Unit,
) {
    private var saves = AppPreferences.saves
    private var draft = prefs.load()
    private val shown = draft.language to draft.theme // what this screen was built with
    private var editedId = draft.actingProfile.id
    private val edited get() = draft.profiles.firstOrNull { it.id == editedId } ?: draft.actingProfile
    private var editedAgentId = draft.agent.id
    private val editedAgent get() = draft.agents.firstOrNull { it.id == editedAgentId } ?: draft.agent

    private val showers = mutableListOf<() -> Unit>()
    private val readers = mutableListOf<() -> Unit>()
    private val client = OpenAICompatibleClient()
    private val speaker = SpeakerVerifier(ui.noBackupFilesDir)
    private lateinit var status: TextView
    private var connectLater: Boolean? = null // `use` of a connection to Termux that something was missing for

    private var exportWithKeys = false
    private val exportTo = ui.registerForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { it?.let(::export) }
    private val importFrom = ui.registerForActivityResult(ActivityResultContracts.OpenDocument()) { it?.let(::import) }

    fun addTo(root: LinearLayout) {
        listOf(defaultAgentCard(), tasksCard(), agentCard(), helperCard(), profileCard(), speechCard(), lookCard(), captureCard(), behaviorCard(), memoryCard(), fileCard()).forEach { root.addView(it, ui.cardParams()) }
        show()
    }

    /** What is on the screen, saved. False when something is missing; the user has then been told. */
    fun save(): Boolean {
        read()
        draft.unfinished?.let { p ->
            change { editedId = p.id }
            toast(ui.getString(if (urlOrigin(p.url).isEmpty()) R.string.need_url else R.string.need_model, p.name))
            return false
        }
        if (draft.wakeEnabled && draft.wakeWords.isEmpty()) {
            toast(ui.getString(R.string.need_wake_word))
            return false
        }
        store()
        return true
    }

    private fun store() {
        if (!prefs.save(draft)) toast(ui.getString(R.string.keys_not_saved))
        saves = AppPreferences.saves
        show()
        onSaved()
        if (shown != draft.language to draft.theme) ui.recreate()
    }

    fun show() = showers.forEach { it() }

    fun resume() {
        if (saves != AppPreferences.saves) return ui.recreate() // the AI has changed them, and saving this draft would undo it
        val said = status.text // while this was in the background, for example about Termux
        change {} // a voice may have been enrolled meanwhile, an agent made by the AI, or a task finished
        say(said)
        val use = connectLater ?: return
        if (MiniSkydiveAccessibilityService.activeInstance != null && ui.packageManager.getLaunchIntentForPackage(TERMUX) != null) connectTermux(use)
    }

    private fun read() = readers.forEach { it() }

    private fun change(action: () -> Unit) {
        read()
        action()
        show()
    }

    private fun edit(profile: LlmProfile) {
        // As shown: else "none" would turn into the least once such a model is chosen.
        val shown = if (profile.effort in draft.config(profile).efforts) profile else profile.copy(effort = "low")
        draft = draft.copy(profiles = draft.profiles.map { if (it.id == profile.id) shown else it })
    }

    private fun edit(agent: AgentProfile) {
        draft = draft.copy(agents = draft.agents.map { if (it.id == agent.id) agent else it })
    }

    private fun toast(text: String) = Toast.makeText(ui, text, Toast.LENGTH_LONG).show()

    // MARK: - Cards

    private fun profileCard() = ui.sectionCard(ui.getString(R.string.section_model)).apply {
        addView(choice(R.string.lbl_profile, { draft.profiles.map { it.name } }, { draft.profiles.indexOf(edited) }) { editedId = draft.profiles[it].id })
        val add = ui.actionChip(ui.getString(R.string.btn_add_profile)) { pickPreset(::addProfile) }
        val duplicate = ui.actionChip(ui.getString(R.string.btn_duplicate)) {
            change {
                val copy = edited.copy(id = LlmProfile(name = "", url = "", model = "").id, name = draft.freeName(edited.name))
                draft = draft.copy(profiles = draft.profiles + copy).withKey(copy, draft.keyOf(edited))
                editedId = copy.id
            }
        }
        val delete = ui.actionChip(ui.getString(R.string.btn_delete)) {
            change { draft = draft.without(edited).also { editedId = it.actingProfile.id } }
        }
        showers += { delete.visibility = if (draft.profiles.size > 1) View.VISIBLE else View.GONE }
        addView(rowOf(add, duplicate, delete))
        addView(text(R.string.lbl_profile_name, { "" }, { edited.name }) {
            edit(edited.copy(name = draft.freeName(it.trim().ifEmpty { SettingsFile.defaultName(edited.url) }, exceptId = edited.id)))
        })
        val names = PRESETS.map { it.label } + ui.getString(R.string.preset_custom)
        addView(choice(R.string.lbl_preset, { names }, { PRESETS.indexOfFirst { it.url == edited.url }.takeIf { it >= 0 } ?: PRESETS.size }) { i ->
            PRESETS.getOrNull(i)?.let { preset ->
                val named = names.any { edited.name.startsWith(it) } // not a name of the user's own
                val name = if (named) draft.freeName(preset.label, exceptId = edited.id) else edited.name
                edit(edited.copy(name = name, url = preset.url, model = preset.model, dialect = preset.dialect))
            }
        })
        addView(text(R.string.lbl_llm_url, { "https://api.example.com/v1" }, { edited.url }) { edit(edited.copy(url = AppPreferences.sanitizeAsciiField(it))) })
        addView(text(R.string.lbl_llm_model, { ui.getString(R.string.model_hint) }, { edited.model }) { edit(edited.copy(model = AppPreferences.sanitizeAsciiField(it))) })
        addView(key(R.string.lbl_llm_key, R.string.ph_key, { draft.keyOf(edited) }, { edited.url }, { edited.id }) { draft = draft.withKey(edited, it) }.also {
            showers += { it.visibility = if (isClaudeCode(edited.url)) View.GONE else View.VISIBLE }
        })
        addView(labeled(R.string.lbl_termux, ui.actionChip(ui.getString(R.string.btn_connect)) { connectTermux(use = true) }, ui.getString(R.string.desc_termux)).also {
            showers += { it.visibility = if (isClaudeCode(edited.url)) View.VISIBLE else View.GONE }
        })
        status = note { "" }
        val models = ui.actionChip(ui.getString(R.string.btn_models)) { probe(R.string.probing_models, ::pickModel) }
        val test = ui.actionChip(ui.getString(R.string.btn_test)) { probe(R.string.probing_test, ::test) }
        fun keyPage() = PRESETS.firstOrNull { it.keyUrl.isNotEmpty() && urlOrigin(it.url) == urlOrigin(edited.url) }?.keyUrl
        val getKey = ui.actionChip(ui.getString(R.string.btn_get_key)) {
            try {
                keyPage()?.let { ui.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(it))) }
            } catch (e: ActivityNotFoundException) { // no browser
                toast(e.message.orEmpty())
            }
        }
        showers += { getKey.visibility = if (keyPage() == null) View.GONE else View.VISIBLE }
        addView(rowOf(models, test, getKey))
        addView(status)
        val effortNames = listOf(R.string.effort_none, R.string.effort_low, R.string.effort_medium, R.string.effort_high, R.string.effort_xhigh, R.string.effort_max)
        fun ai() = draft.config(edited)
        fun effortName(effort: String) = ui.getString(if (effort == "none" && ai().canThinkLeast) R.string.effort_least else effortNames[EFFORTS.indexOf(effort)])
        addView(choice(R.string.lbl_effort, { ai().efforts.map(::effortName) }, { ai().run { efforts.indexOf(effort) }.coerceAtLeast(0) }) {
            edit(edited.copy(effort = ai().efforts[it]))
        })
        addView(switch(R.string.lbl_web_search, { edited.webSearch }) { edit(edited.copy(webSearch = it)) }.also {
            showers += { it.visibility = if (draft.config(edited).run { isClaude && !isClaudeCode }) View.VISIBLE else View.GONE }
        })
        addView(text(R.string.lbl_instructions, { ui.getString(R.string.ph_instructions) }, { edited.instructions }, lines = 4) { edit(edited.copy(instructions = it.trim())) })
    }

    private fun method(agent: AgentProfile) = ui.getString(if (agent.deep) R.string.method_deep else R.string.method_normal)

    private fun defaultAgentCard() = ui.sectionCard(ui.getString(R.string.section_default_agent)).apply {
        addView(choice(R.string.lbl_agent, { draft.agents.map { it.name } }, { draft.agents.indexOf(draft.agent) }, info = ui.getString(R.string.desc_default_agent)) {
            draft = draft.copy(agentId = draft.agents[it].id)
        })
        addView(note { "${method(draft.agent)} · ${setOf(draft.actingProfile, draft.planningProfile).joinToString(" + ") { it.name }}" })
    }

    /** What the user has asked for since the app was started. */
    private fun tasksCard() = ui.sectionCard(ui.getString(R.string.section_tasks)).apply {
        val tasks = SkydiveMobileBrain.recent
        val rows = LinearLayout(ui).apply { orientation = LinearLayout.VERTICAL }
        val clear = ui.actionChip(ui.getString(R.string.btn_clear_done)) { change { tasks.removeAll { it.state != TaskItem.State.ACTIVE } } }
        showers += {
            visibility = if (tasks.isEmpty()) View.GONE else View.VISIBLE
            clear.visibility = if (tasks.all { it.state == TaskItem.State.ACTIVE }) View.GONE else View.VISIBLE
            rows.removeAllViews()
            for (task in tasks) {
                val state = when (task.state) {
                    TaskItem.State.ACTIVE -> R.string.badge_active
                    TaskItem.State.DONE -> R.string.badge_done
                    TaskItem.State.STOPPED -> R.string.badge_stopped
                }
                val again = ui.actionChip(ui.getString(R.string.btn_rerun)) { onAgain(task.request) }
                rows.addView(labeled("${ui.getString(state)} · ${task.request}", again))
                if (task.answer.isNotEmpty()) rows.addView(small().apply { text = task.answer })
            }
        }
        addView(rows)
        addView(rowOf(clear))
    }

    /** None of this changes which one is used. */
    private fun agentCard() = ui.sectionCard(ui.getString(R.string.section_agents)).apply {
        fun shown(agent: AgentProfile) = if (agent == draft.agent) "${agent.name} ${ui.getString(R.string.mark_default)}" else agent.name
        fun append(agent: AgentProfile) {
            draft = draft.copy(agents = draft.agents + agent.copy(id = AgentProfile().id, name = draft.freeAgentName(agent.name)))
            editedAgentId = draft.agents.last().id
        }
        addView(choice(R.string.lbl_edited_agent, { draft.agents.map(::shown) }, { draft.agents.indexOf(editedAgent) }) { editedAgentId = draft.agents[it].id })
        val add = ui.actionChip(ui.getString(R.string.btn_add_agent)) {
            change { append(draft.agent.copy(name = ui.getString(R.string.agent_new), deep = false, useFor = "", instructions = "")) }
        }
        val duplicate = ui.actionChip(ui.getString(R.string.btn_duplicate)) { change { append(editedAgent) } }
        val delete = ui.actionChip(ui.getString(R.string.btn_delete)) {
            change {
                draft = draft.copy(agents = draft.agents - editedAgent)
                editedAgentId = draft.agent.id
            }
        }
        showers += { delete.visibility = if (draft.agents.size > 1) View.VISIBLE else View.GONE }
        addView(rowOf(add, duplicate, delete))
        val fromAi = LinearLayout(ui).apply { orientation = LinearLayout.VERTICAL }
        showers += {
            fromAi.removeAllViews()
            for (made in AgentTeam.made.values.toList()) if (draft.agents.none { it.name == made.name }) {
                val keep = ui.actionChip(ui.getString(R.string.btn_add_agent)) { change { append(made) } }
                fromAi.addView(labeled(ui.getString(R.string.lbl_made_agent, made.name), keep, made.useFor))
            }
        }
        addView(fromAi)
        addView(text(R.string.lbl_profile_name, { "" }, { editedAgent.name }) {
            edit(editedAgent.copy(name = draft.freeAgentName(it.trim().ifEmpty { method(editedAgent) }, exceptId = editedAgent.id)))
        })
        val methods = listOf(R.string.method_normal, R.string.method_deep).map(ui::getString)
        val explained = listOf(R.string.desc_agent_mode_normal, R.string.desc_agent_mode_deep).map(ui::getString)
        val about = methods.zip(explained).joinToString("\n\n") { (method, text) -> "$method: $text" }
        addView(choice(R.string.lbl_method, { methods }, { if (editedAgent.deep) 1 else 0 }, info = about) { edit(editedAgent.copy(deep = it == 1)) })
        addView(choice(R.string.lbl_acting, { draft.profiles.map { it.name } }, { draft.profiles.indexOf(draft.actingOf(editedAgent)) }) {
            val same = draft.planningOf(editedAgent) == draft.actingOf(editedAgent)
            edit(editedAgent.copy(actingId = draft.profiles[it].id, planningId = if (same) "" else editedAgent.planningId))
        })
        addView(group({ !editedAgent.deep }) {
            addView(choice(
                R.string.lbl_planning,
                { listOf(ui.getString(R.string.opt_same_as_acting)) + draft.profiles.map { it.name } },
                { if (draft.planningOf(editedAgent) == draft.actingOf(editedAgent)) 0 else draft.profiles.indexOf(draft.planningOf(editedAgent)) + 1 },
                info = ui.getString(R.string.desc_planning),
            ) { edit(editedAgent.copy(planningId = if (it == 0) "" else draft.profiles[it - 1].id)) })
        })
        addView(text(R.string.lbl_use_for, { ui.getString(R.string.ph_use_for) }, { editedAgent.useFor }, info = ui.getString(R.string.desc_use_for)) {
            edit(editedAgent.copy(useFor = it.trim()))
        })
        addView(text(R.string.lbl_common_instructions, { ui.getString(R.string.ph_common_instructions) }, { editedAgent.instructions }, lines = 4) {
            edit(editedAgent.copy(instructions = it.trim()))
        })
    }

    private fun helperCard() = ui.sectionCard(ui.getString(R.string.section_helpers), ui.getString(R.string.desc_helpers)).apply {
        addView(number(R.string.lbl_max_agents, R.string.opt_agents, (0..AgentTeam.MOST_AGENTS).toList(), { draft.maxAgents.coerceAtMost(AgentTeam.MOST_AGENTS) }, ui.getString(R.string.desc_max_agents)) {
            draft = draft.copy(maxAgents = it)
        })
    }

    private fun speechCard() = ui.sectionCard(ui.getString(R.string.section_asr)).apply {
        val engines = listOf(R.string.asr_local, R.string.asr_remote).map(ui::getString)
        addView(choice(R.string.lbl_asr_engine, { engines }, { if (draft.asrMode == "remote") 1 else 0 }) {
            draft = draft.copy(asrMode = if (it == 1) "remote" else "local")
        })
        addView(group({ draft.asrMode == "remote" }) {
            addView(text(R.string.lbl_asr_endpoint, { "https://api.siliconflow.cn/v1/audio/transcriptions" }, { draft.asrEndpoint }) {
                draft = draft.copy(asrEndpoint = AppPreferences.sanitizeAsciiField(it))
            })
            addView(text(R.string.lbl_asr_model, { "FunAudioLLM/SenseVoiceSmall" }, { draft.asrModel }) {
                draft = draft.copy(asrModel = AppPreferences.sanitizeAsciiField(it))
            })
            addView(key(R.string.lbl_asr_key, R.string.asr_key_hint, { draft.asrKey() }, { draft.asrEndpoint }, { "asr" }) { draft = draft.withAsrKey(it) })
        })

        addView(switch(R.string.lbl_wake, { draft.wakeEnabled }) { draft = draft.copy(wakeEnabled = it) })
        addView(note { if (draft.wakeEnabled) "" else ui.getString(R.string.desc_wake_off) })
        addView(group({ draft.wakeEnabled }) {
            addView(text(R.string.lbl_wake_words, { "" }, { draft.wakeWords.joinToString(", ") }, lines = 2, info = ui.getString(R.string.desc_wake_on)) {
                draft = draft.copy(wakeWords = AgentSettings.parseWakeWords(it))
            })
            addView(number(R.string.lbl_wake_idle, R.string.opt_seconds, listOf(10, 30, 60, 180), { draft.idleTimeoutS.toInt() }) {
                draft = draft.copy(idleTimeoutS = it.toDouble())
            })
            addView(switch(R.string.lbl_wake_standby, { draft.autoStandby }, R.string.desc_wake_standby) { draft = draft.copy(autoStandby = it) })
        })

        addView(switch(R.string.lbl_ignore_speaker, { draft.ignoreSpeaker }, R.string.desc_ignore_speaker) { draft = draft.copy(ignoreSpeaker = it) })

        addView(name(R.string.lbl_my_voice, ui.getString(R.string.desc_my_voice)))
        val enroll = ui.actionChip(ui.getString(R.string.btn_enroll)) { onEnroll() }
        val forget = ui.actionChip(ui.getString(R.string.btn_delete)) {
            speaker.delete()
            toast(ui.getString(R.string.enroll_deleted))
            show()
        }
        showers += {
            enroll.text = ui.getString(if (speaker.enrolled) R.string.btn_enroll_again else R.string.btn_enroll)
            forget.visibility = if (speaker.enrolled) View.VISIBLE else View.GONE
        }
        addView(rowOf(enroll, forget))
    }

    private fun lookCard() = ui.sectionCard(ui.getString(R.string.section_look)).apply {
        val languages = listOf("auto") + LANGUAGES
        val names = listOf(ui.getString(R.string.opt_auto), "English", "한국어", "简体中文")
        addView(choice(R.string.lbl_language, { names }, { languages.indexOf(draft.language) }) { draft = draft.copy(language = languages[it]) })
        val themes = listOf("auto", "dark", "light", "glass")
        val looks = listOf(R.string.opt_auto, R.string.opt_dark, R.string.opt_light, R.string.opt_glass).map(ui::getString)
        addView(choice(R.string.lbl_theme, { looks }, { themes.indexOf(draft.theme) }) { draft = draft.copy(theme = themes[it]) })
    }

    private fun captureCard() = ui.sectionCard(ui.getString(R.string.section_capture), ui.getString(R.string.desc_capture)).apply {
        addView(number(R.string.lbl_capture_edge, R.string.opt_px, listOf(640, 960, 1280, 1600, 1920, 2560, 3840), { draft.captureMaxEdge }) { draft = draft.copy(captureMaxEdge = it) })
        addView(number(R.string.lbl_capture_quality, R.string.opt_percent, listOf(40, 50, 62, 75, 85, 95), { draft.jpegQuality }) { draft = draft.copy(jpegQuality = it) })
    }

    private fun behaviorCard() = ui.sectionCard(ui.getString(R.string.section_behavior)).apply {
        addView(switch(R.string.sw_touch_marks, { draft.touchMarks }) { draft = draft.copy(touchMarks = it) })
        addView(switch(R.string.sw_captions, { draft.captions }) { draft = draft.copy(captions = it) })
        addView(switch(R.string.sw_thoughts, { draft.showThoughts }) { draft = draft.copy(showThoughts = it) })
    }

    private fun memoryCard() = ui.sectionCard(ui.getString(R.string.section_memory), ui.getString(R.string.desc_routes)).apply {
        addView(number(R.string.lbl_route_min_actions, R.string.opt_times, listOf(1, 2, 3, 5), { draft.routeMinActions }) { draft = draft.copy(routeMinActions = it) })
        addView(number(R.string.lbl_route_max_mb, R.string.opt_mb, listOf(1, 5, 10, 20), { draft.routeMaxMb }) { draft = draft.copy(routeMaxMb = it) })
        val periods = (listOf(0, 90, 30, 7) + draft.historyDays).distinct()
        addView(number(R.string.lbl_history_days, R.string.opt_days, periods, { draft.historyDays }, ui.getString(R.string.desc_history)) { days ->
            if (deletesMore(days)) {
                AlertDialog.Builder(ui).setMessage(ui.getString(R.string.confirm_history_days, days))
                    .setPositiveButton(R.string.btn_delete) { _, _ -> change { draft = draft.copy(historyDays = days) } }
                    .setNegativeButton(android.R.string.cancel, null).show()
            } else draft = draft.copy(historyDays = days)
        })
        addView(switch(R.string.sw_keep_requests, { draft.keepRequests }, R.string.desc_keep_requests) { draft = draft.copy(keepRequests = it) })
    }

    /** Whether keeping the history for so many days deletes something that would stay now. */
    private fun deletesMore(days: Int) = days > 0 && draft.historyDays !in 1..days

    private fun fileCard() = ui.sectionCard(ui.getString(R.string.section_file), ui.getString(R.string.desc_file)).apply {
        val export = ui.actionChip(ui.getString(R.string.btn_export)) {
            val withKeys = CheckBox(ui).apply { setText(R.string.chk_export_keys) }
            AlertDialog.Builder(ui).setTitle(R.string.btn_export).setMessage(R.string.desc_export_keys).setView(withKeys)
                .setPositiveButton(R.string.btn_export) { _, _ ->
                    exportWithKeys = withKeys.isChecked
                    pickFile(exportTo, "MiniSkydive.json")
                }
                .setNegativeButton(android.R.string.cancel, null).show()
        }
        addView(rowOf(export, ui.actionChip(ui.getString(R.string.btn_import)) { pickFile(importFrom, arrayOf("*/*")) }))
    }

    // MARK: - Actions

    private fun pickPreset(use: (Preset) -> Unit) {
        val all = PRESETS + Preset(ui.getString(R.string.preset_custom), "")
        AlertDialog.Builder(ui).setTitle(R.string.btn_add_profile)
            .setItems(all.map { it.label }.toTypedArray()) { _, i -> use(all[i]) }.show()
    }

    private fun addProfile(preset: Preset) {
        change {
            val added = LlmProfile(name = draft.freeName(preset.label), url = preset.url, model = preset.model, dialect = preset.dialect)
            draft = draft.copy(profiles = draft.profiles + added)
            editedId = added.id
        }
        if (isClaudeCode(preset.url)) connectTermux(use = true)
    }

    private fun actWith(profile: LlmProfile) {
        val same = draft.planningProfile == draft.actingProfile
        edit(draft.agent.run { copy(actingId = profile.id, planningId = if (same) "" else planningId) })
    }

    /** `use`: the edited profile becomes the acting model. After an import the agents have their models already. */
    private fun connectTermux(use: Boolean) = probe(R.string.connecting_termux) { setUpTermux(use).also { if (!use && it.isNotEmpty()) toast(it) } }

    /** Does everything in Termux that is needed, and has the app work with Claude Code once that answers. */
    private suspend fun setUpTermux(use: Boolean): String {
        connectLater = null
        val termux = ui.packageManager.getLaunchIntentForPackage(TERMUX)
        if (termux == null) {
            try {
                ui.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("https://f-droid.org/packages/$TERMUX/")))
            } catch (_: ActivityNotFoundException) { // no browser, as on many TVs
            }
            connectLater = use
            return ui.getString(R.string.need_termux)
        }
        val profile = edited
        val key = TermuxSetup.key(draft.keyOf(profile))
        draft = draft.withKey(profile, key)
        if (!save()) return "" // Termux would have a key that this app forgets
        val service = MiniSkydiveAccessibilityService.activeInstance
        if (service == null) {
            connectLater = use
            onStart() // it asks for what is missing
            return ui.getString(R.string.termux_needs_permission)
        }
        val run = (1000..9999).random().toString()
        val command = TermuxSetup.command(key, run) { name -> ui.assets.open("termux/$name").reader().use { it.readText() } }
        var typed = false
        val outcome = service.runInTermux(command, TERMUX_SETUP_MS) { screen ->
            typed = true
            // The user may have gone elsewhere, for example to sign in.
            TermuxSetup.outcome(screen, run) ?: if (screen.isEmpty() && withContext(Dispatchers.IO) { TermuxSetup.takes(key) }) "OK" else null
        }
        // The page of the sign-in may be in front.
        if (typed) service.startActivity(Intent(ui, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        if (outcome == null && typed) return ui.getString(R.string.termux_slow)
        if (outcome == null) { // the user has to paste it
            val clip = ClipData.newPlainText("MiniSkydive", command)
            clip.description.extras = PersistableBundle().apply { putBoolean("android.content.extra.IS_SENSITIVE", true) }
            ui.getSystemService(ClipboardManager::class.java).setPrimaryClip(clip)
            ui.startActivity(termux)
            toast(ui.getString(R.string.setup_copied))
            return ui.getString(R.string.setup_copied)
        }
        if (outcome != "OK") return ui.getString(R.string.termux_failed, outcome)
        val tested = test()
        if (use) change { actWith(profile) } // only now, so that a model that works is not given up for one that does not
        if (save() && !FloatingCompanionService.isRunningService) onStart()
        return tested
    }

    /** Runs a request to the edited profile's server and shows what came of it below the buttons. */
    private fun probe(busy: Int, ask: suspend () -> String) {
        change {}
        say(ui.getString(busy))
        scope.launch {
            val result = try {
                ask()
            } catch (_: ClaudeCodeClosed) {
                ui.getString(R.string.claude_code_closed)
            } catch (e: IOException) {
                e.message.orEmpty()
            } catch (e: JSONException) { // not an AI server, but some web page
                e.message.orEmpty().take(160)
            } catch (e: IllegalArgumentException) { // an address that no request can be made for
                ui.getString(R.string.need_url, edited.name)
            }
            say(result)
        }
    }

    private fun say(result: CharSequence) {
        status.text = result
        status.visibility = if (result.isEmpty()) View.GONE else View.VISIBLE
    }

    private suspend fun pickModel(): String {
        val id = edited.id
        val llm = draft.config(edited)
        val models = withContext(Dispatchers.IO) { client.listModels(llm) }
        if (models.isEmpty()) return ui.getString(R.string.models_none)
        if (!ui.isFinishing) {
            AlertDialog.Builder(ui).setTitle(R.string.lbl_llm_model).setItems(models.toTypedArray()) { _, i ->
                change { draft.profiles.firstOrNull { it.id == id }?.let { edit(it.copy(model = models[i])) } }
            }.show()
        }
        return ""
    }

    private suspend fun test(): String {
        if (edited.model.isBlank()) return ui.getString(R.string.need_model, edited.name)
        val llm = draft.config(edited)
        val found = withContext(Dispatchers.IO) { client.checkConnection(llm) }
        return if (found.vision) ui.getString(R.string.test_ok, found.ms / 1000.0) else ui.getString(R.string.test_no_vision)
    }

    private fun <T> pickFile(picker: ActivityResultLauncher<T>, input: T) = try {
        picker.launch(input)
    } catch (_: ActivityNotFoundException) { // so on many TVs
        toast(ui.getString(R.string.no_file_picker))
    }

    private fun export(target: Uri) {
        read()
        try {
            val out = ui.contentResolver.openOutputStream(target, "wt") ?: throw IOException("no access")
            out.use { it.write(SettingsFile.write(draft, exportWithKeys).toString(2).toByteArray()) }
            toast(ui.getString(R.string.export_done))
        } catch (e: IOException) {
            toast(ui.getString(R.string.export_failed, e.message))
        }
    }

    private fun import(source: Uri) {
        val (settings, skipped) = try {
            val text = ui.contentResolver.openInputStream(source)?.reader()?.use { reader ->
                val buffer = CharArray(MAX_FILE_CHARS)
                var size = 0
                while (size < buffer.size) {
                    val n = reader.read(buffer, size, buffer.size - size)
                    if (n < 0) break
                    size += n
                }
                require(size < buffer.size) { "too large" }
                String(buffer, 0, size)
            } ?: throw IOException("no access")
            SettingsFile.read(text, draft)
        } catch (_: IOException) {
            return toast(ui.getString(R.string.import_failed))
        } catch (_: IllegalArgumentException) {
            return toast(ui.getString(R.string.import_failed))
        }
        val deleted = if (deletesMore(settings.historyDays)) "\n\n" + ui.getString(R.string.confirm_history_days, settings.historyDays) else ""
        AlertDialog.Builder(ui).setMessage(ui.getString(R.string.import_confirm) + deleted)
            .setPositiveButton(R.string.btn_import) { _, _ ->
                draft = prefs.named(settings)
                val unfinished = draft.unfinished // no reason to refuse the rest of the file
                val claudeCode = draft.claudeCodeInUse
                editedId = (unfinished ?: claudeCode ?: draft.actingProfile).id
                editedAgentId = draft.agent.id
                store()
                if (skipped > 0) toast(ui.getString(R.string.import_skipped, skipped))
                toast(if (unfinished == null) ui.getString(R.string.settings_saved) else ui.getString(R.string.import_unfinished, unfinished.name))
                if (unfinished == null && claudeCode != null) scope.launch {
                    val key = draft.keyOf(claudeCode)
                    if (key.isEmpty() || !withContext(Dispatchers.IO) { TermuxSetup.takes(key) }) connectTermux(use = false)
                }
            }
            .setNegativeButton(android.R.string.cancel, null).show()
    }

    // MARK: - Rows

    private fun text(label: Int, hint: () -> String, get: () -> String, lines: Int = 1, info: String = "", set: (String) -> Unit): View {
        val field = ui.inputBox("")
        if (lines > 1) {
            field.inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            field.setSingleLine(false)
            field.maxLines = lines
        } else if (label == R.string.lbl_profile_name) {
            field.inputType = InputType.TYPE_CLASS_TEXT
        }
        bind(field, hint, get, set)
        return ui.labeledInputRow(ui.getString(label), field, info)
    }

    private fun bind(field: EditText, hint: () -> String, get: () -> String, set: (String) -> Unit) {
        readers += { set(field.text.toString()) }
        showers += {
            field.hint = hint()
            if (field.text.toString() != get()) field.setText(get())
        }
    }

    /** A saved key is never shown again. */
    private fun key(label: Int, hint: Int, saved: () -> String, url: () -> String, owner: () -> String, set: (String) -> Unit): View {
        val field = ui.inputBox("", secret = true)
        var typedFor = ""
        readers += { set(AppPreferences.sanitizeAsciiField(field.text.toString())) }
        showers += {
            field.hint = ui.getString(if (saved().isEmpty()) hint else R.string.ph_key_keep)
            // It cannot be saved without a readable address, so it stays here until the user has corrected that.
            if (typedFor != owner() || urlOrigin(url()).isNotEmpty()) field.setText("")
            typedFor = owner()
        }
        return ui.labeledInputRow(ui.getString(label), field)
    }

    /** `selected` is -1 while the value is none of the options. */
    private fun choice(
        label: Int,
        options: () -> List<String>,
        selected: () -> Int,
        shown: () -> String = { options()[selected()] },
        info: String = "",
        pick: (Int) -> Unit,
    ): View {
        val value = ui.actionChip("") {}
        value.setOnClickListener {
            read() // a name typed just now belongs in the list
            AlertDialog.Builder(ui).setTitle(label).setSingleChoiceItems(options().toTypedArray(), selected()) { dialog, i ->
                change { pick(i) }
                dialog.dismiss()
            }.show()
        }
        showers += {
            value.text = ui.getString(R.string.choice_value, shown())
            value.contentDescription = "${ui.getString(label)}: ${shown()}"
        }
        return labeled(label, value, info)
    }

    private fun number(label: Int, format: Int, options: List<Int>, get: () -> Int, info: String = "", set: (Int) -> Unit): View {
        fun shown(n: Int) = if (n == 0 && format == R.string.opt_days) ui.getString(R.string.opt_forever) else ui.getString(format, n)
        return choice(label, { options.map(::shown) }, { options.indexOf(get()) }, { shown(get()) }, info) { set(options[it]) }
    }

    private fun switch(label: Int, get: () -> Boolean, info: Int? = null, set: (Boolean) -> Unit): View {
        val toggle = Switch(ui).apply { contentDescription = ui.getString(label) }
        toggle.setOnCheckedChangeListener { _, on -> if (on != get()) change { set(on) } } // a click listener misses a drag
        showers += { toggle.isChecked = get() }
        return labeled(label, toggle, info?.let(ui::getString).orEmpty())
    }

    private fun name(label: Int, info: String): View = name(ui.getString(label), info)

    private fun name(label: String, info: String): View = ui.fieldLabel(label).let { if (info.isEmpty()) it else ui.withInfo(it, info) }

    private fun labeled(label: Int, value: View, info: String = "") = labeled(ui.getString(label), value, info)

    private fun labeled(label: String, value: View, info: String = "") = LinearLayout(ui).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(0, ui.dp(6), 0, ui.dp(6))
        addView(name(label, info), LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        addView(value)
    }

    private fun small() = TextView(ui).apply {
        setTextColor(Look.color("#94A3B8"))
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
        setPadding(0, 0, 0, ui.dp(8))
    }

    private fun note(text: () -> String) = small().apply {
        showers += {
            this.text = text()
            visibility = if (text().isEmpty()) View.GONE else View.VISIBLE
        }
    }

    private fun group(visible: () -> Boolean, build: LinearLayout.() -> Unit) = LinearLayout(ui).apply {
        orientation = LinearLayout.VERTICAL
        build()
        showers += { visibility = if (visible()) View.VISIBLE else View.GONE }
    }

    private fun rowOf(vararg views: View) = LinearLayout(ui).apply {
        setPadding(0, ui.dp(4), 0, ui.dp(8))
        for (v in views) {
            val size = LinearLayout.LayoutParams.WRAP_CONTENT
            addView(v, LinearLayout.LayoutParams(size, size).apply { marginEnd = ui.dp(8) })
        }
    }

    private companion object {
        const val MAX_FILE_CHARS = 1_000_000
        const val TERMUX_SETUP_MS = 1_200_000L // it may have to install Claude Code, and the user may have to sign in
    }
}
