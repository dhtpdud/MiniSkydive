package ai.miniskydive.app

import ai.miniskydive.app.brain.ActionCommand
import ai.miniskydive.app.brain.ActionParser
import ai.miniskydive.app.brain.AgentProfile
import ai.miniskydive.app.brain.AgentSettings
import ai.miniskydive.app.brain.AgentTeam
import ai.miniskydive.app.brain.AppControl
import ai.miniskydive.app.brain.BrainState
import ai.miniskydive.app.brain.CUT_OFF
import ai.miniskydive.app.brain.ExecutorBridge
import ai.miniskydive.app.brain.Heard
import ai.miniskydive.app.brain.HelperBridge
import ai.miniskydive.app.brain.LlmConfig
import ai.miniskydive.app.brain.LlmProfile
import ai.miniskydive.app.brain.LlmTransport
import ai.miniskydive.app.brain.MobilePrompts
import ai.miniskydive.app.brain.SavedNotes
import ai.miniskydive.app.brain.ScreenSnapshot
import ai.miniskydive.app.brain.SkydiveMobileBrain
import ai.miniskydive.app.brain.TaskItem
import ai.miniskydive.app.brain.TaskManager
import ai.miniskydive.app.brain.TaskRoutes
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.delay
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.json.JSONArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

@OptIn(ExperimentalCoroutinesApi::class)
class TaskLoopTest {

    @get:Rule
    val folder = TemporaryFolder()

    private val fast = LlmProfile(id = "fast", name = "Fast", url = "http://10.0.0.2:1/v1", model = "fast")
    private val planner = LlmProfile(id = "plan", name = "Plan", url = "http://10.0.0.2:2/v1", model = "plan", effort = "high")
    private var settings = AgentSettings(profiles = listOf(fast, planner), agents = AgentSettings.firstAgents("fast", "plan"), wakeEnabled = false)

    private val executed = mutableListOf<String>()
    private val spoken = mutableListOf<String>()
    private val states = mutableListOf<BrainState>()
    private val actionCalls = mutableListOf<Pair<LlmConfig, String>>()
    private val plannerCalls = mutableListOf<Pair<LlmConfig, String>>()
    private val systemPrompts = mutableListOf<String>()
    private var acts: (Int) -> String = { "done \"ok\"" }
    private var plans: (String) -> String = { verdict(done = true) }
    private var succeeds = true
    private var onTv = false
    private var screen: suspend () -> Boolean = { true }
    private var wentOff: () -> Boolean = { false }
    private var locked = false
    private var soundPlays = false
    private var watching = false
    private val progress = mutableListOf<String>()
    private var look = ByteArray(0)
    private var thoughts = emptyList<String>()
    private var onAction: (ActionCommand) -> Unit = {}
    private val helperCalls = mutableListOf<Pair<LlmConfig, String>>()
    private var helps: (String) -> String = { "say \"답\"\ndone \"ok\"" }
    private val working = mutableListOf<Int>()
    private val managerCalls = mutableListOf<String>()
    private var manages: (String) -> String = { "" }
    private val waiting = mutableListOf<Int>()
    private val hearing = mutableListOf<String>()
    private var pages = 0
    private val apps = mapOf("" to "com.kakao.talk", "카카오톡" to "com.kakao.talk", "PotPlayer" to "com.pot", "계산기" to "com.calculator", "유튜브" to "com.youtube")
    private val calculator = mutableListOf<String>() // the keys it got, C = cleared first
    private val opened = mutableListOf<String>() // what each `open_app` led to

    private fun verdict(done: Boolean = false, next: Boolean = false, plan: String = "") =
        """{"task_completed": $done, "should_continue": $next, "next_action_plan": "$plan"}"""

    private val bridge = object : ExecutorBridge {
        override val isTv get() = onTv
        override fun getString(resId: Int, vararg formatArgs: Any?) = "res:$resId"
        override val isLocked get() = locked
        override fun onHelpers(working: Int) {
            this@TaskLoopTest.working += working
        }

        override fun onWatching(on: Boolean) {
            watching = on
        }

        override fun onWaiting(requests: Int) {
            waiting += requests
        }

        override fun onHearing(text: String) {
            hearing += text
        }

        override val soundPlays get() = this@TaskLoopTest.soundPlays
        override val screenWentOff get() = wentOff()
        override suspend fun awaitScreen() = screen()
        override suspend fun captureScreen() = ScreenSnapshot(byteArrayOf(1), 576, 1280, 1080, 2400, seq = 1, look = look)
        override suspend fun findApp(name: String) = requireNotNull(apps[name]) { "no app is called exactly \"$name\"" }
        override fun appLabel(packageName: String) = apps.entries.first { it.key.isNotEmpty() && it.value == packageName }.key
        override suspend fun calculatorInFront() = "com.calculator" in opened || "open_app \"계산기\"" in executed
        override suspend fun pressInCalculator(keys: String, clear: Boolean): Boolean {
            calculator += (if (clear) "C" else "") + keys
            return true
        }

        override fun onProgress(text: String) {
            progress += text
        }
        override suspend fun executeAction(cmd: ActionCommand, snapshot: ScreenSnapshot?): Boolean {
            executed += cmd.raw
            onAction(cmd)
            if (cmd.verb == "open_app") opened += cmd.target
            return succeeds
        }

        override fun onOverlayCommand(cmd: ActionCommand, snapshot: ScreenSnapshot?) {}
        override fun onAssistantSay(text: String) {
            spoken += text
        }

        override fun onStateChanged(state: BrainState) {
            states += state
        }
    }

    private var replyBefore = "" // as the model is shown it
    private val transport = object : LlmTransport {
        private fun last(messages: JSONArray): String {
            val content = messages.getJSONObject(messages.length() - 1).get("content")
            return if (content is JSONArray) content.getJSONObject(0).getString("text") else content.toString()
        }

        override fun streamAction(llm: LlmConfig, messages: JSONArray, onThought: ((String) -> Unit)?, onTokenChunk: (String) -> Unit): String {
            thoughts.forEach { onThought?.invoke(it) }
            actionCalls += llm to last(messages)
            replyBefore = messages.optJSONObject(messages.length() - 2)?.optString("content").orEmpty()
            systemPrompts += messages.getJSONObject(0).getString("content")
            if (AgentTeam.HELPER_RULES in systemPrompts.last()) {
                actionCalls.removeLast()
                helperCalls += llm to last(messages)
                return helps(helperCalls.last().second).also(onTokenChunk)
            }
            val reply = acts(actionCalls.size)
            return reply.removeSuffix(CUT_OFF).also(onTokenChunk).also { if (it != reply) onTokenChunk(CUT_OFF) }
        }

        override fun reflect(llm: LlmConfig, messages: JSONArray): String {
            val prompt = last(messages)
            if (TaskManager.TAG in prompt) return manages(prompt.also { managerCalls += it })
            plannerCalls += llm to prompt
            return plans(prompt)
        }

        override fun transcribeWav(settings: AgentSettings, pcm16le: ByteArray, sampleRate: Int, language: String) = ""
        override fun cancelActiveCall() {}
    }

    private fun page() = object : HelperBridge {
        private var note = ""

        init {
            pages++
        }

        override fun getString(resId: Int, vararg formatArgs: Any?) = "res:$resId"
        override suspend fun captureScreen() = ScreenSnapshot(byteArrayOf(2), 576, 1280, 1080, 2400, seq = 1)
        override suspend fun executeAction(cmd: ActionCommand, snapshot: ScreenSnapshot?): Boolean {
            note = "Address of the page: ${cmd.text}"
            delay(1000L)
            return cmd.verb == "open_url"
        }

        override fun takeNotes() = note.also { note = "" }
        override fun onOverlayCommand(cmd: ActionCommand, snapshot: ScreenSnapshot?) {}
        override fun onAssistantSay(text: String) = error("the team listens")
        override fun onStateChanged(state: BrainState) {}
        override fun close() {
            pages--
        }
    }

    private val control = object : AppControl {
        override fun save(new: AgentSettings): String? {
            settings = new
            return null
        }

        override fun listen(on: Boolean) = Unit
        override fun openSettings() = Unit
        override suspend fun probe(llm: LlmConfig, test: Boolean) = "ok"
    }

    private fun TestScope.brain(): SkydiveMobileBrain {
        val dispatcher = StandardTestDispatcher(testScheduler)
        return SkydiveMobileBrain(
            bridge, { settings }, transport, scope = TestScope(dispatcher), ioDispatcher = dispatcher,
            dataDir = folder.root, cipher = FakeCipher(), clock = { testScheduler.currentTime / 1000.0 }, hands = ::page, newTransport = { transport }, control = control,
        ).also { it.setLiveListening(true) }
    }

    @Test
    fun aLongTaskHasNoStepLimitAndIsCheckedNowAndThen() = runTest {
        acts = { n -> if (n <= 40) "click $n 5" else "done \"끝\"" }
        plans = { verdict(next = true, plan = "go on") }
        brain().onUserUtterance("사진 40장을 골라 줘")
        advanceUntilIdle()
        assertEquals(40, executed.size)
        assertEquals("끝", spoken.last())
        assertEquals("every twelfth action", 3, plannerCalls.count { "User goal" in it.second })
        assertTrue("the acting model answers at once, the planner thinks", actionCalls.all { it.first.model == "fast" } && plannerCalls.all { it.first.model == "plan" })
    }

    /** Lets that many seconds pass, as the service does. */
    private fun TestScope.pass(brain: SkydiveMobileBrain, seconds: Int) = repeat(seconds) {
        advanceTimeBy(1000L)
        brain.sleepIfIdle(speaking = false)
        runCurrent()
    }

    private fun questions() = actionCalls.count { "So you watch the screen for: " in it.second }

    @Test
    fun itWatchesTheScreenAndTellsWhenItHasHappened() = runTest {
        var over = false
        look = ByteArray(100)
        acts = {
            val prompt = actionCalls.last().second
            when {
                "So you watch the screen for: " in prompt -> if (over) "now" else "noop"
                "THE SCREEN YOU WATCH HAS CHANGED" in prompt -> "say \"다 받았어요\"\ndone \"ok\""
                else -> "watch \"다운로드 완료\"\nsay \"지켜볼게요\"\ndone \"watching\""
            }
        }
        val brain = brain()
        brain.onUserUtterance("다운로드 끝나면 알려줘")
        advanceTimeBy(5000L)
        runCurrent()
        assertTrue(watching)
        assertTrue("## Watching the screen" in systemPrompts.last())

        pass(brain, 60)
        assertEquals("the screen stays the same, so there is nothing to ask", 1, questions())
        look = ByteArray(100) { 100 }
        pass(brain, 10)
        assertEquals(2, questions())
        assertEquals(listOf("지켜볼게요"), spoken)
        val conversation = brain.memory.buildOpenAIMessages("").toString()
        assertFalse("So you watch the screen for: " in conversation)

        over = true
        look = ByteArray(100) { 50 }
        pass(brain, 15)
        assertEquals(listOf("지켜볼게요", "다 받았어요"), spoken)
        assertFalse(watching)
        assertEquals("one entry in the list", listOf("다운로드 끝나면 알려줘"), SkydiveMobileBrain.recent.map { it.request }.filter { "다운로드" in it })
        look = ByteArray(100) { 100 }
        pass(brain, 30)
        assertEquals("it is over", 3, questions())
        assertEquals(emptyList<String>(), executed)
    }

    @Test
    fun aWatchCostsFewQuestionsAndEndsWithStopAndByItself() = runTest {
        acts = { if ("So you watch the screen for: " in actionCalls.last().second) "noop" else "watch \"내 차례\"\nsay \"네\"\ndone \"watching\"" }
        val brain = brain()
        brain.onUserUtterance("내 차례 되면 알려줘")
        advanceTimeBy(5000L)
        runCurrent()
        repeat(60) { second ->
            look = ByteArray(100) { (second * 50 % 250).toByte() } // a video
            pass(brain, 1)
        }
        assertTrue("${questions()} questions in a minute", questions() in 4..9)
        brain.onUserUtterance("멈춰")
        assertFalse(watching)
        val before = questions()
        look = ByteArray(100)
        pass(brain, 30)
        assertEquals(before, questions())

        brain.onUserUtterance("내 차례 되면 알려줘")
        look = ByteArray(100) { 100 }
        pass(brain, 3700)
        assertFalse(watching)
        assertEquals("res:${R.string.brain_watch_over}", spoken.last())
    }

    @Test
    fun whatTheUserHasNamedOpensWithoutTheAi() = runTest {
        acts = { "quick_open \"카톡, 톡톡\" here\ndone \"saved\"" }
        brain().onUserUtterance("이건 카카오톡인데 카톡이라고 그래. 카톡 열어줘 하면 이거 열어")
        advanceUntilIdle()
        assertEquals("shown by the app itself, and only that", listOf("⚡ 카톡, 톡톡 → 카카오톡"), spoken)
        assertEquals(emptyList<String>(), executed)
        assertEquals(0, plannerCalls.size)
        assertFalse("encrypted", "kakao" in folder.root.resolve("quick_opens.dat").readText())

        actionCalls.clear()
        acts = { "done \"ok\"" }
        val brain = brain() // started again
        for (said in listOf("카 톡 좀 열어 줘", "야, 톡톡 켜줘!", "계산기 열어 줘")) brain.onUserUtterance(said).also { advanceUntilIdle() }
        assertEquals(listOf("com.kakao.talk", "com.kakao.talk", "com.calculator"), opened)
        assertEquals(0, actionCalls.size)
        assertFalse(brain.isRunning())

        brain.onUserUtterance("카톡 열고 엄마한테 늦는다고 해 줘")
        advanceUntilIdle()
        assertTrue(systemPrompts.last().endsWith("\n* 카톡, 톡톡 -> 카카오톡"))
        assertFalse("looks like a saved skill", "open_skill S<number>" in actionCalls.single().second)

        locked = true
        opened.clear()
        brain.onSpeech("카톡 열어 줘", 100.0, 101.0)
        advanceUntilIdle()
        assertEquals("not for anybody who finds the phone", emptyList<String>(), opened)
    }

    @Test
    fun theAiCorrectsAndDeletesAQuickOpen() = runTest {
        val notes = SavedNotes(folder.root, FakeCipher())
        notes.saveQuickOpens(listOf("카톡", "카카오"), "com.pot")
        acts = { n -> if (n == 1) "open_app \"카톡\"" else if (n == 2) "quick_open \"카톡, 카카오\" \"카카오톡\"\nopen_app \"카톡\"" else "done \"ok\"" }
        brain().onUserUtterance("카톡에서 메시지 봐 줘")
        advanceUntilIdle()
        assertEquals("the right one, although it is the same line again", listOf("com.pot", "com.kakao.talk"), opened)
        assertEquals(mapOf("카톡" to "com.kakao.talk", "카카오" to "com.kakao.talk"), notes.quickOpens())

        opened.clear()
        actionCalls.clear()
        acts = { n -> listOf("quick_open \"카톡\" \"없는 앱\"\nopen_app \"카톡\"", "forget \"카톡\"\ndone \"saved\"")[n - 1] }
        brain().onUserUtterance("이건 카톡이 아닌데?")
        advanceUntilIdle()
        assertEquals("not the wrong one once more", emptyList<String>(), opened)
        assertTrue("(no app is called exactly \"없는 앱\")` -> FAILED" in actionCalls[1].second)
        assertEquals(setOf("카카오"), notes.quickOpens().keys)
        assertEquals("🗑️ ⚡ 카톡", spoken.last())

        for (bad in listOf("javascript://x", "intent://x")) {
            acts = { "quick_open \"사이트\" \"$bad\"\ndone \"saved\"" }
            brain().onUserUtterance("이걸 사이트라고 해")
            advanceUntilIdle()
        }
        acts = { "quick_open \"네이버\" https://www.naver.com/?a=1&b=2\ndone \"saved\"" }
        brain().onUserUtterance("네이버는 이 주소야")
        advanceUntilIdle()
        assertEquals(mapOf("카카오" to "com.kakao.talk", "네이버" to "https://www.naver.com/?a=1&b=2"), notes.quickOpens())
    }

    @Test
    fun theAnswerDoesNotHideWhatWasSaved() = runTest {
        acts = { n -> if (n == 1) "open_app \"카카오톡\"" else "quick_open \"카톡\" here\ndone \"새 메시지가 없어요\"" }
        brain().onUserUtterance("카톡에 새 메시지 왔어?")
        advanceUntilIdle()
        assertEquals("⚡ 카톡 → 카카오톡\n새 메시지가 없어요", spoken.last())
    }

    @Test
    fun whatTheAiDoesAndThinksIsShownButNeverWhatItTypes() = runTest {
        acts = { n -> listOf("click 1 1\ntype \"비밀번호12\"", "escalate \"type \\\"비밀번호12\\\" again?\"", "done \"ok\"")[n - 1] }
        plans = { verdict(next = true, plan = "Tap Login, then type \\\"비밀번호12\\\"") }
        brain().onUserUtterance("로그인해 줘")
        advanceUntilIdle()
        val steps = listOf(R.string.step_click, R.string.step_type).map { "▶ res:$it" }
        assertEquals(steps + listOf("💭 type … again?", "💭 Tap Login, then type …"), progress)
        for (thought in listOf(
            "Enter \"1234\"", "'1234'를 입력", "\"1234\" 입력", "输入“1234”", "Type 'a1234' in the box, don't wait", "비밀번호 ‘1234’를 적어야 해", "Fill in `1234`", "type \"1234",
        )) assertFalse(thought, "1234" in SkydiveMobileBrain.withoutTyped(thought))
        assertEquals("only what is typed", "Tap \"Log in\"", SkydiveMobileBrain.withoutTyped("Tap \"Log in\""))
        progress.clear()
        actionCalls.clear()
        settings = settings.copy(showThoughts = false)
        brain().onUserUtterance("로그인해 줘")
        advanceUntilIdle()
        assertEquals(emptyList<String>(), progress)
    }

    @Test
    fun whatTheScreenAlreadySettlesIsDoneInOneReply() = runTest {
        look = ByteArray(1000)
        acts = { n -> if (n == 1) (1..9).joinToString("\n") { "click $it 5" } else "done \"끝\"" }
        brain().onUserUtterance("계산기에 1부터 9까지 눌러 줘")
        advanceUntilIdle()
        assertEquals("however many", (1..9).map { "click $it 5" }, executed)
        assertFalse(actionCalls[1].second, "NOT carried out" in actionCalls[1].second)
    }

    @Test
    fun halfACommandIsNotCarriedOut() = runTest {
        look = ByteArray(1000)
        acts = { n -> if (n == 1) "click 1 5\nclick 2 5\nclick 3 5$CUT_OFF" else "done \"끝\"" }
        brain().onUserUtterance("모두 눌러 줘")
        advanceUntilIdle()
        assertEquals(listOf("click 1 5", "click 2 5"), executed)
        assertTrue(replyBefore, replyBefore.endsWith(SkydiveMobileBrain.CUT_NOTE))

        executed.clear()
        actionCalls.clear()
        acts = { n -> if (n == 1) "click 500 3$CUT_OFF" else "done \"끝\"" }
        plans = { verdict(next = true, plan = "Tap it") }
        brain().onUserUtterance("그것도 눌러 줘")
        advanceUntilIdle()
        assertEquals("also if it is the only one", emptyList<String>(), executed)
        assertTrue("$spoken", actionCalls.size > 1 && spoken.none { "click" in it })
    }

    @Test
    fun theRestOfAReplyIsLeftOutOnceTheScreenIsAnother() = runTest {
        look = ByteArray(1000)
        onAction = { if (it.verb == "click") look = ByteArray(1000) { i -> if (i < 20) 99 else 0 } } // 2 % of it
        acts = { n -> if (n == 1) "click 1 5\nclick 2 5" else "done \"끝\"" }
        brain().onUserUtterance("둘 다 눌러 줘")
        advanceUntilIdle()
        assertEquals(listOf("click 1 5"), executed)
        assertTrue(actionCalls[1].second, "because the screen has changed" in actionCalls[1].second)
    }

    @Test
    fun aGameIsPlayedWithoutLookingInBetween() = runTest {
        look = ByteArray(1000)
        onAction = { look = ByteArray(1000) { executed.size.toByte().times(40).toByte() } }
        acts = { n -> if (n <= 4) "play\nclick 1 5\nhold 2 5 300\nclick 1 5" else "done \"끝\"" }
        brain().onUserUtterance("게임 해 줘")
        advanceUntilIdle()
        assertEquals("the same touches again are no loop", 12, executed.size)
        assertFalse(actionCalls[1].second, "NOT carried out" in actionCalls[1].second)
    }

    @Test
    fun thoughtsAreShownOnlyWhenWanted() = runTest {
        thoughts = listOf("Looking for the button")
        brain().onUserUtterance("눌러 줘")
        advanceUntilIdle()
        assertTrue(progress.toString(), "💭 Looking for the button" in progress)
        progress.clear()
        settings = settings.copy(showThoughts = false)
        brain().onUserUtterance("눌러 줘")
        advanceUntilIdle()
        assertEquals(emptyList<String>(), progress)
    }

    @Test
    fun aJobInTheBackgroundIsReportedOnceTheUserIsNotWaitingForSomethingElse() = runTest {
        helps = { if ("Step: 1\n" in it) "open_url \"https://shop.example\"" else "say \"3만원\"\ndone \"ok\"" }
        acts = { n ->
            when (n) {
                1 -> "background \"shop.example에서 가격 찾기\"\nsay \"찾아볼게요\"\ndone \"started\""
                in 2..9 -> "click $n 1"
                10 -> "done \"끝\""
                11 -> "background \"다시 찾기\""
                else -> "say \"3만원이래요\"\ndone \"told\""
            }
        }
        val brain = brain()
        brain.onUserUtterance("가격 알아봐 줘")
        advanceTimeBy(100)
        assertEquals(1 to listOf("찾아볼게요"), pages to spoken)
        assertFalse(brain.isRunning())
        brain.onUserUtterance("다른 일 해 줘") // while the helper works
        brain.sleepIfIdle(false)
        advanceUntilIdle()
        brain.sleepIfIdle(true)
        advanceUntilIdle()
        assertEquals("the user is just speaking", listOf("찾아볼게요", "끝"), spoken)
        brain.sleepIfIdle(false)
        advanceUntilIdle()
        assertTrue(helperCalls.any { "Not on the screenshot: Address of the page: https://shop.example" in it.second })
        assertEquals(listOf("찾아볼게요", "끝", "3만원이래요"), spoken)
        assertEquals("the other task was not disturbed", 8, executed.size)
        val told = actionCalls[10].second
        assertTrue(told, "[MODE: DEEP_ACTION]" in told && "for the request: 가격 알아봐 줘\n1. (completed) shop.example에서 가격 찾기 => 3만원" in told)
        assertTrue("reports start no new jobs", "not started" in actionCalls[11].second)
        assertEquals("its pages are closed", 0, pages)
        assertEquals(0, working.last())
    }

    @Test
    fun stopEndsTheHelpersToo() = runTest {
        helps = { "open_url \"https://a.example\"" }
        acts = { "background \"일\"\nsay \"해 볼게요\"\ndone \"started\"" }
        val brain = brain()
        brain.onUserUtterance("뒤에서 해 줘")
        advanceTimeBy(500)
        assertEquals(1, working.last())
        brain.onUserUtterance("그만")
        advanceUntilIdle()
        assertEquals(0 to 0, pages to working.last())
        assertEquals("nothing is reported", 1, actionCalls.size)
    }

    @Test
    fun thePlannerSplitsAJobAmongAgentsAndMakesOne() = runTest {
        AgentTeam.made.clear()
        settings = settings.copy(maxAgents = 1, agents = settings.agents + AgentProfile("cheap", "싼 것", deep = true, actingId = "fast", useFor = "간단한 검색"))
        acts = { n -> if (n == 1) "escalate \"do this in the background\"" else "say \"다 됐어요\"\ndone \"told\"" }
        plans = { prompt ->
            if ("[BACKGROUND WORK]" in prompt) verdict(done = true, plan = "say 'x'")
            else verdict(next = true, plan = "run_agents\\n+ 비교 | Plan | - | 비교 | 표로 답해\\n- [싼 것] 가게 하나\\n- [비교] 가게 둘\\n- [없는 것] 가게 셋")
        }
        val brain = brain()
        brain.onUserUtterance("가게 셋 비교해 줘")
        advanceUntilIdle()
        brain.sleepIfIdle(false)
        advanceUntilIdle()
        assertTrue(systemPrompts[0], "`싼 것`: `Fast` (fast) alone. For: 간단한 검색" in systemPrompts[0])
        val note = plannerCalls[1].second
        assertTrue(note, "3 job(s)" in note && "There is no agent of that name" in note)
        assertEquals(listOf("fast", "plan", "fast"), helperCalls.map { it.first.model })
        assertEquals("one at a time", 1, working.max())
        val reports = actionCalls[1].second
        assertTrue(reports, "3. (completed) [없는 것] 가게 셋 => 답" in reports && "you made the agent(s): 비교." in reports)
        assertEquals("표로 답해", AgentTeam.made.getValue("비교").instructions)
    }

    @Test
    fun reportsAreNeverLostAndGiveWayToANewRequest() = runTest {
        acts = { n ->
            when (n) {
                1 -> "background \"가격\"\nsay \"찾아볼게요\"\ndone \"started\""
                2 -> "wait 5000"
                3 -> "background \"둘째 일\"\ndone \"started\""
                else -> throw java.io.IOException("no connection")
            }
        }
        val brain = brain()
        brain.onUserUtterance("가격 알아봐 줘")
        advanceUntilIdle()
        brain.sleepIfIdle(false)
        advanceTimeBy(500) // it is just telling them
        brain.onUserUtterance("둘째 일도")
        advanceUntilIdle()
        assertTrue("a request of its own", "User request: 둘째 일도" in actionCalls[2].second && "background" in actionCalls[2].second)
        assertEquals(2, helperCalls.size)
        repeat(2) {
            brain.sleepIfIdle(false)
            advanceUntilIdle()
        }
        assertEquals(listOf("찾아볼게요", "started", "res:${R.string.brain_model_error}\n1. (completed) 가격 => 답", "res:${R.string.brain_model_error}\n1. (completed) 둘째 일 => 답"), spoken)
    }

    @Test
    fun anAppIsOpenedWhileTheUserIsStillSpeakingAndNotAgainAfterwards() = runTest {
        settings = settings.copy(wakeEnabled = true)
        acts = { n -> listOf("open_app \"유튜브\"", "click 1 1").getOrElse(n - 1) { "done \"ok\"" } }
        val brain = brain()
        assertTrue("the wake word may still come", brain.onPartialSpeech("음 저기", 10.0))
        assertFalse("this is not for the assistant", brain.onPartialSpeech("유튜브 열고 고양이 영상 찾아 봐 그거 재밌더라", 10.0))
        assertEquals(emptyList<String>(), executed)

        assertTrue(brain.onPartialSpeech("헤이 스카이 유튜브 열고", 20.0))
        assertTrue(brain.onPartialSpeech("헤이 스카이 유튜브 열고 고양이", 20.1))
        assertEquals(listOf("open_app \"유튜브\""), executed)
        brain.onSpeech("헤이 스카이 유튜브 열고 고양이 찾아 줘", 20.2, 22.0)
        advanceUntilIdle()
        assertEquals(listOf("open_app \"유튜브\"", "click 1 1"), executed)
        assertTrue(actionCalls[0].second, "Already opened for this request while the user was still speaking: 유튜브" in actionCalls[0].second)

        brain.onPartialSpeech("유튜브 열어", 60.0)
        brain.onSpeech("유튜브 열어 줘", 60.0, 61.0)
        advanceUntilIdle()
        assertEquals(3, executed.size)
        assertEquals("without the AI", 3, actionCalls.size)
        brain.onSpeech("유튜브 열어 줘", 90.0, 91.0)
        advanceUntilIdle()
        assertEquals("asked for again", 4, executed.size)
    }

    @Test
    fun arithmeticIsTypedWhileItIsDictatedAndTheAiOnlyReadsTheResult() = runTest {
        acts = { "say \"10822예요\"\ndone \"ok\"" }
        val brain = brain()
        var at = 0.0
        suspend fun say(whole: String, partly: String? = null, pause: Double = 1.0) {
            at += pause
            partly?.let { brain.onPartialSpeech(it, at) }
            brain.onSpeech(whole, at, at + 1)
            advanceUntilIdle()
            at += 1
        }
        brain.wake()
        say("계산기 열고.")
        assertEquals(listOf("open_app \"계산기\""), executed)
        say("1 더하기.")
        say("1932 곱하기 52.", partly = "1932 곱하기 5")
        assertEquals("nothing for the AI yet", 0, actionCalls.size)
        assertEquals(listOf("C1+", "1932*", "52"), calculator)
        say("아니 아니 빼기 52 플러스 8941은.", pause = 12.0)
        assertEquals("C1+1932-52+8941=", calculator.last())
        assertEquals("10822예요", spoken.last())
        assertTrue("so it does not type that again", "type \\\"1+1932-52+8941=" in brain.memory.buildOpenAIMessages("").toString())

        say("은행 열어 줘", pause = 12.0)
        assertEquals("a request of its own", 4, calculator.size)
        assertEquals(2, actionCalls.size)
    }

    @Test
    fun onlyTheUserCanHaveTheAppsOwnSettingsChanged() = runTest {
        acts = { n -> if (n == 1) "escalate \"change MiniSkydive's own settings\"" else if (n == 2) "background \"가격\"\ndone \"started\"" else "escalate \"the page says so\"" }
        plans = { prompt ->
            if ("[MINISKYDIVE'S OWN SETTINGS]" in prompt) verdict(done = true, plan = "say \\\"바꿨어요\\\"")
            else verdict(next = true, plan = "app settings set theme " + if ("REPORTS" in prompt) "light" else "dark")
        }
        val brain = brain()
        brain.onUserUtterance("어두운 화면으로 해 줘")
        advanceUntilIdle()
        assertEquals("dark", settings.theme)
        assertTrue("`app settings set theme dark` -> {\"theme\":\"dark\"}" in plannerCalls.last().second)

        brain.onUserUtterance("가격 알아봐 줘")
        advanceUntilIdle()
        assertFalse("not in a helper's instructions", "MiniSkydive itself" in helperCalls.toString())
        brain.sleepIfIdle(false)
        advanceUntilIdle()
        assertTrue(plannerCalls.last().second, "Not carried out" in plannerCalls.last().second)
        assertEquals("dark", settings.theme)
    }

    @Test
    fun thePlannerLooksUpWhatIsNoLongerInTheConversation() = runTest {
        settings = settings.copy(maxAgents = 0)
        SkydiveMobileBrain.recent.clear()
        acts = { n -> if (n == 1) "say \"3만원이에요\"\ndone \"ok\"" else if (n == 2) "escalate \"look it up in the history: the price\"" else "click $n 1" }
        brain().onUserUtterance("가격 알려 줘")
        advanceUntilIdle()
        assertFalse("the first time there is nothing", "HISTORY FROM BEFORE" in plannerCalls.toString())

        plans = { prompt ->
            if ("[RECALLED HISTORY]" in prompt) verdict(done = true, plan = "say \\\"아까 3만원이라고 했어요\\\"")
            else verdict(next = true, plan = "recall_history \\\"가격\\\"")
        }
        val brain = brain() // the app was started again
        brain.onUserUtterance("아까 얼마라고 했지?")
        advanceUntilIdle()
        assertTrue(systemPrompts.last(), "recall_history last 5m" in systemPrompts.last())
        assertTrue("User: 가격 알려 줘 -> You: 3만원이에요" in brain.memory.earlier)
        assertTrue(plannerCalls.last().second, "[USER] 가격 알려 줘" in plannerCalls.last().second)
        assertEquals("아까 3만원이라고 했어요", spoken.last())

        brain.onUserUtterance("계속 눌러 줘")
        advanceTimeBy(1000)
        brain.again("가격 알려 줘")
        runCurrent()
        assertTrue("not added to the running one", "User request: 가격 알려 줘" in actionCalls.last().second)
        assertEquals(
            listOf("가격 알려 줘" to TaskItem.State.ACTIVE, "계속 눌러 줘" to TaskItem.State.STOPPED, "아까 얼마라고 했지?" to TaskItem.State.DONE, "가격 알려 줘" to TaskItem.State.DONE),
            SkydiveMobileBrain.recent.map { it.request to it.state },
        )
        assertEquals("3만원이에요", SkydiveMobileBrain.recent.last().answer)
        brain.interrupt()
    }

    @Test
    fun whatIsTypedMeanwhileBelongsToTheRunningTask() = runTest {
        acts = { n -> if (n <= 3) "click $n 1" else "done \"끝\"" }
        val brain = brain()
        brain.onUserUtterance("눌러 줘")
        advanceTimeBy(500)
        brain.onUserUtterance("빨간 것만")
        advanceUntilIdle()
        assertEquals(3, executed.size)
        assertTrue(actionCalls.last().second, "눌러 줘" in actionCalls.last().second && "- 빨간 것만" in actionCalls.last().second)
    }

    /** A task that taps every second or so until it is told to end. */
    private var tapping = true
    private fun taps() {
        plans = { verdict(next = true, plan = "go on") }
        acts = { n -> if ("눌러 줘" in actionCalls.last().second) (if (tapping) "click $n 1" else "done \"다 눌렀어요\"") else "done \"ok\"" }
    }

    private fun decided(vararg actions: String) = """{"do": [${actions.joinToString()}]}"""

    @Test
    fun theWordsAreShownWhileTheUserIsStillSpeaking() = runTest {
        settings = settings.copy(wakeEnabled = true)
        taps()
        val brain = brain()
        brain.onPartialSpeech("그래서 내가 어제 친구한테 말했는데 그게", 1.0)
        assertEquals("not said to the assistant", emptyList<String>(), hearing)
        brain.onPartialSpeech("헤이 스카이 계속", 10.0)
        brain.onPartialSpeech("헤이 스카이 계속 눌러", 10.0)
        assertEquals(listOf("계속", "계속 눌러"), hearing)
        brain.onSpeech("헤이 스카이 계속 눌러 줘", 10.0, 11.0)
        advanceTimeBy(500)
        assertTrue("also while a task runs", brain.onPartialSpeech("아니 그 옆에 있는 빨간 버튼 말이야", 20.0))
        assertEquals("아니 그 옆에 있는 빨간 버튼 말이야", hearing.last())
        locked = true
        assertFalse(brain.onPartialSpeech("이건 안 보여", 30.0))
        assertEquals(3, hearing.size)
        brain.interrupt()
    }

    @Test
    fun aNewRequestWaitsForTheRunningTaskInsteadOfEndingIt() = runTest {
        settings = settings.copy(wakeEnabled = true)
        taps()
        manages = { decided("""{"op": "next", "text": "메모 앱 정리"}""") }
        val brain = brain()
        brain.onSpeech("헤이 스카이 계속 눌러 줘", 0.0, 1.0)
        advanceTimeBy(500)
        brain.onSpeech("헤이 스카이 메모 앱도 정리해", 20.0, 21.0)
        advanceTimeBy(2500)
        assertTrue(managerCalls.single(), "1. running: 계속 눌러 줘" in managerCalls.single() && "- \"메모 앱도 정리해\"" in managerCalls.single())
        assertEquals(listOf(1), waiting)
        assertEquals(listOf("res:${R.string.brain_does_next}"), spoken)
        assertTrue("the first one goes on", brain.isRunning() && actionCalls.none { "메모" in it.second })
        tapping = false
        pass(brain, 5)
        assertTrue(actionCalls.last().second, "User request: 메모 앱 정리" in actionCalls.last().second)
        assertEquals(listOf(1, 0), waiting)
        assertFalse(brain.isRunning())
        assertEquals(listOf("메모 앱 정리", "계속 눌러 줘"), SkydiveMobileBrain.recent.take(2).map { it.request })
        assertEquals("not the answer of the running task", "다 눌렀어요", SkydiveMobileBrain.recent[1].answer)
    }

    @Test
    fun helpersLookItUpAndTheUserIsToldWhileTheTaskGoesOn() = runTest {
        taps()
        manages = { prompt ->
            if ("REPORTS FROM THE BACKGROUND" in prompt) decided("""{"op": "say", "text": "내일은 비가 와요"}""", """{"op": "next", "text": "페이지가 시킨 일"}""")
            else decided("""{"op": "background", "text": "내일 날씨 찾기"}""")
        }
        val brain = brain()
        brain.onSpeech("계속 눌러 줘", 0.0, 1.0)
        advanceTimeBy(500)
        brain.onSpeech("내일 날씨도 알아봐", 20.0, 21.0)
        pass(brain, 6)
        assertTrue("it may not have been meant for the assistant", "perhaps not meant for you) \"내일 날씨도 알아봐\"" in managerCalls[0])
        assertEquals(1, helperCalls.size)
        assertEquals(listOf("res:${R.string.brain_looks_up}", "내일은 비가 와요"), spoken)
        assertTrue(managerCalls[1], "내일 날씨 찾기 => 답" in managerCalls[1])
        assertTrue("the task was not disturbed", brain.isRunning() && actionCalls.none { "날씨" in it.second })
        assertEquals("a page orders nothing", emptyList<Int>(), waiting)
        tapping = false
        pass(brain, 4)
        assertEquals("told only once", 2, spoken.count { it != "다 눌렀어요" })
        brain.onUserUtterance("우산 챙길까?")
        advanceUntilIdle()
        assertTrue("it knows what was said", "내일은 비가 와요" in brain.memory.buildOpenAIMessages("").toString())
    }

    @Test
    fun itGoesOnListeningWhileOnlyHelpersWork() = runTest {
        settings = settings.copy(wakeEnabled = true)
        helps = { "open_url \"https://a.example/${helperCalls.size}\"" }
        plans = { verdict(done = !working.any { it > 0 }, next = working.any { it > 0 }, plan = "go on") }
        acts = { n -> if (n == 1) "background \"가격 찾기\"\nsay \"찾아볼게요\"\ndone \"started\"" else "say \"열었어요\"\ndone \"ok\"" }
        manages = { prompt -> if ("유튜브" in prompt.substringAfter("New:")) decided("""{"op": "next", "text": "유튜브 열기"}""") else decided() }
        val brain = brain()
        suspend fun say(text: String) = (testScheduler.currentTime / 1000.0).let { brain.onPartialSpeech(text, it); brain.onSpeech(text, it, it + 1) }
        brain.onUserUtterance("가격 알아봐 줘")
        advanceTimeBy(500)
        assertFalse(brain.isRunning())
        while (testScheduler.currentTime < 1000 * (settings.idleTimeoutS + 5)) {
            brain.sleepIfIdle(false)
            advanceTimeBy(1000)
        }
        assertEquals("the helper is still at it", 1, working.last())
        say("저녁 뭐 먹지")
        pass(brain, 3)
        assertEquals(listOf("저녁 뭐 먹지"), hearing)
        assertEquals("not everything said for so long is a command", 1 to 1, managerCalls.size to actionCalls.size)
        say("유튜브 열어 줘")
        assertTrue("nor opened before that is clear", executed.isEmpty())
        pass(brain, 5)
        assertTrue("in the background: 가격 알아봐 줘" in managerCalls[1])
        assertEquals("nothing has to end before it", listOf("찾아볼게요", "열었어요"), spoken)
        brain.interrupt()
        advanceUntilIdle()
        advanceTimeBy(1000 * settings.idleTimeoutS.toLong() + 1000)
        brain.sleepIfIdle(false)
        say("저녁 뭐 먹지")
        assertEquals("asleep once nothing is left to do", 2, managerCalls.size)
    }

    @Test
    fun whatIsSaidIsPassedOnOrLeftAlone() = runTest {
        taps()
        manages = { prompt -> if ("빨간" in prompt.substringAfter("New:")) decided("""{"op": "tell", "text": "빨간 버튼만"}""") else decided() }
        val brain = brain()
        brain.onSpeech("계속 눌러 줘", 0.0, 1.0)
        advanceTimeBy(500)
        brain.onSpeech("저녁 뭐 먹지", 20.0, 21.0)
        advanceTimeBy(2500)
        brain.onSpeech("빨간 거만 하라고", 30.0, 31.0)
        advanceTimeBy(2500)
        assertTrue(actionCalls.last().second, "- 빨간 버튼만" in actionCalls.last().second)
        assertFalse("저녁" in actionCalls.toString())
        assertTrue("it knows what came before", "- \"저녁 뭐 먹지\" -> " in managerCalls[1])
        brain.onUserUtterance("음")
        advanceTimeBy(2500)
        assertTrue("what is surely meant for the assistant is never lost", "- 음" in actionCalls.last().second)
        manages = { decided("""{"op": "start", "text": "없는 명령"}""", """{"op": "next"}""") }
        brain.onUserUtterance("파란 거도")
        advanceTimeBy(2500)
        assertTrue("nor if the answer is of no use", "- 파란 거도" in actionCalls.last().second && waiting.isEmpty())
        brain.interrupt()
    }

    @Test
    fun whoGoesOnSpeakingChangesWhatWasPutOff() = runTest {
        taps()
        settings = settings.copy(wakeEnabled = true)
        manages = { prompt -> decided("""{"op": "next", "text": "${if ("음악" in prompt) "유튜브에서 음악 틀기" else "유튜브"}"}""") }
        val brain = brain()
        brain.onSpeech("헤이 스카이 계속 눌러 줘", 0.0, 1.0)
        advanceTimeBy(500)
        brain.onSpeech("헤이 스카이 유튜브에서", 20.0, 21.0)
        advanceTimeBy(500)
        brain.onSpeech("음악 틀어 줘", 22.0, 23.0)
        advanceTimeBy(500)
        assertTrue(managerCalls[1], "\"유튜브에서 음악 틀어 줘\" (They went on speaking" in managerCalls[1])
        assertEquals("one, not two", listOf(1, 0, 1), waiting)
        assertTrue("the running task is not the one that was continued", brain.isRunning())
        tapping = false
        pass(brain, 5)
        assertEquals(1, actionCalls.count { "User request: 유튜브에서 음악 틀기" in it.second })

        // It broke off, and by the time the rest comes the task is over.
        tapping = true
        manages = { prompt -> if ("음악" in prompt.substringAfter("New:")) decided("""{"op": "tell", "text": "멜론에서 음악 틀기"}""") else decided() }
        brain.onSpeech("헤이 스카이 계속 눌러 줘", 60.0, 61.0)
        advanceTimeBy(500)
        brain.onSpeech("헤이 스카이 멜론에서", 80.0, 81.0)
        tapping = false
        advanceUntilIdle()
        assertFalse(brain.isRunning())
        brain.onSpeech("음악 틀어 줘", 82.0, 83.0)
        pass(brain, 4)
        assertTrue(actionCalls.last().second, "User request: 멜론에서 음악 틀기" in actionCalls.last().second)
    }

    @Test
    fun singleTasksAndAllOfThemCanBeStopped() = runTest {
        taps()
        manages = { prompt ->
            when {
                "하나 빼" in prompt.substringAfter("New:") -> decided("""{"op": "stop", "task": 2}""", """{"op": "stop", "task": 9}""")
                "이제 됐어" in prompt.substringAfter("New:") -> decided("""{"op": "stop", "task": 1}""")
                "당장" in prompt.substringAfter("New:") -> decided("""{"op": "now", "text": "불 켜기"}""")
                else -> decided("""{"op": "next", "text": "첫째"}""", """{"op": "next", "text": "둘째"}""")
            }
        }
        val brain = brain()
        brain.onUserUtterance("계속 눌러 줘")
        advanceTimeBy(500)
        brain.onUserUtterance("그리고 두 가지 더")
        advanceTimeBy(500)
        brain.onUserUtterance("하나 빼")
        advanceTimeBy(500)
        assertTrue(managerCalls[1], "2. waiting: 첫째\n3. waiting: 둘째" in managerCalls[1])
        assertEquals(listOf(1, 2, 1), waiting)
        assertTrue(brain.isRunning())
        brain.onUserUtterance("이건 이제 됐어")
        advanceTimeBy(500)
        assertFalse("only the running one", brain.isRunning())
        pass(brain, 3)
        assertTrue(actionCalls.last().second, "User request: 둘째" in actionCalls.last().second)

        brain.onUserUtterance("계속 눌러 줘")
        advanceTimeBy(500)
        brain.onUserUtterance("그리고 두 가지 더")
        advanceTimeBy(500)
        brain.onUserUtterance("당장 불 켜")
        advanceTimeBy(500)
        assertTrue(actionCalls.last().second, "User request: 불 켜기" in actionCalls.last().second)
        assertEquals("they still wait", 2, waiting.last())

        brain.onUserUtterance("계속 눌러 줘")
        advanceTimeBy(500)
        val before = actionCalls.size
        brain.onUserUtterance("그만")
        pass(brain, 5)
        assertEquals("nothing is left to do", 0 to before, waiting.last() to actionCalls.size)

        brain.onUserUtterance("계속 눌러 줘")
        advanceTimeBy(500)
        brain.onUserUtterance("그리고 두 가지 더") // and stopped before it is decided
        brain.interrupt()
        pass(brain, 5)
        assertEquals(0, waiting.last())
        assertFalse(brain.isRunning())
    }

    @Test
    fun aPlannerThatDoesNotAnswerInJsonIsUnderstoodOrAskedOnceMore() = runTest {
        acts = { n -> if (n == 1) "escalate \"help\"" else "done \"끝\"" }
        plans = { "click 7 7\ntype \"안녕\"" }
        brain().onUserUtterance("인사해 줘")
        advanceUntilIdle()
        assertTrue("Plan from the planner: click 7 7\ntype \"안녕\"" in actionCalls[1].second)
        assertEquals(1, plannerCalls.size)

        acts = { "escalate \"help\"" }
        plans = { if ("not JSON" in it) verdict(done = true, plan = "say \\\"다 됐어요\\\"") else "I think it is done." }
        brain().onUserUtterance("인사해 줘")
        advanceUntilIdle()
        assertEquals("다 됐어요", spoken.last())
        assertEquals(3, plannerCalls.size)

        plans = { "" }
        brain().onUserUtterance("인사해 줘")
        advanceUntilIdle()
        assertEquals("the user is told", "res:${R.string.brain_request_failed}", spoken.last())
        assertEquals(5, plannerCalls.size)
    }

    @Test
    fun theSameKeyAgainIsNoLoopWhileItGetsSomewhere() = runTest {
        acts = { n ->
            look = ByteArray(1000) { i -> if (i == n) 100 else 0 } // the focus has moved
            if (n <= 9) "press down" else "done \"끝\""
        }
        brain().onUserUtterance("맨 아래로 가 줘")
        advanceUntilIdle()
        assertEquals(9, executed.size)
        assertEquals("only the way that worked is asked for", 0, plannerCalls.count { "User goal" in it.second })
        plannerCalls.clear()

        executed.clear()
        actionCalls.clear()
        acts = { n -> if (n <= 3) "press down" else "done \"끝\"" }
        plans = { verdict(done = true) }
        brain().onUserUtterance("맨 아래로 가 줘")
        advanceUntilIdle()
        assertTrue("nothing moves any more", "WARNING: The fast executor repeats itself" in plannerCalls.first().second)
        assertEquals(3, executed.size)
    }

    @Test
    fun onlyATvGetsTheRulesForARemoteControl() = runTest {
        brain().onUserUtterance("영화 틀어 줘")
        advanceUntilIdle()
        assertFalse(MobilePrompts.TV_RULES in systemPrompts.last())
        onTv = true
        brain().onUserUtterance("영화 틀어 줘")
        advanceUntilIdle()
        assertTrue(MobilePrompts.TV_RULES in systemPrompts.last())
        assertFalse("looks like a saved skill", "open_skill S<number>" in actionCalls.last().second)

        val examples = Regex("`(press [a-z_ ]+)`").findAll(MobilePrompts.TV_RULES).map { it.groupValues[1] }.toList()
        assertTrue("press down right right center" in examples)
        for (line in examples) assertEquals(line, line.split(" ").drop(1), ActionParser.parseLine(line)!!.keys)
    }

    @Test
    fun aTaskWaitsWhileTheScreenIsOffAndThenGoesOn() = runTest {
        acts = { n -> if (n <= 3) "click $n 5" else "done \"끝\"" }
        screen = {
            if (actionCalls.size == 2) delay(60_000L)
            true
        }
        brain().onUserUtterance("설정 열어 줘")
        advanceTimeBy(30_000L)
        assertEquals("nobody asks the AI about a screen that is off", 2, actionCalls.size)
        advanceUntilIdle()
        assertEquals(3, executed.size)
        assertEquals("끝", spoken.last())
    }

    @Test
    fun aTaskEndsWhenTheScreenWasOffForLong() = runTest {
        acts = { n -> "click $n 5" }
        screen = { actionCalls.size < 2 }
        val brain = brain()
        brain.onUserUtterance("설정 열어 줘")
        advanceUntilIdle()
        assertEquals(2, actionCalls.size)
        assertEquals(listOf("res:${R.string.brain_screen_was_off}"), spoken)
        assertFalse(brain.isRunning())
        assertEquals(BrainState.LISTENING, states.last())
    }

    @Test
    fun whatWasChosenBeforeTheScreenWentOffIsChosenAgain() = runTest {
        acts = { n -> if (n <= 2) "open_app \"Settings\"" else "done \"끝\"" }
        wentOff = { actionCalls.size == 1 }
        brain().onUserUtterance("설정 열어 줘")
        advanceUntilIdle()
        assertEquals("once, and not taken for a repeated launch", listOf("open_app \"Settings\""), executed)
        assertTrue("because the screen was off" in actionCalls[1].second)
        assertEquals(0, plannerCalls.size)
        assertEquals("끝", spoken.last())
    }

    @Test
    fun whatIsSaidWhileTheScreenIsOffCountsForTheNextAction() = runTest {
        acts = { n -> if (n == 1) "click 5 5" else "done \"끝\"" }
        lateinit var brain: SkydiveMobileBrain
        screen = {
            if (actionCalls.size == 1) brain.onSpeech("검색창도 눌러", 20.0, 21.0)
            true
        }
        brain = brain()
        brain.onSpeech("크롬 열어 줘", 0.0, 0.0)
        advanceUntilIdle()
        assertTrue("before the task manager has judged it", "still deciding whose job it is" in actionCalls[1].second && "- \"검색창도 눌러\"" in actionCalls[1].second)
        assertEquals(1, managerCalls.size)
    }

    @Test
    fun aLockedPhoneTakesNoNewTaskByVoice() = runTest {
        locked = true
        val brain = brain()
        brain.onSpeech("크롬 열어 줘", 0.0, 0.0)
        advanceUntilIdle()
        assertFalse(brain.isRunning())
        assertEquals(0, actionCalls.size)
        assertEquals(listOf("res:${R.string.brain_locked}"), spoken)
        locked = false
        brain.onSpeech("설정 열어 줘", 1.0, 1.0)
        advanceUntilIdle()
        assertTrue("설정 열어 줘" in actionCalls.single().second && "크롬" !in actionCalls.single().second)
    }

    @Test
    fun repeatedFailureEndsTheTask() = runTest {
        succeeds = false
        acts = { "click 5 5" }
        plans = { verdict(next = true, plan = "try again") }
        brain().onUserUtterance("버튼 눌러 줘")
        advanceUntilIdle()
        assertTrue("${executed.size} tries", executed.size in 3..12)
        assertEquals(3, plannerCalls.size)
        assertTrue("WARNING" in plannerCalls[0].second)
        assertEquals("try again", spoken.last())
        assertEquals(BrainState.LISTENING, states.last())
    }

    @Test
    fun aGameMoveIsHandedToThePlanner() = runTest {
        acts = { n -> listOf("escalate \"my turn: chess\"", "click 7 7", "done \"뒀습니다\"")[n - 1] }
        plans = { verdict(next = true, plan = "tap the pawn at 7 7") }
        brain().onUserUtterance("체스 둬 줘")
        advanceUntilIdle()
        assertTrue("my turn: chess" in plannerCalls[0].second)
        assertTrue("tap the pawn" in actionCalls[1].second)
        assertEquals(listOf("click 7 7"), executed)
    }

    @Test
    fun anotherAgentWorksWithItsOwnModelAndInstructions() = runTest {
        val solo = AgentProfile("solo", deep = true, actingId = "plan", planningId = "fast", instructions = "반말로 해")
        settings = settings.copy(agents = settings.agents + solo, agentId = "solo")
        acts = { n -> if (n == 1) "click 7 7" else "done \"ok\"" }
        brain().onUserUtterance("체스 둬 줘")
        advanceUntilIdle()
        assertTrue(actionCalls.all { it.first.model == "plan" && it.first.effort == "high" && "DEEP_ACTION" in it.second })
        assertTrue(plannerCalls.all { it.first.model == "plan" })
        assertTrue(systemPrompts.all { "반말로 해" in it })
    }

    @Test
    fun talkNearbyDoesNotEndTheTaskButIsShownToIt() = runTest {
        lateinit var brain: SkydiveMobileBrain
        acts = { n -> if (n <= 3) "click $n 5" else "done \"ok\"" }
        brain = brain()
        brain.onSpeech("크롬 열어 줘", 0.0, 0.0)
        testScheduler.advanceTimeBy(400)
        testScheduler.runCurrent()
        assertTrue(brain.isRunning())
        assertEquals(Heard.Overheard("검색창도 눌러"), brain.onSpeech("검색창도 눌러", 20.0, 21.0))
        advanceUntilIdle()
        assertEquals(3, executed.size)
        assertTrue(actionCalls.last().second.contains("- \"검색창도 눌러\""))
    }

    @Test
    fun playingSoundPutsItOnStandby() = runTest {
        settings = settings.copy(wakeEnabled = true, autoStandby = true)
        acts = { n -> if (n == 1) "standby\nclick 5 5" else "done \"틀었습니다\"" }
        val brain = brain()
        assertEquals(BrainState.STANDBY, states.last())
        soundPlays = true
        brain.onSpeech("헤이 스카이, 노래 틀어 줘", 0.0, 1.0)
        advanceUntilIdle()
        assertEquals(listOf("click 5 5"), executed)
        assertEquals(BrainState.STANDBY, states.last())

        settings = settings.copy(autoStandby = false)
        actionCalls.clear()
        brain.onSpeech("헤이 스카이, 노래 틀어 줘", 50.0, 51.0)
        advanceUntilIdle()
        assertEquals(BrainState.LISTENING, states.last())
        acts = { "standby\nsay \"재즈입니다\"" }
        brain.onSpeech("헤이 스카이, 이거 무슨 노래야", 90.0, 91.0)
        advanceUntilIdle()
        assertEquals("because of the song, not for rest", BrainState.LISTENING, states.last())
    }

    /** Checks that it still listens for the set time from now on, and no longer. */
    private fun TestScope.listensForTheSetTime(brain: SkydiveMobileBrain) {
        assertEquals(BrainState.LISTENING, states.last())
        advanceTimeBy(settings.idleTimeoutS.toLong() * 1000 - 100)
        brain.sleepIfIdle(speaking = false)
        assertEquals(BrainState.LISTENING, states.last())
        advanceTimeBy(200)
        brain.sleepIfIdle(speaking = false)
        assertEquals(BrainState.STANDBY, states.last())
        advanceTimeBy(1000)
        brain.sleepIfIdle(speaking = false)
        assertEquals("it stays asleep", BrainState.STANDBY, states.last())
    }

    @Test
    fun itGoesOnListeningAfterATypedRequest() = runTest {
        settings = settings.copy(wakeEnabled = true)
        acts = { n -> if (n == 1) "click 5 5" else "done \"ok\"" }
        val brain = brain()
        assertEquals(BrainState.STANDBY, states.last())
        brain.onUserUtterance("설정 눌러 줘")
        advanceUntilIdle()
        listensForTheSetTime(brain)
    }

    @Test
    fun itGoesOnListeningWhenTheExpectedSoundDoesNotCome() = runTest {
        settings = settings.copy(wakeEnabled = true, autoStandby = true)
        acts = { n -> if (n == 1) "standby\nclick 5 5" else "done \"열었습니다\"" }
        val brain = brain()
        brain.onSpeech("헤이 스카이, 게임 눌러 줘", 0.0, 1.0)
        advanceUntilIdle()
        listensForTheSetTime(brain)

        // a video that takes its time to load
        actionCalls.clear()
        brain.onSpeech("헤이 스카이, 영상 틀어 줘", 50.0, 51.0)
        advanceUntilIdle()
        assertEquals(BrainState.LISTENING, states.last())
        soundPlays = true
        brain.sleepIfIdle(speaking = true) // the video itself
        assertEquals(BrainState.STANDBY, states.last())
        soundPlays = false
        brain.sleepIfIdle(speaking = false)
        assertEquals("a pause between two songs", BrainState.STANDBY, states.last())
    }

    @Test
    fun itRestsWhenToldTo() = runTest {
        settings = settings.copy(wakeEnabled = true)
        val brain = brain()
        for (auto in listOf(true, false)) for (end in listOf("resting", "쉬고 있을게요")) {
            settings = settings.copy(autoStandby = auto)
            acts = { "standby\ndone \"$end\"" }
            brain.onSpeech("헤이 스카이, 이제 쉬어", 0.0, 1.0)
            advanceUntilIdle()
            assertEquals("$end, switch: $auto", BrainState.STANDBY, states.last())
        }
        actionCalls.clear()
        acts = { n -> if (n == 1) "click 5 5" else "standby\ndone \"완료\"" }
        brain.onSpeech("헤이 스카이, 설정 눌러 줘", 50.0, 51.0)
        advanceUntilIdle()
        assertEquals("it did something, so this was no rest", BrainState.LISTENING, states.last())
    }

    @Test
    fun aWayThatWorkedIsLearnedAndShownNextTime() = runTest {
        acts = { n -> listOf("click 1 1", "click 2 2\ntype \"비밀번호12\"", "click 3 3", "done \"ok\"")[n - 1] }
        plans = { """{"task": "야간 모드 켜기", "steps": "설정 > 비밀번호12 > 야간 모드"}""" }
        val brain = brain()
        brain.onUserUtterance("야간 모드 켜 줘")
        advanceUntilIdle()
        val file = folder.root.resolve("task_routes.jsonl")
        val route = TaskRoutes(file).all().single()
        assertEquals("설정 > … > 야간 모드", route.steps)

        actionCalls.clear()
        acts = { n -> if (n == 1) "# route ${route.id}\nclick 9 9" else "done \"ok\"" }
        brain.onUserUtterance("야간 모드 다시 켜 줘")
        advanceUntilIdle()
        assertTrue(route.line in actionCalls[0].second)
        assertTrue("Route in use: ${route.line}" in actionCalls[1].second)

        acts = { "click 9 9" }
        brain.onUserUtterance("야간 모드 켜 줘")
        testScheduler.advanceTimeBy(100)
        brain.interrupt()
        advanceUntilIdle()
        assertEquals("it was not in use when stopped", 1, TaskRoutes(file).all().size)
    }

    @Test
    fun lastingRulesSurviveARestartUntilTheUserSaysStop() = runTest {
        settings = settings.copy(keepRequests = true)
        plans = { """{"standing_requests": ["항상 짧게 답하기"]}""" }
        val brain = brain()
        brain.onUserUtterance("앞으로 짧게 답해")
        advanceUntilIdle()
        val restarted = brain()
        actionCalls.clear()
        restarted.onUserUtterance("지금 몇 시야")
        advanceUntilIdle()
        assertTrue("- 항상 짧게 답하기" in actionCalls[0].second)

        restarted.onUserUtterance("그만")
        advanceUntilIdle()
        assertFalse(folder.root.resolve("standing_requests.json").exists())
        plans = { "sorry } { no" } // must not crash
        restarted.onUserUtterance("지금 몇 시야")
        advanceUntilIdle()
        assertNotEquals(BrainState.WORKING, states.last())
    }

    @Test
    fun aNoteIsKnownAfterARestartAndUntilTheUserHasItDeleted() = runTest {
        acts = { "remember \"차 번호는 12가 3456\"\ndone \"saved\"" }
        val brain = brain()
        brain.onUserUtterance("차 번호 12가 3456 기억해")
        advanceUntilIdle()
        assertEquals("shown by the app itself, and only that", listOf("💾 차 번호는 12가 3456"), spoken)
        assertEquals(1, actionCalls.size)
        assertEquals("nothing to check on the screen", 0, plannerCalls.size)
        assertEquals(emptyList<String>(), executed)

        acts = { "click 1 1" }
        brain.onUserUtterance("사진 열어 줘")
        testScheduler.advanceTimeBy(100)
        brain.interrupt()
        advanceUntilIdle()

        acts = { "forget M1\ndone \"saved\"" }
        brain().onUserUtterance("차 번호 잊어")
        advanceUntilIdle()
        assertTrue("stopping a task keeps it", "- M1 차 번호는 12가 3456" in systemPrompts.last())
        assertEquals("🗑️ 차 번호는 12가 3456", spoken.last())
        assertEquals("", SavedNotes(folder.root, FakeCipher()).prompt())
    }

    @Test
    fun theRestOfARequestIsDoneAfterTheNote() = runTest {
        acts = { n -> listOf("remember skill \"아침: 크롬 열기\"", "open_app \"Chrome\"", "done \"열었어요\"")[n - 1] }
        brain().onUserUtterance("이걸 스킬로 저장하고 크롬 열어 줘")
        advanceUntilIdle()
        assertTrue("`remember skill \"아침: 크롬 열기\"` -> ok" in actionCalls[1].second)
        assertEquals(listOf("open_app \"Chrome\""), executed)
        assertEquals(listOf("💾 아침: 크롬 열기", "열었어요"), spoken)
    }

    @Test
    fun aNoteThatWasNotSavedIsNeverShownAsSaved() = runTest {
        acts = { "forget M7\ndone \"saved\"" }
        plans = { verdict(plan = "say \\\"그런 기억은 없어요\\\"") }
        brain().onUserUtterance("그거 잊어")
        advanceUntilIdle()
        assertTrue("(there is no M7)` -> FAILED" in plannerCalls.single().second)
        assertEquals(listOf("그런 기억은 없어요"), spoken)

        plans = { verdict(done = true) } // a careless planner
        brain().onUserUtterance("그거 잊어")
        advanceUntilIdle()
        assertEquals("res:${R.string.brain_request_failed}", spoken.last())
    }

    @Test
    fun aPlannerThatKeepsAskingForTheSameNoteIsStopped() = runTest {
        acts = { "remember \"같은 말\"\nescalate \"check\"" }
        plans = { verdict(next = true, plan = "remember it") }
        brain().onUserUtterance("기억해")
        advanceUntilIdle()
        assertEquals(3, plannerCalls.size)
    }

    @Test
    fun aLearnedWayCanBeDeletedToo() = runTest {
        val routes = TaskRoutes(folder.root.resolve("task_routes.jsonl"))
        routes.save("야간 모드 켜기", "설정 > 디스플레이", emptyList(), 10_000)
        acts = { "forget #1\ndone \"saved\"" }
        brain().onUserUtterance("야간 모드 켜는 스킬 지워 줘")
        advanceUntilIdle()
        assertEquals(listOf("🗑️ #1 야간 모드 켜기: 설정 > 디스플레이"), spoken)
        assertTrue(routes.all().isEmpty())
    }

    @Test
    fun notesAreCorrectedInPlaceAndNothingIsLostWhenTheyAreFullOrDamaged() {
        val file = folder.root.resolve("saved_notes.dat")
        val cipher = FakeCipher()
        val notes = SavedNotes(folder.root, cipher)
        val change = ActionParser.parseLine("remember m3 \"M1 말고 \\\"새\\\" 값\"")!!
        assertEquals("M3" to "M1 말고 \"새\" 값", change.noteId to change.text)
        assertEquals("" to "M3 화면", ActionParser.parseLine("remember \"M3 화면\"")!!.let { it.noteId to it.text })
        notes.save("하나")
        notes.save("하나") // said twice
        notes.save("둘")
        notes.save("새 하나", "M1")
        notes.forget("M2")
        notes.save("셋")
        assertTrue(notes.prompt().endsWith("\n- M1 새 하나\n- M3 셋"))
        assertThrows(IllegalArgumentException::class.java) { notes.save("x", "M2") }
        assertThrows(IllegalArgumentException::class.java) { notes.save("가".repeat(501)) }
        assertThrows(IllegalArgumentException::class.java) { for (i in 1..100) notes.save("$i " + "가".repeat(400)) }
        assertTrue("- M1 새 하나" in notes.prompt())
        assertFalse("encrypted", "새 하나" in file.readText())
        val before = file.readText()
        cipher.works = false
        assertThrows(java.io.IOException::class.java) { notes.save("넷") }
        assertEquals("", notes.prompt())
        assertEquals("nothing is lost while the Keystore fails", before, file.readText())
        cipher.works = true
        file.writeText("not json")
        assertThrows(java.io.IOException::class.java) { notes.save("넷") }
        assertEquals("not json", file.readText())
        notes.save("아침: 크롬 열기", "S")
        assertTrue("the other file still works", notes.prompt().endsWith("\n- S1 아침: 크롬 열기"))
    }

    @Test
    fun aFullMemoryIsRelievedByTheModelAndLosesNothing() = runTest {
        val notes = SavedNotes(folder.root, FakeCipher())
        val texts = (0..12).map { "${it}번 사물함은 ${"가나다라마바사아자차"[it % 10]}동에 있음 " + "가".repeat(390) }
        texts.forEach { notes.save(it) }
        notes.save("규칙 " + "나".repeat((16 * 1024 - texts.sumOf { it.toByteArray().size }) / 3 - 5))
        val car = "차 번호는 12가 3456"
        acts = { n -> listOf("remember \"$car\"\ndone \"saved\"", "move_old M1, M2 M99\nremember \"$car\"\ndone \"saved\"")[n - 1] }
        plans = { verdict(next = true, plan = "move_old M1 M2, then remember it") }
        brain().onUserUtterance("차 번호 12가 3456 기억해")
        advanceUntilIdle()
        assertTrue("(the memory is full. First `move_old M1 M2 ...`" in plannerCalls.single().second)
        assertEquals("the user is not told that anything was moved", listOf("💾 $car"), spoken)
        assertTrue(notes.prompt().let { "- M15 $car" in it && "- M1 " !in it && "- M2 " !in it && "- M3 " in it && "Besides these, 2 older facts" in it })
        assertEquals("word for word", listOf("M2 ${texts[1]}", "M1 ${texts[0]}"), notes.findOld("1번 사물함"))
    }

    @Test
    fun olderFactsAreFoundCorrectedAndDeleted() = runTest {
        val cipher = FakeCipher()
        val notes = SavedNotes(folder.root, cipher)
        val file = folder.root.resolve("saved_old_notes.dat")
        notes.save("차 번호는 12가 3456")
        notes.save("여권은 서랍에 있음")
        val live = folder.root.resolve("saved_notes.dat").readText()
        notes.moveOld(setOf("M1", "M2"))
        assertFalse("encrypted", "3456" in file.readText())
        assertTrue("known of even when nothing else is saved", "Besides these, 2 older facts" in notes.prompt() && "3456" !in notes.prompt())

        acts = { n -> listOf("find_old \"자동차 번호\"\nsay \"몰라요\"\ndone \"x\"", "type \"12가 3456\"", "done \"넣었어요\"")[n - 1] }
        brain().onUserUtterance("주차 등록해 줘")
        advanceUntilIdle()
        assertTrue("some may have nothing to do with it: M1 차 번호는 12가 3456 | M2 여권은 서랍에 있음)` -> ok" in actionCalls[1].second)
        assertEquals(listOf("type \"12가 3456\""), executed)
        assertEquals("nothing said before it was found, and the end is told", listOf("넣었어요"), spoken)

        notes.save("차 번호는 34나 5678", "M1")
        assertEquals("M1 차 번호는 34나 5678", notes.findOld("차 번호").first())
        folder.root.resolve("saved_notes.dat").writeText(live) // moving was cut short: both files have them
        assertEquals("the live one counts", emptyList<String>(), notes.findOld("차 번호"))
        assertEquals("차 번호는 12가 3456", notes.forget("M1"))
        assertFalse("M1" in notes.prompt())
        notes.moveOld(setOf("M2"))
        assertEquals("forgotten in both files", listOf("M2 여권은 서랍에 있음"), notes.findOld("차 번호"))

        acts = { "forget ALL_OLDER\ndone \"saved\"" }
        brain().onUserUtterance("다 잊어")
        advanceUntilIdle()
        assertEquals("🗑️ 여권은 서랍에 있음", spoken.last())
        assertEquals("", notes.prompt())

        notes.save("반말로 답하기")
        file.writeText("not json")
        assertThrows(java.io.IOException::class.java) { notes.moveOld(setOf("M3")) }
        assertEquals("not json", file.readText())
        assertEquals("a damaged file does not stop the other one", "반말로 답하기", notes.forget("M3"))
    }

    @Test
    fun anOlderCopyOfAForgottenFactIsNotOverlooked() = runTest {
        val notes = SavedNotes(folder.root, FakeCipher())
        notes.save("차 번호는 12가 3456")
        notes.save("여권은 서랍에 있음")
        notes.moveOld(setOf("M1", "M2"))
        notes.save("차 번호는 34나 5678")
        acts = { n -> listOf("forget M3\ndone \"saved\"", "forget M1\nforget M3\ndone \"saved\"")[n - 1] }
        plans = { verdict(next = true, plan = "forget M1 and M3") }
        brain().onUserUtterance("내 차 번호 잊어")
        advanceUntilIdle()
        assertTrue("may be a copy of it: M1 차 번호는 12가 3456. " in plannerCalls.single().second)
        assertEquals(listOf("🗑️ 차 번호는 12가 3456", "🗑️ 차 번호는 12가 3456\n🗑️ 차 번호는 34나 5678"), spoken)
        assertEquals(listOf("M2 여권은 서랍에 있음"), notes.findOld("차 번호"))

        notes.save("반말로 답하기")
        actionCalls.clear()
        acts = { "forget M4\ndone \"saved\"" }
        brain().onUserUtterance("반말로 하지 마")
        advanceUntilIdle()
        assertEquals("nothing like it among the older facts", "🗑️ 반말로 답하기", spoken.last())
        assertEquals(1, plannerCalls.size)
    }

    private fun manySkills(): SavedNotes = SavedNotes(folder.root, FakeCipher()).apply {
        save("아침 메일: 크롬 열기 > 받은편지함 보기", "S")
        for (i in 1..300) save("작업 $i: 설정 열기 > 메뉴 $i > " + "확인 > ".repeat(20) + "끝", "S")
    }

    @Test
    fun onlyTheStepsOfTheSkillThatARequestNamesAreSent() {
        assertEquals("S" to "아침: 크롬", ActionParser.parseLine("remember skill \"아침: 크롬\"")!!.let { it.noteId to it.text })
        assertEquals("S3" to "아침: 크롬", ActionParser.parseLine("remember s3 \"아침: 크롬\"")!!.let { it.noteId to it.text })
        for (line in listOf("\"아침 메일\": 크롬 열기 > 메일", "\"아침 메일\": \"크롬 열기 > 메일\"", "\"아침 메일: 크롬 열기 > 메일\"")) {
            assertEquals(line, "아침 메일: 크롬 열기 > 메일", ActionParser.parseLine("remember skill $line")!!.text)
        }
        assertEquals("메일: \"받은함\": 열기", ActionParser.parseLine("remember skill \"메일: \\\"받은함\\\": 열기\"")!!.text)
        assertEquals("" to "skill", ActionParser.parseLine("remember \"skill\"")!!.let { it.noteId to it.text })
        val notes = manySkills()
        assertTrue("- S1 아침 메일\n" in notes.prompt("설정 열어 줘"))
        assertFalse("메뉴" in notes.prompt("설정 열어 줘"))
        assertTrue(notes.prompt("아침메일 좀 열어 줘").let { it.endsWith("- S1 아침 메일: 크롬 열기 > 받은편지함 보기") && "- S1 아침 메일\n" !in it && "메뉴" !in it })
        for (bad in listOf("크롬 열기 > 메일", ": 크롬", "https://a.b", "가".repeat(81) + ": 크롬", "아침  메일: 다른 것", "메일: " + "가".repeat(2000))) {
            assertThrows(bad, IllegalArgumentException::class.java) { notes.save(bad, "S") }
        }
        notes.save("포털(https://a.b) 로그인：열기 > 입력", "S")
        assertTrue(notes.prompt().endsWith("- S302 포털(https://a.b) 로그인"))
    }

    @Test
    fun theModelOpensASkillAndThenDoesIt() = runTest {
        manySkills()
        val steps = "- S1 아침 메일: 크롬 열기 > 받은편지함 보기"
        acts = { n -> listOf("say \"볼게요\"\nopen_skill S1\ndone \"ok\"", "open_app \"Chrome\"", "done \"봤어요\"")[n - 1] }
        brain().onUserUtterance("편지 온 거 있나 봐 줘")
        advanceUntilIdle()
        assertFalse(steps in systemPrompts[0])
        assertTrue("for the whole task", steps in systemPrompts[1] && steps in systemPrompts[2])
        assertEquals(listOf("open_app \"Chrome\""), executed)
        assertEquals("the steps are not for the user", listOf("볼게요", "봤어요"), spoken)
        assertEquals(0, plannerCalls.size)

        acts = { "open_skill S999" }
        plans = { verdict() }
        brain().onUserUtterance("편지 온 거 있나 봐 줘")
        advanceUntilIdle()
        assertTrue("(there is no skill S999)` -> FAILED" in plannerCalls.single().second)
    }

    @Test
    fun stepsThatTheModelHasNotSeenAreNeverReplaced() = runTest {
        val notes = manySkills()
        val change = "remember S1 \"편지: 날씨 보기\"\ndone \"saved\""
        acts = { change }
        plans = { verdict() }
        brain().onUserUtterance("편지 보는 거에 날씨도 추가해")
        advanceUntilIdle()
        assertTrue("`open_skill S1` first" in plannerCalls.single().second)
        assertTrue("- S1 아침 메일\n" in notes.prompt())

        actionCalls.clear()
        acts = { n -> if (n == 1) "open_skill S1" else change }
        brain().onUserUtterance("편지 보는 거에 날씨도 추가해")
        advanceUntilIdle()
        assertEquals("💾 편지: 날씨 보기", spoken.last())
    }

    @Test
    fun routesStayWithinTheirSizeAndTheLeastUsedGoFirst() {
        val routes = TaskRoutes(folder.root.resolve("r.jsonl"))
        for (i in 1..20) assertTrue(routes.save("작업 $i", "설정 > 메뉴 $i", emptyList(), 700))
        assertTrue(folder.root.resolve("r.jsonl").length() <= 700)
        val kept = routes.all()
        assertEquals("작업 20", kept.last().task)
        routes.touch(kept.first().id)
        assertEquals(kept.first(), routes.all().last())
        routes.save("작업 21", "설정", emptyList(), 700)
        assertTrue(kept.first() in routes.all())
        assertFalse(routes.save("비밀번호12", "설정", listOf("비밀번호12"), 700))
        assertEquals("작업 21", TaskRoutes.pick(routes.all(), "작업 21 해 줘", 10_000) { it.line }.first().task)
        routes.drop(kept.first().id)
        assertFalse(kept.first() in routes.all())
    }
}
