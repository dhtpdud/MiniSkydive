package ai.miniskydive.app

import ai.miniskydive.app.brain.ActionCommand
import ai.miniskydive.app.brain.AgentSettings
import ai.miniskydive.app.brain.BrainState
import ai.miniskydive.app.brain.ExecutorBridge
import ai.miniskydive.app.brain.Heard
import ai.miniskydive.app.brain.LlmConfig
import ai.miniskydive.app.brain.LlmProfile
import ai.miniskydive.app.brain.LlmTransport
import ai.miniskydive.app.brain.ScreenSnapshot
import ai.miniskydive.app.brain.SkydiveMobileBrain
import ai.miniskydive.app.brain.TaskRoutes
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.json.JSONArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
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
    private var settings = AgentSettings(profiles = listOf(fast, planner), actingId = "fast", planningId = "plan", wakeEnabled = false)

    private val executed = mutableListOf<String>()
    private val spoken = mutableListOf<String>()
    private val states = mutableListOf<BrainState>()
    private val actionCalls = mutableListOf<Pair<LlmConfig, String>>()
    private val plannerCalls = mutableListOf<Pair<LlmConfig, String>>()
    private var acts: (Int) -> String = { "done \"ok\"" }
    private var plans: (String) -> String = { verdict(done = true) }
    private var succeeds = true

    private fun verdict(done: Boolean = false, next: Boolean = false, plan: String = "") =
        """{"task_completed": $done, "should_continue": $next, "next_action_plan": "$plan"}"""

    private val bridge = object : ExecutorBridge {
        override fun getString(resId: Int, vararg formatArgs: Any?) = "res:$resId"
        override suspend fun captureScreen() = ScreenSnapshot(byteArrayOf(1), 576, 1280, 1080, 2400, seq = 1)
        override suspend fun executeAction(cmd: ActionCommand, snapshot: ScreenSnapshot?): Boolean {
            executed += cmd.raw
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

    private val transport = object : LlmTransport {
        private fun last(messages: JSONArray): String {
            val content = messages.getJSONObject(messages.length() - 1).get("content")
            return if (content is JSONArray) content.getJSONObject(0).getString("text") else content.toString()
        }

        override fun streamAction(llm: LlmConfig, messages: JSONArray, onTokenChunk: (String) -> Unit): String {
            actionCalls += llm to last(messages)
            return acts(actionCalls.size).also(onTokenChunk)
        }

        override fun reflect(llm: LlmConfig, messages: JSONArray): String {
            val prompt = last(messages)
            plannerCalls += llm to prompt
            return plans(prompt)
        }

        override fun transcribeWav(settings: AgentSettings, pcm16le: ByteArray, sampleRate: Int, language: String) = ""
        override fun cancelActiveCall() {}
    }

    private fun TestScope.brain(): SkydiveMobileBrain {
        val dispatcher = StandardTestDispatcher(testScheduler)
        return SkydiveMobileBrain(
            bridge, { settings }, transport, scope = TestScope(dispatcher), ioDispatcher = dispatcher,
            dataDir = folder.root, clock = { testScheduler.currentTime / 1000.0 },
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
        assertEquals("every sixth action", 6, plannerCalls.count { "User goal" in it.second })
        assertTrue("the acting model answers at once, the planner thinks", actionCalls.all { it.first.model == "fast" } && plannerCalls.all { it.first.model == "plan" })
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
    fun inDeepModeThePlannerActsItself() = runTest {
        settings = settings.copy(deepMode = true)
        acts = { n -> if (n == 1) "click 7 7" else "done \"ok\"" }
        brain().onUserUtterance("체스 둬 줘")
        advanceUntilIdle()
        assertTrue(actionCalls.all { it.first.model == "plan" && it.first.effort == "high" && "DEEP_ACTION" in it.second })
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
        settings = settings.copy(wakeEnabled = true)
        acts = { n -> if (n == 1) "standby\nclick 5 5" else "done \"틀었습니다\"" }
        val brain = brain()
        assertEquals(BrainState.STANDBY, states.last())
        brain.onSpeech("헤이 스카이, 노래 틀어 줘", 0.0, 1.0)
        advanceUntilIdle()
        assertEquals(listOf("click 5 5"), executed)
        assertEquals(BrainState.STANDBY, states.last())

        settings = settings.copy(autoStandby = false)
        actionCalls.clear()
        brain.onSpeech("헤이 스카이, 노래 틀어 줘", 50.0, 51.0)
        advanceUntilIdle()
        assertEquals(BrainState.LISTENING, states.last())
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
        assertEquals("작업 21", TaskRoutes.pick(routes.all(), "작업 21 해 줘", 10_000).first().task)
        routes.drop(kept.first().id)
        assertFalse(kept.first() in routes.all())
    }
}
