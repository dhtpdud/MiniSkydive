package ai.miniskydive.app

import ai.miniskydive.app.brain.CalculatorDictation
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class CalculatorDictationTest {

    @Test
    fun arithmeticAsItIsHeard() {
        for ((heard, settled, keys, rest) in listOf( // nearly all of these are what speech recognition made of a voice, see tests/test_calculator.py
            listOf("계산기 1.", "", "1", ""),
            listOf("계산기 열고1터 한.", "", "1", "터한"),
            listOf("계산기 열고 일 더 하기.", "1+", "1+", ""),
            listOf("계산기 열고1 더하기 19320 이 52 곱하기 아.", "1+", "1+19320", "이52곱하기아"),
            listOf("계산기 열고 일 더하기. 1932 빼기. 52 곱하기. 아니 아니. 나누기. 플러스 8941은.", "1+1932-52+", "1+1932-52+8941=", ""),
            listOf("계상기 열고. 1 더하기. 1932 빼기. 52 곱하기. 아 아니, 아니 나누기 플러스 8941는?", "1+1932-52+", "1+1932-52+8941=", ""),
            listOf("1932배기 5시", "1932-", "1932-5", "시"),
            listOf("500배이 32는.", "500-", "500-32=", ""),
            listOf("1932. 애기. 52 곱하기.", "1932-52*", "1932-52*", ""),
            listOf("3.5 곱하기2는.", "3.5*", "3.5*2=", ""),
            listOf("5 만3 000원 더 하기 7500 원은 얼 마야.", "53000+", "53000+7500=", ""),
            listOf("1 억 2 천만 나누기 3 은 얼마 에요.", "120000000/", "120000000/3=", ""),
            listOf("1,932 더하기 천구백삼십이", "1932+", "1932+1932", ""),
            listOf("25 곱하기 아니 더 하기 칠 계산해 줘.", "25+", "25+7=", ""),
            listOf("2 곱하기 3 아니5 곱하기 4는.", "2*5*", "2*5*4=", ""),
            listOf("백 나누기 팔 아니 나누기 사는.", "100/", "100/4=", ""),
            listOf("52 곱하기 아니 53", "52*", "52*", "53"),
            listOf("3 곱하기 마이너스 2", "3*", "3*", "마이너스2"),
            listOf("더하기 5는", "", "", "더하기5는"),
            listOf("오늘 날씨 어때", "", "5", "늘날씨어때"),
            listOf("이 애기는 나중에 하자", "", "2", "애기는나중에하자"),
        )) CalculatorDictation.parse(heard).run { assertEquals(heard, listOf(settled, keys, rest), listOf(this.settled, this.keys, this.rest)) }
        for ((heard, opens) in listOf("계산기 열고" to true, "계상기 열고." to true, "계산 기 켜 줘." to true, "계산기로 1 더하기 2는?" to true, "계산기 켜지 마" to false, "계산기 닫아줘" to false)) {
            assertEquals(heard, opens, CalculatorDictation.parse(heard).opens)
        }
    }

    @Test
    fun theButtonsOfDifferentCalculatorsAreKnown() {
        fun key(id: String, text: String = "", description: String = "") = CalculatorDictation.keyOf(id, text, description)
        val google = "com.google.android.calculator:id/"
        val samsung = "com.sec.android.app.popupcalculator:id/calc_keypad_btn_"
        assertEquals("70+=C.", listOf("digit_7", "digit_0", "op_add", "eq", "clr", "dec_point").map { key(google + it) }.joinToString(""))
        assertEquals("70-=C.", listOf("07", "00", "sub", "equal", "clear", "dot").map { key(samsung + it) }.joinToString(""))
        assertEquals("7*/", listOf("7", "×", "÷").map { key("", it) }.joinToString(""))
        assertEquals("-*C", listOf("빼기", "Multiply", "초기화").map { key("", description = it) }.joinToString(""))
        for ((id, text, description) in listOf(listOf("x:id/btn_00", "00", ""), listOf(google + "del", "", "삭제"), listOf("", "sin", ""), listOf(google + "fun_10pow", "10ˣ", ""))) {
            assertNull(id + text, key(id, text, description))
        }
    }
}
