"""Quick actions: a whole request that is one key, one scroll or one place for the window ("다음 탭", "소리 좀 줄여 줘"), done without the AI.

`match_quick_action` knows the words, `aim` looks where it goes, `act` does it. What is not surely such a request, or would do
something else in the program in front, is left to the AI. None of the built-in ones sends or deletes anything.

`pressed_names` and `aim_at` do the same for a control that the user calls by its name ("로그인 눌러 줘").
"""
from __future__ import annotations

import asyncio
import functools
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ..context.saved_notes import is_action, quick_opens
from ..types import ActionCommand, ActionResult, ScreenFrame
from . import risky, uia
from . import windows_executor as win
from .parser import _resolve_instant_target

_BROWSERS = {"chrome.exe", "msedge.exe", "whale.exe", "brave.exe", "opera.exe", "vivaldi.exe", "firefox.exe"}
_LITTLE, _USUAL, _LOT = 0, 1, 2
_SCROLLS = (180, 480, 1200)  # 3, 8 and 20 notches of the wheel, which is the most that one `scroll` turns
_VOLUMES = (2, 5, 12)  # presses, of 2 % each

# The words are compared without spaces and punctuation, because speech recognition puts them anywhere
_LEAD_RE = re.compile(
    r"^(?:어|음(?!소거|악|량)|자|야|그럼|그러면|일단|우선|먼저|지금|빨리|그냥|이제|다시"
    r"|hey|okay|ok|now|please|just|canyou|couldyou|wouldyou|请|帮我|麻烦你?|给我|现在|你?(?:可以|能不能))+")
_POLITE_RE = re.compile(
    r"(?:(?:줘봐|봐줘|줘|주라|주세요|주십시오|줄래|주실래|주겠니|주시겠어|달라|줄수있(?:어|니|나|을까)|주면안(?:돼|될까|되나|되니)"
    r"|부탁(?:해|드려|드립니다)|봐|라)?요?|(?:please|now|forme|thanks|thankyou)+|(?:一下|吧|好吗|可以吗|谢谢|呗|啊)+)$")
_LITTLE_RE = re.compile(r"조금만|좀만|조금|약간|살짝|alittlebit|alittle|abit|slightly|稍微|一点点|一点儿|一点|一些|(?<=[大小高低声])点儿?")
_LOT_RE = re.compile(r"아주많이|많이|한참|쭈욱|쭉|훨씬|확(?!대|인)|alot|很多|大幅")
_FILLER_RE = re.compile(r"좀|더|한번|more|再")

_PAGE = r"(?:(?:스크롤|화면|웹?페이지)(?:을|를|에서)?)?"
_TAB_KO, _TAB_ZH = r"탭(?:(?:으)?로|을|를)?", r"(?:标签页?|选项卡)"
_SOUND_KO, _SOUND_ZH = r"(?:소리|볼륨|음량|사운드)(?:크기)?(?:을|를|이|가)?", r"(?:声音|音量)"
_MEDIA_KO = r"(?:노래|음악|동?영상|비디오|재생)(?:을|를)?"
_WINDOW_KO = r"(?:(?:이|현재|지금)?(?:창|화면)(?:을|를)?)?"
_GO_KO = r"(?:가|넘어가|이동(?:해)?|바꿔|전환(?:해)?|보여|가기)"
_THE = r"(?:the|this|my|current|thecurrent)?"


def _half(ko: str, en: str, zh: str) -> str:
    """The words for one half of the screen. Without "half" a window has to be named and put against the side: "왼쪽으로 옮겨 줘" may
    mean the next monitor, "오른쪽에 붙여 줘" what was copied."""
    window, there = r"(?:이|현재|지금)?창(?:을|를)?", r"(?:에다?가?|으로)?"
    puts = r"(?:붙여(?:놔|놓아)?|놔|놓아|둬|배치(?:해)?|옮겨(?:놔)?|이동(?:해)?|보내|맞춰|정렬(?:해)?|스냅(?:해)?)"
    half = rf"(?:화면(?:의)?)?{ko}(?:의)?(?:절반|반쪽|반){there}"
    return (rf"(?:{window})?{half}(?:{window})?{puts}|{window}{half}|{window}(?:화면(?:의)?)?{ko}{there}(?:붙여(?:놔|놓아)?|정렬(?:해)?|스냅(?:해)?)"
            rf"|snap(?:it|{_THE}window)?(?:to)?(?:the)?{en}(?:half|side)?(?:ofthescreen)?"
            rf"|(?:move|put|place|dock)(?:it|{_THE}window)(?:to|on|onto|in)?(?:the)?{en}half(?:ofthe(?:screen|monitor|display))?"
            rf"|(?:把)?(?:这个|当前)?(?:窗口)?(?:放|移动?|贴|靠)(?:到|在)?(?:屏幕)?(?:的)?{zh}半(?:边|屏|侧)|(?:窗口)?{zh}半屏")



# What it does, in which programs, and the words for it. A program that is not named might do something else at these keys
_BUILT_IN: tuple[tuple[str, str, str], ...] = (
    ("scroll down", "",
     rf"{_PAGE}(?:아래|밑)(?:쪽)?으?로(?:스크롤|(?:스크롤을?)?(?:내려(?:가)?|내리기|이동(?:해)?|가|해))?"
     r"|(?:스크롤|화면|웹?페이지)(?:을|를)?(?:내려(?:가)?|내리기)|(?:스크롤|페이지)다운|스크롤다운해"
     r"|(?:scroll|page|go)down(?:again|thepage)?|scroll(?:it|thepage)down"
     r"|(?:页面|屏幕|网页)?(?:向下|往下)(?:滚动|滚|翻页?|滑动?|拉)?(?:页面|屏幕|网页)?|下滑|下翻"),
    ("scroll up", "",  # "위로해 줘" asks for comfort
     rf"{_PAGE}위(?:쪽)?으?로(?:스크롤(?:해)?|(?:스크롤을?)?(?:올려|올라가|올리기|이동(?:해)?|가))?"
     r"|(?:스크롤|화면)(?:을|를)?(?:올려|올라가|올리기)|(?:스크롤|페이지)업|스크롤업해"
     r"|(?:scroll|page|go)up(?:again|thepage)?|scroll(?:it|thepage|back)up"
     r"|(?:页面|屏幕|网页)?(?:向上|往上)(?:滚动|滚|翻页?|滑动?|拉)?(?:页面|屏幕|网页)?|上滑|上翻"),
    ("press ctrl+home", "",
     rf"{_PAGE}(?:맨|제일|가장|완전)(?:위|처음|꼭대기)(?:쪽)?(?:으?로|까지)?(?:스크롤(?:해)?|올려|올라가|이동(?:해)?|가)?|(?:위로)?끝까지(?:올려|올라가)"
     r"|(?:scroll|go|jump|back|goback)(?:allthewayup|to(?:the)?(?:very)?top(?:of(?:the|this)?page)?)"
     r"|(?:滚动?|滑动?|翻|回|跳|去)?到?(?:页面|网页)?(?:的)?(?:最上面|最?顶部|最?顶端)"),
    ("press ctrl+end", "",
     rf"{_PAGE}(?:맨|제일|가장|완전)(?:아래|밑|끝)(?:쪽)?(?:으?로|까지)?(?:스크롤(?:해)?|내려(?:가)?|이동(?:해)?|가)?|(?:아래로|밑으로)?끝까지(?:스크롤(?:해)?|내려(?:가)?)"
     r"|(?:scroll|go|jump)(?:allthewaydown|to(?:the)?(?:very)?bottom(?:of(?:the|this)?page)?)"
     r"|(?:滚动?|滑动?|翻|跳|去)?到?(?:页面|网页)?(?:的)?(?:最下面|最?底部|最?底端)"),
    ("press ctrl+tab", "tabs",
     rf"(?:다음|오른쪽|옆에?|뒤)(?:에)?{_TAB_KO}(?:{_GO_KO}|넘겨|열어)?|탭(?:을|를)?넘겨"
     rf"|(?:goto|switchto|open)?(?:the)?nexttab|(?:切换?到|打开|去|转到)?下一?个{_TAB_ZH}"),
    ("press ctrl+shift+tab", "tabs",
     rf"(?:이전|왼쪽|앞|전)(?:에)?{_TAB_KO}(?:{_GO_KO}|돌아가)?"
     rf"|(?:goto|switchto|gobackto)?(?:the)?prev(?:ious)?tab|(?:切换?到|去|转到|回到)?上一?个{_TAB_ZH}"),
    ("press ctrl+t", "tabs",
     r"(?:새|새로운)탭(?:을|를)?(?:하나만?)?(?:열어|열기|띄워|만들어|추가(?:해)?|켜)?|탭(?:을|를)?(?:하나|새로|새로하나)(?:열어|띄워|추가(?:해)?)"
     rf"|(?:(?:open|create)(?:a|another)?)?newtab|open(?:a|another)tab|(?:打开|新建|新开|开)?(?:一?个)?新(?:的)?{_TAB_ZH}|(?:新建|新开)(?:一个)?{_TAB_ZH}"),
    ("press ctrl+w", "tabs",
     rf"(?:이|현재|지금)?탭(?:을|를)?(?:닫아|닫기|꺼)|close{_THE}tab|(?:关闭|关掉)(?:这个|当前)?{_TAB_ZH}"),
    ("press ctrl+shift+t", "web",
     r"(?:방금|아까|마지막(?:에|으로)?)?(?:닫은|닫힌|닫았던|꺼진)탭(?:을|를)?(?:다시)?(?:열어|띄워|살려|복구(?:해)?|복원(?:해)?)"
     r"|탭(?:을|를)?(?:다시(?:열어|살려)|복구(?:해)?|복원(?:해)?)"
     r"|(?:reopen|restore|bringback)(?:the|that|my)?(?:last|closed|lastclosed)?tab"
     rf"|(?:重新打开|恢复)(?:刚才|刚刚)?(?:关闭|关掉)的{_TAB_ZH}"),
    ("press alt+left", "tabs",
     r"뒤로(?:가|돌아가|이동(?:해)?|가기(?:버튼)?(?:을|를)?(?:눌러|해)?)?|이전(?:페이지|화면)(?:으?로(?:가|돌아가|이동(?:해)?)?)?"
     r"|(?:go)?back(?:a|one)page|(?:go)?back(?:tothepreviouspage)?|后退|返回(?:上一页)?|回到上一页"),
    ("press alt+right", "tabs",
     r"앞으로(?:가|이동해|가기(?:버튼)?(?:을|를)?(?:눌러|해)?)|goforward(?:(?:a|one)page)?|前进"),
    ("press f5", "tabs",
     r"(?:이?(?:페이지|화면|탭)(?:을|를)?)?(?:새로고침(?:을|를)?(?:해|하기|눌러)?|리로드(?:해)?)|(?:페이지|화면)(?:을|를)?다시(?:불러와|로드해|로딩해)"
     rf"|(?:refresh|reload)(?:{_THE}(?:page|tab))?|刷新(?:页面|网页|这个页面)?"),
    ("press volume_up", "",
     rf"{_SOUND_KO}(?:키워|키우기|높여|높이기|올려|크게(?:해)?|업(?:해)?)"
     r"|(?:turn)?(?:the)?(?:volume|sound)up|turnup(?:the)?(?:volume|sound)|(?:raise|increase)(?:the)?volume|louder"
     rf"|(?:把)?{_SOUND_ZH}(?:调|开|弄)?(?:大|高)|(?:调|增)(?:大|高|加){_SOUND_ZH}|大声"),
    ("press volume_down", "",
     rf"{_SOUND_KO}(?:줄여|줄이기|낮춰|낮추기|내려|작게(?:해)?|다운(?:해)?)"
     r"|(?:turn)?(?:the)?(?:volume|sound)down|turndown(?:the)?(?:volume|sound)|(?:lower|decrease|reduce)(?:the)?volume|quieter"
     rf"|(?:把)?{_SOUND_ZH}(?:调|开|关|弄)?(?:小|低)|(?:调小|调低|降低|减小){_SOUND_ZH}|小声"),
    ("press volume_mute", "",
     rf"음소거(?:를)?(?:해|하기|켜|눌러)?|{_SOUND_KO}(?:꺼|끄기|음소거(?:해)?)|무음(?:으로)?(?:해|바꿔)?"
     r"|mute(?:it|(?:the)?(?:sound|volume|audio))?|静音"),
    ("press play_pause", "",
     rf"(?:{_MEDIA_KO})?(?:일시정지|일시중지|일시멈춤)(?:를)?(?:해|눌러)?|{_MEDIA_KO}(?:잠깐|잠시)?(?:멈춰|정지(?:해)?|중지(?:해)?)"
     r"|(?:playpause|pause)(?:it|(?:the|this)?(?:music|song|video|playback))?|暂停(?:播放|音乐|视频|歌曲)?"),
    ("play", "",
     r"(?:이어서|계속)?재생(?:해|하기)?|(?:노래|음악|동?영상|비디오)(?:을|를)?(?:다시|이어서|계속)(?:재생(?:해)?|틀어)"
     r"|play|(?:resume|unpause)(?:it|(?:the|this)?(?:music|song|video|playback))?|(?:继续)?播放"),
    ("press media_next", "",
     r"다음(?:곡|노래|음악|트랙)(?:으?로|을|를)?(?:틀어|재생(?:해)?|넘겨|넘어가|가|바꿔|들려)?|이?(?:곡|노래)(?:을|를)?(?:넘겨|스킵(?:해)?)"
     r"|(?:play|skipto|goto)?(?:the)?next(?:song|track)|skip(?:this)?(?:song|track)|(?:播放|切换?到|换)?下一?(?:首|曲)(?:歌曲?)?|换一首(?:歌曲?)?|切歌"),
    ("press media_prev", "",
     r"(?:이전|전)(?:곡|노래|음악|트랙)(?:으?로|을|를)?(?:틀어|재생(?:해)?|돌아가|가|바꿔|들려)?"
     r"|(?:play|goto|gobackto)?(?:the)?previous(?:song|track)|(?:播放|切换?到|换|回到)?上一?(?:首|曲)(?:歌曲?)?"),
    ("press win+d", "",
     r"바탕화면(?:을|를|으로)?(?:보여|보기|나가|가|이동(?:해)?)|(?:모든창|창(?:을|를)?(?:다|전부|모두))(?:을|를)?(?:최소화(?:해)?|내려)"
     r"|show(?:me)?(?:the|my)?desktop|gotothedesktop|minimi[sz]e(?:allwindows|all|everything)|(?:显示|回到|返回)桌面"),
    ("minimize", "",
     rf"{_WINDOW_KO}최소화(?:해)?|이?창(?:을|를)?내려|minimi[sz]e(?:it|{_THE}window)?|最小化(?:这个|当前)?(?:窗口)?|(?:把)?(?:这个|当前)?窗口最小化"),
    ("maximize", "",
     rf"{_WINDOW_KO}최대화(?:해)?|maximi[sz]e(?:it|{_THE}window)?|最大化(?:这个|当前)?(?:窗口)?|(?:把)?(?:这个|当前)?窗口最大化"),
    ("left half", "", _half("(?:왼쪽|좌측)", "left", "左")),
    ("right half", "", _half("(?:오른쪽|우측)", "right", "右")),
    ("press ctrl+c", "no terminal",  # there it stops what is running
     r"(?:선택(?:한|된)(?:거|걸|것|글|부분|내용|텍스트)(?:을|를)?)?복사(?:를)?(?:해|하기)?|copy(?:(?:the)?(?:selection|selectedtext))?|复制(?:选中的?(?:内容|文字|文本)?)?"),
    ("press ctrl+v", "", r"붙여(?:넣어|넣기(?:해)?)|paste(?:it)?(?:here)?|粘贴"),
    ("press ctrl+a", "", r"(?:전체|모두|전부|다)선택(?:을)?(?:해|하기)?|select(?:all|everything)|全选"),
    ("press ctrl+=", "web",
     r"(?:(?:화면|페이지|글씨|글자)(?:을|를)?)?(?:확대(?:해)?|줌인(?:해)?)|(?:글씨|글자)(?:를)?(?:키워|크게(?:해)?)|zoomin|放大(?:页面|网页)?"),
    ("press ctrl+-", "web",
     r"(?:(?:화면|페이지|글씨|글자)(?:을|를)?)?(?:축소(?:해)?|줌아웃(?:해)?)|(?:글씨|글자)(?:를)?(?:줄여|작게(?:해)?)|zoomout|缩小(?:页面|网页)?"),
    ("press ctrl+0", "web",
     r"(?:확대|축소|배율|줌)(?:비율|배율)?(?:을|를)?(?:초기화(?:해)?|원래대로(?:해|돌려)?|리셋(?:해)?)|원래(?:크기|배율)로(?:해|돌려|돌아가)?"
     r"|reset(?:the)?zoom|zoomreset|(?:恢复|重置)(?:默认)?缩放|恢复默认大小"),
)
_BUILT_IN_RES = tuple((do, where, re.compile(words)) for do, where, words in _BUILT_IN)
_LONGEST = 60  # letters: nobody asks for a key in more than that

_SHIFT, _CTRL, _ALT, _WIN = 0x10, 0x11, 0x12, 0x5B
_NEVER = {0x08, 0x0D, 0x1B, 0x2E}  # Backspace, Enter, Esc, Delete
_NOT_WITH_CTRL = {ord(key) for key in "DQXYZ"}  # delete a file, quit, cut, redo, undo

# What the AI would press for what is done to a window. The keys themselves also restore and snap, by what was pressed before
_WINDOW_KEYS = {"minimize": "down", "maximize": "up", "left half": "left", "right half": "right"}
_PAGE_S = 0.8  # until a browser tells what is on its page
_NEAR_PX = 24  # so far a window may miss its place: a console only takes whole letters

# "로그인 버튼 좀 눌러 줘": the name, and the word that may be a key as well
_PRESS_RES = tuple(map(re.compile, (
    r"(?P<name>.+?)(?:좀|한번)?(?:(?P<key>눌러)|클릭(?:해)?)",
    r"(?:please|now|okay|ok|hey|(?:can|could|would)you)*(?:click(?:on)?|(?P<key>press))(?:the)?(?P<name>.+)",
    r"(?:请|帮我|麻烦你?|给我)*(?:点击|单击|点|(?P<key>按))(?:一下)?(?P<name>.+)")))
# Not "탭": "유튜브 탭" is no link to YouTube
_AFTER_NAME = tuple(map(re.compile, (r"(?:을|를)$", r"(?:버튼|링크|메뉴|아이콘|button|link|menu|icon|按钮|链接|菜单|图标)$")))
_KEY_RE = re.compile(r"(?:엔터|스페이스바?|탭|백스페이스|딜리트|回车|空格)(?:키)?")
_PRESSED = {"button", "link", "menuitem", "tab", "checkbox", "radio"}
# They may lose what is open, or a place in a chat, and "Close" may be the X of the window. "오른쪽 클릭" is one with the other button
_UNCLEAR_RE = re.compile(r"닫기|종료|끝내기|나가기|.+취소(?:하기)?|close|exit|quit|关闭|退出|오른쪽|왼쪽|더블|right|left|右键?|左键?")


@dataclass(frozen=True)
class Wish:
    """`do`: "press ctrl+tab" or "scroll 480", as the user's own ones are saved, or one of `_WINDOW_KEYS`."""

    do: str
    where: str = ""  # "tabs", "web", "no terminal": in what kind of program, "" = anywhere
    audible: bool = False  # something plays after it, as far as one can tell

    @property
    def keys(self) -> list[str]:
        return self.do.partition(" ")[2].split("+") if self.do.startswith("press ") else []

    @property
    def vks(self) -> set[int | None]:
        return {win.resolve_windows_vk(key, in_combo=len(self.keys) > 1) for key in self.keys}

    @property
    def is_sound(self) -> bool:
        """Volume and media keys: Windows itself takes them, whatever has the focus."""
        return bool(self.keys) and self.vks <= win.SOUND_COMMANDS.keys()


@dataclass(frozen=True)
class Quick:
    """A `Wish` with the place where it is to be done."""

    cmd: ActionCommand
    frame: ScreenFrame | None = None  # what the X Y of a scroll or click are on
    window: int = 0  # it is done to this one, 0 = to none
    show: str = ""  # one of `_WINDOW_KEYS`
    audible: bool = False


def _compact(text: str) -> str:
    return "".join(re.findall(r"\w", text)).casefold()


def _bare(said: str) -> str:
    """Without what only makes a request polite. `said` is compact."""
    return _POLITE_RE.sub("", _LEAD_RE.sub("", said), count=1)


def is_little(text: str) -> bool:
    return bool(_LITTLE_RE.search(_compact(text)))


def match_quick_action(text: str, *, target: str | None = None, taught: bool = True) -> Wish | None:
    """What `text` asks for, if that is one key or one scroll and nothing else. `taught`: also by the names the user has given."""
    said = _compact(text)
    if not 0 < len(said) <= _LONGEST or _resolve_instant_target(target) != "windows":
        return None
    if taught and (own := _by_own_name(said)):
        return own
    once = re.fullmatch(r"(.{2,}?)\1*", said)  # "아래로 아래로"
    times = len(said) // len(once[1]) if once else 1
    said = _bare(once[1] if once else said)
    little, lot = _LITTLE_RE.search(said), _LOT_RE.search(said)
    said = _FILLER_RE.sub("", _LOT_RE.sub("", _LITTLE_RE.sub("", said)))
    do, where = next(((do, where) for do, where, words in _BUILT_IN_RES if words.fullmatch(said)), ("", ""))
    amount = _LITTLE if little else _LOT if lot else _USUAL
    if do.startswith("scroll "):
        return Wish(f"scroll {'-' if do.endswith('up') else ''}{min(_SCROLLS[amount] * times, _SCROLLS[_LOT])}")
    if do in ("press volume_up", "press volume_down"):  # held down, as it were: the key goes down that often before it comes up
        return Wish("press " + "+".join([do.partition(" ")[2]] * min(_VOLUMES[amount] * times, 25)), audible=True)
    if not do or little or lot or times > 1:
        return None
    if do == "play":
        return Wish("press play_pause", audible=True)
    return Wish(do, where, audible=do in ("press media_next", "press media_prev"))


def _spoken(name: str) -> str:
    """A name as far as it can be heard. Other signs count: "+1" is not "1". The letter in "저장(S)" is for the keyboard."""
    return re.sub(r"\(\w\)|[\s.,!?…·。，！？、'\"“”‘’]", "", name).casefold()


def pressed_names(text: str, *, target: str | None = None) -> set[str]:
    """The names that `text` may mean if all it asks for is to press one control, empty = it asks for something else.

    With and without the words that may only go with a name: there is a "더보기 버튼", and a "다시 시도".
    """
    if len(_compact(text)) > _LONGEST or _resolve_instant_target(target) != "windows":
        return set()
    names, words = set(), text.split()
    while words:
        said = _spoken("".join(words))
        for whole in {said, _POLITE_RE.sub("", said, count=1)}:
            if not (asked := next(filter(None, (words_re.fullmatch(whole) for words_re in _PRESS_RES)), None)):
                continue
            name = asked["name"]
            these = {name, *(name := after.sub("", name) for after in _AFTER_NAME)}
            if asked["key"] and any(_KEY_RE.fullmatch(x) or win.resolve_windows_vk(x) is not None for x in these):
                return set()  # "엔터" is a page of Naver, too
            names |= these
        if not _LEAD_RE.fullmatch(_compact(words.pop(0))):
            break
    return names - {""}


def _by_own_name(said: str) -> Wish | None:
    # The longest first: "더 아래로" may be another name than "아래로"
    names = sorted(((_compact(name), target) for name, target in quick_opens().items() if is_action(target)), key=lambda own: -len(own[0]))
    for name, target in names:
        if name == said:  # as it was saved, even if that is only "다시" or "now"
            return Wish(target)
    said = _bare(said)
    for name, target in names:
        name = _bare(name) or name
        words = said if _FILLER_RE.search(name) else _FILLER_RE.sub("", said)
        if re.fullmatch(re.escape(name) + r"(?:으?로|을|를)?(?:키|버튼)?(?:을|를)?(?:해|눌러|가|실행(?:해)?)?", words):
            return Wish(target)
    return None


def taught_action(what: str) -> str:
    """The target of `quick_open "NAME" what` if that is a key or a scroll, as it is saved, "" = it is something else.

    Raises ValueError with what the model can do about it.
    """
    what = " ".join(what.split())
    verb, _, rest = what.lower().partition(" ")
    if verb == "scroll" and (amounts := re.fullmatch(r"(?:-?\d+ -?\d+ 0 )?(-?\d{1,5})", rest)):
        if not 0 < abs(pixels := int(amounts[1])) <= 5000:
            raise ValueError("a scroll is `scroll 600`, or `scroll -600` for up")
        return f"scroll {pixels}"
    if verb not in ("press", "hotkey", "scroll") or not rest:
        return ""
    keys = [key.strip() for key in rest.replace("++", "+=").split("+")]
    vks = {win.resolve_windows_vk(key, in_combo=len(keys) > 1) for key in keys}
    if verb == "scroll" or None in vks:
        raise ValueError("after the name only one key or key combination like `press ctrl+tab`, or `scroll 600` (down; up is `scroll -600`)")
    types = {vk for vk in vks if vk in (0x09, 0x20) or 0x30 <= vk <= 0x5A or 0xBA <= vk <= 0xDE}  # type: ignore[operator]
    if vks & _NEVER or _CTRL in vks and vks & _NOT_WITH_CTRL or 0x73 in vks and vks & {_ALT, _CTRL} or {_CTRL, _SHIFT, 0x57} <= vks:
        raise ValueError("no name for a key that sends, deletes, undoes, quits or closes something: do that yourself each time it is asked for")
    if types and not vks & {_CTRL, _WIN} and vks != {_ALT, 0x09}:
        raise ValueError("no name for a key that only types something or presses a button, without Ctrl or the Windows key")
    return "press " + "+".join(keys)


@functools.cache
def _desk() -> Any:
    from ..agent_screen.shared import UsersDesk  # not above: it imports the parser and the executor

    return UsersDesk()


def users_window() -> Any:
    """The window the user works in, also while they type into MiniSkydive's bar. None = none, for example the bare desktop."""
    front = uia.front_window()
    return next((x for x in _desk().windows() if x.handle == front), None) if front else None


def is_terminal(window: Any) -> bool:
    return _desk().program(window.pid).removesuffix(".exe") in risky._TERMINALS or risky.is_console(window.handle)


def _suits(where: str, window: Any) -> bool:
    if where == "no terminal":
        return not is_terminal(window)
    program = _desk().program(window.pid)
    return not where or program in _BROWSERS or where == "tabs" and program == "explorer.exe"


def aim(wish: Wish, coord_space: str) -> Quick | None:
    """Where to do it. None = it is not known what it would do there, so that is for the AI to see."""
    press = ActionCommand("press", {"keys": wish.keys}, wish.do)
    if wish.is_sound:
        return Quick(press, audible=wish.audible)
    window = users_window()
    if window is None and _WIN in wish.vks:
        return Quick(press)
    if window is None or not _suits(wish.where, window):
        return None
    if wish.do in _WINDOW_KEYS:
        args: dict[str, Any] = {"keys": ["win", _WINDOW_KEYS[wish.do]]}
        above = next((x for x in _desk().windows() if x.handle == window.parent), window)  # of a dialog
        if wish.do.endswith(" half"):
            if not _desk().resizes(above.handle):
                return None
            left, top, right, bottom = above.rect
            x, y, end, low = win.windows_monitor_at((left + right) // 2, (top + bottom) // 2).work
            middle = (x + end) // 2
            # Also for `undo.py`: Windows itself does not know that this window has another place
            args |= {"window": above.handle, "was": above.rect, "maximized": _desk().maximized(above.handle),
                     "to": (x, y, middle, low) if wish.do == "left half" else (middle, y, end, low)}
        return Quick(ActionCommand("press", args, "press " + "+".join(args["keys"])), window=above.handle, show=wish.do)
    if wish.keys:
        return Quick(press, window=window.handle)
    left, top, right, bottom = window.rect
    middle = (left + right) // 2, (top + bottom) // 2
    spots = [_desk().pointer(), middle, *((left + (right - left) * i // 4, top + (bottom - top) * j // 4) for j in (1, 3) for i in (1, 3))]
    x, y = next((spot for spot in spots if _desk().at(*spot) == window.handle), middle)  # something may cover its middle
    frame = _picture(x, y)
    ox, oy, w, h = frame.bounds  # type: ignore[misc]
    wide, high = (frame.width - 1, frame.height - 1) if coord_space == "pixel" else (1000, 1000)
    at = {"x": round((x - ox) / (w - 1) * wide), "y": round((y - oy) / (h - 1) * high), "dx": 0, "dy": int(wish.do.split()[1])}
    return Quick(ActionCommand("scroll", at, "scroll " + " ".join(map(str, at.values()))), frame, window.handle)


def is_at(rect: tuple[int, ...], place: tuple[int, ...]) -> bool:
    return all(abs(a - b) <= _NEAR_PX for a, b in zip(rect, place))


def _picture(x: int, y: int) -> ScreenFrame:
    """Of the monitor at this place, without its pixels. About the size the model sees, as it finds the command among its own."""
    bounds = win.windows_monitor_at(x, y).bounds
    return ScreenFrame(b"", 1000, max(2, 1000 * bounds[3] // bounds[2]), bounds=bounds)


def _tells_its_page(window: int) -> bool:
    """A browser that was not asked for a while tells only of its toolbar at first, where a name may be the only one of its kind."""
    until = time.monotonic() + _PAGE_S
    while risky._tells_later(window) and not any(c.kind == "text" for c in uia.typed(window) or ()):
        if time.monotonic() > until:
            return False
        time.sleep(0.05)
    return True


def aim_at(names: set[str], coord_space: str) -> Quick | None:
    """A click on the only control of the user's window that has one of `names`. None = there is no such one, or more than one, or it
    is not plain what it does: a neighbour is never pressed instead, that is for the AI to see."""
    from ..agent.controls import READ_S, find, in_picture, label, useful  # not above: the runtime imports this

    window = users_window()
    if window is None or not _tells_its_page(window.handle):
        return None
    found = uia.read(window.handle, budget_s=READ_S)
    if found is None or isinstance(found, uia.Part):  # another one may be missing
        return None
    there = useful(found, {w.handle: w.bounds for w in uia.visible_windows()})
    alike = [c for c in [*there, *(c for c in found if not c.enabled)] if _spoken(c.name) in names]
    if len(alike) != 1 or not alike[0].enabled or alike[0].kind not in _PRESSED:
        return None
    name = alike[0].name
    if risky.of_name(name, typed=True) or risky.agrees(name) and _spoken(name) != "signin" or _UNCLEAR_RE.fullmatch(_spoken(name)):
        return None  # shortcut: "확인" too, as it says yes to whatever is asked there, and nobody has read that
    here = find(alike[0], lambda _: True)
    if isinstance(here, str) or here.bounds != alike[0].bounds:  # covered, or still on the move
        return None
    frame = _picture(*here.center)
    point = in_picture(here, frame, coord_space)
    if isinstance(point, str):
        return None
    return Quick(ActionCommand("click", {"x": point[0], "y": point[1]}, f'click "{label(name)}"'), frame, window.handle)


Execute = Callable[[ActionCommand, "ScreenFrame | None"], Awaitable[ActionResult]]


async def act(quick: Quick, execute: Execute, *, dry_run: bool = False) -> ActionResult:
    cmd = quick.cmd
    if quick.audible:  # the AI does so too, or what the microphone hears of it would pass for the user
        await execute(ActionCommand("standby", {}, "standby"), None)
    if quick.window and not dry_run:
        try:
            if "to" in cmd.args:
                if is_at(await asyncio.to_thread(_desk().place, quick.window, cmd.args["to"]), cmd.args["to"]):
                    return ActionResult(command=cmd)
                await asyncio.to_thread(_desk().put_back, quick.window, cmd.args["was"], cmd.args["maximized"])
                return ActionResult(command=cmd, ok=False, error="the window does not become that small, so it is where it was")
            if quick.show:
                done = await asyncio.to_thread(_desk().show, quick.window, quick.show)
                return ActionResult(command=cmd, ok=done, error=None if done else f"the window does not {quick.show}")
            if cmd.verb == "press":  # MiniSkydive's own bar has them if the user has typed there. The wheel needs no focus
                await asyncio.to_thread(_desk().front, quick.window)
        except RuntimeError as exc:
            return ActionResult(command=cmd, ok=False, error=f"nothing was pressed: {exc}")
    return await execute(cmd, quick.frame)
