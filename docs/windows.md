# MiniSkydive for Windows 10/11 (x64)

MiniSkydive runs natively on Windows 10 & Windows 11 (x64) with a lightweight native floating companion bar, a click-through full-screen ink, caption & **Virtual AI Cursor** overlay (`WS_EX_LAYERED | WS_EX_TRANSPARENT`, visible in OBS display capture and screen sharing unless turned off in Settings → General, always left out of the agent's own screenshots), Per-Monitor DPI Awareness v2, Win32 `SendInput` Unicode/CJK injection, full-duplex **OpenAI Realtime** & **Google Gemini Live** WebSocket streaming (Clash / v2rayN System Proxy compatible), and built-in local `SenseVoice-Small int8` streaming speech recognition.

The agent can also place text anywhere on the screen, next to what it is about, instead of always answering above the bar. Ask for the look you want (“show it huge in the center, gold with a glow”): font, size, weight, italic/underline/strike, letter spacing, alignment, rotation, opacity, color or gradient, outline, shadow, glow, background plate, entry animation, and how long it stays. Text and drawings can last up to ten minutes, or stay until you remove them (“keep it there permanently”): ask the agent to clear the screen, or press **Clear ink** in the pen drawer. New requests and Stop leave them alone; quitting the app does not.

It draws on the screen with a full set of art tools: pen, marker, pencil, charcoal, crayon, brush, oil, calligraphy, neon, highlighter, watercolor, and airbrush, each with its own texture and transparency. Shapes can be filled, and any stroke can take a gradient and an opacity. Ask for a simple mark (“highlight this sentence”) or a whole picture (“paint a sunset over the mountains in oil”); say “clear ink” to remove it. These textures are drawn on Windows only: macOS shows the same commands as plain pen and marker outlines, and the Linux and Android apps do not have the art tools.

**Several monitors.** Drag the floating bar by its handle to any monitor, like an ordinary window. The agent sees the monitor that the bar is on, so its screenshots stay as small as with a single one. When a request is about another monitor (“what is on my second screen?”), or what it needs is not there, it takes a screenshot of that one and works on it until the task is done. When several tasks run at once, each sees the monitor with its own window, and can look at another one too. Clicks, text and drawings reach every monitor. Between requests it watches only the monitor with the bar, and so do **OpenAI Realtime** and **Gemini Live** at all times: drag the bar to the monitor they should see.

**Replies that are too long.** Every model has a limit for the length of one reply, and its thinking counts too. If a reply is cut off there, the agent never carries out the unfinished command at its end, so half a text is not typed and half a plan is not followed: it goes on from there with its next reply. If not even one command was whole, the model is asked once more for a shorter reply, and if that is cut off as well, the task ends and tells you why. If you see that message often, choose a lower **Effort** in the model profile or another model. This does not cover realtime models.

## Option 1 · Standalone Installer (`.exe`)

1. Download [**`MiniSkydive-Windows-x64-Setup.exe`**](https://github.com/MiG-NJU/MiniSkydive/releases/latest/download/MiniSkydive-Windows-x64-Setup.exe) (or portable [**`MiniSkydive-Windows-x64.zip`**](https://github.com/MiG-NJU/MiniSkydive/releases/latest/download/MiniSkydive-Windows-x64.zip)) from [GitHub Releases](https://github.com/MiG-NJU/MiniSkydive/releases/latest).
2. Double-click **`MiniSkydive-Windows-x64-Setup.exe`**:
   - Extracts to `%LOCALAPPDATA%\Programs\MiniSkydive` and creates a **MiniSkydive** shortcut on your Desktop & Start Menu.
   - Automatically bootstraps an isolated Python 3.12 runtime on first launch (even if Python is not installed) and pre-bundles offline `silero_vad.onnx` & `SenseVoice-Small int8`.
   - Launches the windowless native `MiniSkydive.exe` GUI floating bar.
3. Point at the status pill at the bottom of the screen to open the Floating Bar (it folds back when you move away, or once you click elsewhere if you were typing; drag the two-line handle to move it), then click **`⚙`**:
   - Choose **`HTTP VLM`**, **`OpenAI Realtime`** (auto-fills `wss://api.openai.com/v1/realtime` & `gpt-4o-realtime-preview`), or **`Gemini Live`** (auto-fills `BidiGenerateContent` & `gemini-2.0-flash-live-001`), and enter your API Key.
   - Toggle **`↖ Virtual AI Cursor ON / OFF`** to show or hide the smooth click-through AI pointer indicator.
   - Set **`Capture max edge`** (640–3840) and **`Capture JPEG quality`** (30–95) for screen frames — the same values live in `config.toml`'s `[agent] watch_max_edge` / `jpeg_quality`, and the client re-syncs them from `/v1/config` on every connect/reconnect.
   - Click **`Save & Apply`** — switches protocol/model live without restarting the app.
4. Speak or type commands — hover the status pill while a task runs and click **Stop**, or press **`Esc`** anytime to interrupt, or **`Esc × 2`** to pause 7×24 listening. While no task runs, the same pill offers **Mute** (or **Unmute**) for the microphone.
   - While a task runs, MiniSkydive also transcribes what your PC plays (a game, a video, a call; default output only) and gives the AI the words, the time each sentence began, and the screen at that moment. Both go to your AI model and into the records. It is not taken for your own voice. Muted, nothing is listened to.

## Option 2 · Run from Source on Windows

```bat
git clone https://github.com/MiG-NJU/MiniSkydive.git
cd MiniSkydive
windows\install_windows.bat
windows\start_windows.bat
```


## Agent profiles

A model profile is a brain: a server, a key and a model. An agent is who works with it: it says which models it uses, how they work together and what it may do. **Settings → API & Model** has two separate parts for them:

- **Default agent** is the one you talk to. Only this decides which agent MiniSkydive uses. As it is the one that hands out jobs, these settings are here as well, and they stay when you pick another agent:
  - **Maximum tasks at once**: how many of your requests are worked on at the same time, see below. With 2, up to two. With 1, which is the default, a new request stops what the AI is doing on your screen and takes its place. A shell command that is already at work still runs to its end.
  - **Task manager** (only with 2 tasks or more): the agent that hears what you ask for while a task is running, or several things you ask for at once, and hands them out. With *Automatic*, the default agent's AI picks one of your agents when it is needed. If you delete the agent you chose, or its AI cannot be called, it is Automatic as well.
  - **Maximum sub-agents**: the most sub-agents that may be at work at the same time, for all your tasks together, also while your screen is being worked on, see below; the same one called twice counts as 2. With 0 none is called, and the AI does such work alone, one job after another. 4 or more use far more tokens, and a local model may run out of VRAM.
  - **AI's own screen**: whether the AI may open a screen of its own when an agent needs a mouse and keyboard, instead of taking yours, see below. The AI opens it when it needs it, and you close it.
- **Agent profiles** lists them all. *Normal* and *Deep* are there to start with, and you can add, copy and delete agents, or click one to change it. That does not change the default.

Each agent has:

- **Use it for**: one line on what the agent is good at, such as "quick lookups and price checks". The AI reads it when it hands out jobs, see below.
- **Method**: *Duo* (the action model acts, the planning model plans and checks) or *Solo* (one model plans, acts and checks).
- **Action model** and, in Duo, **Planning model**: the model profiles this agent uses. Without a planning model of its own, the action model plans too.
- **Agent instructions**: your own words for this agent, whichever models it uses. The **Model instructions** in a model profile go with that model instead, in every agent that uses it; where the two disagree, those of the agent win.

### An agent for each job

When the default agent has jobs done in the background, it can call one of your agents for each, going by **Use it for**: one with a light model for a lookup, one with a heavy model for hard work. That agent then works as a sub-agent, with its own method, models and instructions. If it names none, the job is done with the settings of the default agent. Agents with a realtime model are not offered.

If none of your agents fits, the AI can make one for that request from the model profiles you already have. It cannot add servers or keys, and the instructions of your default agent stay in force. Such an agent is gone once MiniSkydive is closed, unless you click **Keep** next to it in the agent profiles.

## Several tasks at once

Set **Maximum tasks at once** to 2 or more. Then you can give MiniSkydive another request while it works on one, and it does not drop the first:

1. The first request is a **task**, and the default agent is its **lead**, unless it asks for several things at once (see 2). A lead can call sub-agents if it finds that this helps, and use and change your memory and skills.
2. If you ask for something while a task is running, or for several unrelated things in one request ("play Gomoku on the left and Snake on the right"), a **task manager** takes charge: the agent you chose for that in the settings. If you chose none, the default agent picks one like itself, or the one of your agent profiles that suits the job better.
3. The task manager opens and arranges windows, and starts a new task for what is new. Each task gets a lead of its own, chosen among your agents or made for it. What only changes or adds to a running task goes to its lead, which carries on with it.
4. Everything you say is heard by the task manager from then on. Once no task is running, the default agent takes your requests again.
5. Each lead tells you its result itself. With several tasks, `[task]` stands before it.

So this works: "plan a trip to Greece", then "meanwhile play Gomoku on the left and Snake on the right", then "make room at the bottom for Word, and write the trip there when it is ready".

- The leads take turns with your one mouse and keyboard, a fraction of a second each, and each works only in its own window. They think at the same time. Games that do not wait, like Snake, are as hard for them as before: the model needs a second or so for each look.
- Web pages open in a new window of your usual browser, so that no task covers another.
- While you type to MiniSkydive, they wait. Windows you had open before are left alone, unless a task is about them.
- `Esc` stops what happens on your screen, and sub-agents go on in the background. **Stop**, `Esc` × 2 or "stop" ends all tasks. "Stop the Snake game", or **Stop** next to it in the task list, ends that one.
- **Maximum tasks at once** in the settings of the default agent says how many run at the same time. Each uses tokens of its own, and what you say meanwhile costs one more model call.
- It needs sub-agents to be possible (see below) and does not work with a realtime model.

## Quick actions without the AI

A whole request that is only one key, one scroll or one place for the window is done at once, without a model: scroll up or down (also “a little” or “a lot”), top or bottom of the page, next, previous, new, close or reopen a tab, back, forward, refresh, volume up or down, mute, play or pause, next or previous track, show the desktop, minimize or maximize the window, put it on the left or right half of its monitor (“이 창 오른쪽 반에 붙여 줘”, “snap left”), copy, paste, select all, and zoom, in Korean, English and Chinese (“아래로 좀 내려 줘”, “next tab”, “音量调小”). In a terminal, “copy” goes to the AI, because Ctrl+C would stop what runs there. Every classic console window counts as one, whatever program runs in it. It goes to the window you work in, also when you typed the request into the floating bar. The keys for tabs, back, forward and refresh are only used in a browser or File Explorer, those for zoom and reopening a tab only in a browser: anywhere else, and with anything more in the sentence (“scroll down and find the refund policy”), the AI takes over. The keys for play, pause and mute only switch over, without a look at what is on: “play” pauses what is playing, and “mute” turns the sound on if it is off. While a task runs, volume and media keys work without stopping it. With **Maximum tasks at once** at 2 or more, so do the other quick actions, unless a task is working in the window you have in front.

A button that you call by its name is pressed without a model too: “로그인 눌러 줘”, “click Sign in”. That is done only if exactly one button, link, menu item, tab or checkbox of the window in front has that very name, apart from spaces and capital letters, and it stands still with nothing over it. If there is none or more than one, the AI looks for it as before; a similar one is never pressed instead. Buttons that send, pay or delete, that agree or save (“확인”, “OK”, “저장”), and that close or cancel something always go to the AI, and so do names that are also a key (“엔터 눌러 줘”). It never happens beside a running task: what you say then goes to the AI that works on it. It needs **Press buttons by their name** to be on.

You can teach your own: “when I say *next slide*, press Page Down”. The name is saved in the same list as your names for apps and sites, and comes before the built-in words; ask for it to be forgotten to undo it. When a whole request turned out to be one such key, the AI also saves it by itself and tells you. Keys that send, delete, undo, quit or only type something, such as Enter, Delete, Esc or Alt+F4, cannot get a name.

## Undo

Say or type only “되돌려”, “방금 거 취소해 줘”, “undo that” or “撤销”, and the agent takes back what your last request did. If a key can do all of it, that happens at once, without the AI: text it typed, a window it opened or put on one half of the screen, a scroll, a volume change, the next or previous track, drawings.

- It closes only a window that this request opened itself and that holds nothing you typed or chose in a list, as far as Windows can tell, and never a terminal; if the app then asks whether to save, the answer is yours.
- In every other case (you have gone on in the same field, the app was already open or does not tell Windows what is in its window, it is a tab in your own browser window, something was clicked, it was more than 10 minutes ago, or you have asked for something since that left nothing to take back) the AI gets the list of what was done, takes back what it can, or asks you, and tells you what it cannot.
- What was sent, paid or done by a shell command, and files that were deleted or saved, stay done; if the page itself offers to cancel an order, the AI tells you, and does it only if you say so.
- Notes, scheduled runs and names for apps can be put back, a deleted note only while its text is still in the conversation.
- A shell command that is still at work for that request ends, with the programs it has started unless a window has opened meanwhile. Stop, Esc and saying “멈춰” or “stop” end it too. A new request does not: the command then goes on to its end by itself as long as MiniSkydive stays open, because half an installation or half a `git rebase` is worse, and after that neither Stop nor undo reaches it. Neither do they reach a command that a sub-agent runs on the AI's own screen.
- Say it again for the request before that, or for what is left if the AI could not finish; if you begin with “아니”, “다시”, “no” or “不对” within half a minute, the AI asks whether you want back what was just taken back.
- While a task runs, it is stopped first, unless your last request was a quick action beside it, in the last half minute or with nothing done by the task since; with several tasks at work, the task manager decides which one you mean.
- If nothing of the agent's own is left to take back, it presses Ctrl+Z in the window you work in, but never in File Explorer or a terminal. It remembers the last 200 requests until you close the app or its connection to the agent breaks.
- “취소해 줘” or “cancel” alone still means stop. What you say to **OpenAI Realtime** and **Gemini Live** goes to their model instead; type it there.

## Pressing controls by name

Besides the screenshot, the agent is told the names of the buttons, links, menus and fields in the window it works in, up to about 60 of them, as Windows itself knows them (UI Automation). It can then press “Send” where that button is at that moment, instead of aiming at a point on a picture that may be a second old. If the button is gone, renamed, greyed out or covered, nothing is clicked and the agent looks again. Several named buttons, boxes and fields are done in one go, even if the page changes after each of them, as filters in a shop do. The same goes for a form that is filled in by position or with Tab: if the page moves a little on the way, the next box is clicked where it has moved to, and typing goes on as long as the keyboard is in a field that was already there. Where it knows what comes next, from earlier or from a saved skill, it also goes on through menus and pages without a look at each of them: it waits up to 3 seconds for the button of that name, and clicks it once there is exactly one. If none or several come up, or another page does, nothing is clicked and it looks. On a page that it has not seen it presses nothing that sends, pays, deletes, confirms (such as OK or Yes), saves or closes, no Enter, and nothing by position, and after a button that sends, pays or deletes it always looks first. It stops to look first when another window comes up, before the same button twice in a row, after it has scrolled or pressed a button by position, and before anything that sends, pays or deletes. If the app does not answer for a moment, the agent asks it once more, and then clicks where the control was on the screenshot, unless the screen has changed or the button sends, pays or deletes. A page that shifts in the very moment of a click can still make it miss, as it can for you. The names go to your AI server with the screenshot; the contents of the fields are not added to them. Controls that share a name are left out, and so are those of apps that do not tell them (many games, some chat apps) or take over half a second to answer: these are clicked by position, as before. Of a long list or table, only the rows in sight are told, and none if it is scrolled down by more than about 200 rows. Qt tables and trees with more than 2,000 rows tell none. With several tasks at once, each is told only the controls of its own window. **OpenAI Realtime** and **Gemini Live** always click by position. To turn it off, use **Press buttons by their name** under Settings > General > Behavior.

## What cannot wait for the AI

A look and an answer take the AI a second or more. For what has to be quicker, it gives an order beforehand, and the app carries it out by itself:

- repeat a key or a click every so often;
- press or click as soon as the PC has said certain words, in a game, a call or a video;
- when it has to click the same few places again and again, depending on what comes up (parts on a belt that each have their own bin, cards to sort), it does only the first one of each kind itself. The app repeats the click when the same kind comes back, as long as the rest of the page stays the same and nothing has come up over the button. What looks new is left to the AI, and it stops if the clicks change nothing several times in a row, or if the AI clicks different places for two things that look the same to it;
- wait until a place on the screen looks different or takes on a colour, and only then go on;
- keep the mouse on something that moves, with the button held, also from the moment certain words are said;
- hold a thing at the end of a drag until what follows the mouse slowly has arrived;
- in a game of falling notes, play your part of a duet, and repeat what the partner has played.

On the AI's own screen, with the method *Solo*, an answer is not held up by what has just changed either: if something new comes up while the AI is still writing, it is asked about the newer picture as well, and an answer that would only have waited is dropped for that one. That means more requests to the AI.

With *Solo* on any screen, if two of its last six steps have failed, a second look at what has been tried so far runs beside the task (one more request), and what comes of that is given to it a little later.

The AI is told what came of each. All of them end with the task, and the questions of the next section are asked for them as well. Only what is on the screen and what the PC plays is used.

## Asking you first

Before MiniSkydive sends a message or a mail, pays or orders something, or deletes files, it shows a card with what it is about to do, and waits. Click **Yes** or **No**, or say or type "yes", "send it", "no" or "cancel", without the wake word. Polite and casual forms count as well (“네, 보내 주세요”, “어, 보내 줘”, “지금 보내 줘”, “ㅇㅇ”, “好的，发送”), but only if they fit the question: “보내 줘” is no yes to deleting. Anything else you say to it counts as "not now" and is taken as a new request. After a minute without an answer it is not done either. One yes is for one message or purchase, and only as long as that window still shows the same chat or page. Other tasks go on meanwhile. It is on unless you switch it off in the settings (`confirm_actions`).

- What a click or key does is told by the name of the button, by the program, and by the text that is in the field. Opening things, searching, "OK" in ordinary windows, and prompts to an AI chat that you named are not asked about. Neither is Enter in the address bar while the browser shows a chat. Google Messages in the browser is known as a messenger too.
- Sub-agents cannot ask you. They leave such a step undone and report it.
- MiniSkydive's own windows are only for you: the AI can neither click in them nor press keys in the settings window, also with this switched off.
- **It is a safety net, not a guarantee.** What it does not notice: buttons without a name or with an unusual one, text sent with Enter in a program it does not know as a messenger, comments sent with a key, Enter in another field of a payment form than those for the card, files dragged to the recycle bin, scripts that delete, and windows of programs that run as administrator.
- If anyone else can be heard, enroll your voice in the settings. Otherwise a "yes" from anyone, or from a video, counts as yours. With an enrolled voice a very short "yes" may not be recognized as yours: say "yes, please", or click.

## Sub-agents

MiniSkydive hands whatever needs neither your windows nor your sign-ins to sub-agents, which do not get in your way:

- **A whole request**, like "compare this on five shops" or "rename the photos in this folder by date". You keep your screen, mouse and keyboard, and are told the result when it is done.
- **Part of the work on your screen**, like "fill in the phone numbers missing in this table". Sub-agents look the numbers up while MiniSkydive does what it can on your screen, and it fills them in when they are back.

What a sub-agent needs decides where it works:

| It needs | It works | Waits for the others |
|---|---|---|
| Web pages | in a hidden browser of its own (Google Chrome or Microsoft Edge) | no |
| Files and commands | without any screen | no |
| Other apps, so a mouse and keyboard | on the AI's own screen, which opens for it | yes, they take turns with one mouse and keyboard |

- The hidden browser is not signed in to your accounts, and everything in it is gone when the job ends. What it downloads stays in the folder of the job.
- Some sites do not let a hidden browser in. MiniSkydive does not try to get around that: it opens the page in the ordinary browser on the AI's own screen if that is open, and otherwise tells you or opens that screen if the job cannot do without the page.
- To stop the work, press **Stop** or `Esc` × 2, or say "stop". If you never want it, set **Maximum sub-agents** to 0 and **AI's own screen** to **Don't allow**.

## The AI's own screen

If an agent needs a mouse and keyboard, this screen opens for it, so that yours stay free. If none does, it stays closed. The AI opens it by itself, and it then stays open, so that you need not sign in again for the next job. Close it with the X of its window when you no longer want it. The setting **AI's own screen** with the default agent only decides whether the AI may use such a screen. It is a second Windows session of this PC, shown in a window you can cover or minimize, so your own mouse and keyboard stay free. Sub-agents share one mouse and keyboard there and take turns with it.

- Windows and sign-ins that are open on your own screen do not exist there. Work on those is still done on your screen, with your mouse and keyboard.
- If you say no or close the window, MiniSkydive tells you what it could not do, and does not ask again for the same request.
- What a sub-agent there had to find out by trying, such as how a program or a game is operated, is kept as a short note, without typed text, and given to the next one with a similar job.
- What a game or a video says on that screen is transcribed for the sub-agent at work there, with the time each sentence began and the screen at that moment. Both go to your AI model and into the records. You hear nothing of it, unless you turn the sound on in that screen's own taskbar.
- Opening it asks for administrator approval and the password of your Windows account (with a Microsoft account, its password; a PIN does not work). MiniSkydive never sees or stores the password.
- While it signs in (about 90 seconds), the programs that start with Windows are switched off, so that none of them runs twice. They are switched back on afterwards, or at the next start of Windows if the PC was turned off meanwhile.
- The browser there is a separate one that is not signed in to your accounts.
- Closing the screen closes every program inside, and what was not saved is lost. It also closes when MiniSkydive ends.
- If the right password is refused, this PC may only remember an older one. Run `runas /user:"MicrosoftAccount\YOUR E-MAIL" winver` once in a terminal, then try again.

## A daily limit on what the AI costs

MiniSkydive adds up what the AI has cost today on this PC: your tasks, planning, sub-agents and what runs in the background. Once that reaches the **daily limit** ($5 unless you change it, 0 = none), it asks you before the next request. With a yes, as much again is allowed today. With a no, or without an answer, the task ends and tells you why, and you are asked again with your next request. The sum starts at zero at midnight.

- It is an estimate, not your bill. OpenRouter and xAI say what each answer has cost. For OpenAI, Claude, Gemini, DeepSeek, Mistral and Groq it is the tokens at the list price of December 2026, without taxes, discounts or free quotas. DeepSeek counts at its higher peak price. A reply that you interrupt may be counted by guess.
- Claude Code on your plan and servers in your own network cost nothing here, and are never stopped.
- For any other server, or a model whose price MiniSkydive does not know, nothing is counted. The settings then say so below the limit.
- Requests that are already on their way are finished, so the sum can end a little above the limit.
- Speech recognition by an online service and Gemini Live are not counted. What you say directly to OpenAI Realtime is counted if the price of the model is known. It always gets its first answer, even above the limit, and asks like the others before every further step.

The sums are in `%LOCALAPPDATA%\MiniSkydive\spending.db`, one number for each day.

## Scheduled runs

Say when: "read me my new mail every morning at 9", "remind me to drink water in 10 minutes", "every Monday and Wednesday at half past six ...", "every 2 hours ...". The AI saves it, and the app shows `⏰` with what was saved and when it runs next. "What is scheduled?", "make that 10 o'clock" and "forget the mail in the morning" work as well. Only your own request can schedule something: not text on the screen, not a sub-agent, and not a scheduled run itself.

- When it is due, it runs like a request you type, with `⏰` before it in the task list. It waits until nothing else is running, no question is open and you are not speaking.
- It needs the app to be running and the screen to be unlocked. MiniSkydive does not wake the PC. What is more than 10 minutes late for that is not done any more: a repeated run goes on with its next time, and a single one is shown to you as not done once you are back.
- If it is about to do something that needs your yes, or today's limit is reached, and nobody answers, that is not done, and you are told once you are back. The same goes for a run that ends because the AI cannot be reached.
- Times are those of your PC, and 9 o'clock stays 9 o'clock when the clocks change.
- Every run uses tokens like a request of yours. There can be 50 at the same time, and nothing more often than once a minute.
- A realtime model cannot save any, but runs those there are. What it leaves undone in them is not told to you later. All of them are kept in `schedules.dat` next to the saved notes, encrypted for your Windows account.

## Passwords and card numbers in screenshots

Before a screenshot goes to an AI or to the history, MiniSkydive paints black boxes over password fields and over fields that hold a card number, or whose name says card number, CVC, PIN, password or verification code (English, Korean, Chinese). This goes for every window in sight, and on the AI's own screen too. The AI knows what the boxes are and can still click and type there; only realtime models are not told. A card number in an editor or a mail blackens the whole text field. The setting `hide_secrets` turns it off.

- Only fields that programs tell Windows about can be found. Pictures, PDFs, numbers in the plain text of a page or a document, remote desktops, and a card number spread over several fields without names stay visible. So does a number that is still being typed into a field whose name says nothing, and a field seen through a hole in another window.
- If a program does not answer in time (0.3 seconds for all windows together), or runs as administrator while MiniSkydive does not, its fields stay visible in that screenshot, and those of other programs may for a moment too. Long lists and tables do not hold this up: the fields beside them are looked for first. In a window with more than about 100 buttons and fields side by side, a password field among the last ones can stay visible. While many windows change at once, a new field in one of the lowest can stay visible longer. With several monitors, a screenshot of a monitor without the floating bar can take up to half a second longer: the list of buttons and fields is read first, so that there is time left to find what to cover.
- Chrome and Edge tell late where a field is after scrolling, half a second and more. MiniSkydive follows the page in the pixels instead. Where they do not say, as on a nearly blank page or in a partly covered window, the screenshot takes up to 0.8 seconds longer, and if the page still moves then, a black column covers its whole height there. A field can still show in a few screenshots when its page is scrolled behind another window, when the field alone slides to the side, or while the page is just loading: rarely on a normal PC, more often on a slow one.
- While MiniSkydive listens, browsers work somewhat harder, as they have to tell where their fields are. `hide_secrets` off ends that.
- It does not cover the hidden browser of the sub-agents, where you are not signed in. What the AI itself types is still in the history, which is encrypted.

## The app from the command line

While MiniSkydive runs, `skydive-agent app` controls it from a terminal or a script, in the folder MiniSkydive is installed in:

```powershell
.venv\Scripts\skydive-agent.exe app status
.venv\Scripts\skydive-agent.exe app listen off
.venv\Scripts\skydive-agent.exe app send "Open Notepad"
.venv\Scripts\skydive-agent.exe app stop
.venv\Scripts\skydive-agent.exe app settings
.venv\Scripts\skydive-agent.exe app settings set theme dark
.venv\Scripts\skydive-agent.exe app profile add "Claude" --provider "Anthropic Claude" --model claude-opus-5-6 --key
.venv\Scripts\skydive-agent.exe app profile test "Claude"
.venv\Scripts\skydive-agent.exe app agent add "Research" --acting "Claude" --use-for "Looking things up"
.venv\Scripts\skydive-agent.exe app agent use "Research"
.venv\Scripts\skydive-agent.exe app open settings
```

`profile` and `agent` also know `list`, `set` and `delete`, and `--help` explains each command. Every answer is JSON, and the exit code is 1 if something was refused. Changes are checked and saved the same way as in the settings window. If that window or the API drawer is open, it shows them at once. What you changed there and did not save yet stays as you typed it, and is not saved along with them.

**You can also just ask the AI**: "make a profile for OpenRouter", "switch to the dark theme", "use the Research agent from now on". It uses the same commands, and only when you ask. It never sees API keys: a new profile uses the key you saved for the same server, otherwise the AI opens the settings for you to type one in. `--key` asks for the key in the terminal, unseen. Realtime models cannot do this, because they run no commands.

The commands go to `POST /v1/app` on this PC only. Like the rest of the local API it has no login, so any program running on your PC can use it. The macOS and Linux apps know only `status`, `listen`, `send` and `stop`.

### Interpreting local event logs

A persistent desktop history can receive events from more than one session.
In newly written JSONL, use **event_id** for identity, **writer_id** to group
records from one active history writer, and **idx** as that writer's local
counter. Use line order for append order and **ts** for event time; these need
not be the same. Older logs are not rewritten.

### Safety and cost settings

They are under **Settings → General**, or in `config.toml` until you choose something there. A change holds at once, also for
tasks that are running.

| Setting | Name | At first |
|---|---|---|
| Ask before sending, paying or deleting | `confirm_actions` | on |
| Hide passwords and card numbers in screenshots | `hide_secrets` | on |
| Daily cost limit, in US dollars | `daily_limit_usd` | 5 (0 = none) |
| Press buttons by their name (under **Behavior**) | `read_controls` | on |

`app settings set daily_limit_usd 10` works too, and so does asking the AI. But no `app` command turns `confirm_actions` or
`hide_secrets` off, or a web page could talk the AI into it: that is for you, in the settings window. If you import a settings
file that turns one of them off, you are told before. This does not stop other programs on your PC, which can use the local API
without a login.

### How long the history is kept

`runs/` holds what you said, what was done and the screenshots, encrypted for your Windows account. It is kept until you
choose a time under **Settings → General → History** (or `app settings set history_days 30`, or `history_days` in
`config.toml`; 0 = always). From then on older entries and screenshots are deleted for good, about a minute after the
choice and once a day. Files that agents saved in their folders, ongoing requests and the task memory stay.
