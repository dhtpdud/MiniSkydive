# MiniSkydive for Windows 10/11 (x64)

MiniSkydive runs natively on Windows 10 & Windows 11 (x64) with a lightweight native floating companion bar, a click-through full-screen ink, caption & **Virtual AI Cursor** overlay (`WS_EX_LAYERED | WS_EX_TRANSPARENT`, visible in OBS display capture and screen sharing unless turned off in Settings → General, always left out of the agent's own screenshots), Per-Monitor DPI Awareness v2, Win32 `SendInput` Unicode/CJK injection, full-duplex **OpenAI Realtime** & **Google Gemini Live** WebSocket streaming (Clash / v2rayN System Proxy compatible), and built-in local `SenseVoice-Small int8` streaming speech recognition.

The agent can also place text anywhere on the screen, next to what it is about, instead of always answering above the bar. Ask for the look you want (“show it huge in the center, gold with a glow”): font, size, weight, italic/underline/strike, letter spacing, alignment, rotation, opacity, color or gradient, outline, shadow, glow, background plate, entry animation, and how long it stays. Text and drawings can last up to ten minutes, or stay until you remove them (“keep it there permanently”): ask the agent to clear the screen, or press **Clear ink** in the pen drawer. New requests and Stop leave them alone; quitting the app does not.

It draws on the screen with a full set of art tools: pen, marker, pencil, charcoal, crayon, brush, oil, calligraphy, neon, highlighter, watercolor, and airbrush, each with its own texture and transparency. Shapes can be filled, and any stroke can take a gradient and an opacity. Ask for a simple mark (“highlight this sentence”) or a whole picture (“paint a sunset over the mountains in oil”); say “clear ink” to remove it. These textures are drawn on Windows only: macOS shows the same commands as plain pen and marker outlines, and the Linux and Android apps do not have the art tools.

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
4. Speak or type commands — hover the status pill while a task runs and click **Stop**, or press **`Esc`** anytime to interrupt, or **`Esc × 2`** to pause 7×24 listening.

## Option 2 · Run from Source on Windows

```bat
git clone https://github.com/MiG-NJU/MiniSkydive.git
cd MiniSkydive
windows\install_windows.bat
windows\start_windows.bat
```


## Agent profiles

A model profile is a brain: a server, a key and a model. An agent is who works with it: it says which models it uses, how they work together and what it may do. **Settings → API & Model** has two separate parts for them:

- **Default agent** is the one you talk to. Only this decides which agent MiniSkydive uses. As it is the one that hands out jobs, two more settings are here, and they stay when you pick another agent:
  - **Maximum sub-agents**: the most sub-agents it may have at work at the same time, also while it works on your screen itself, see below; the same one called twice counts as 2. With 0 none is called, and the AI does such work alone, one job after another. 4 or more use far more tokens, and a local model may run out of VRAM.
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
- Opening it asks for administrator approval and the password of your Windows account (with a Microsoft account, its password; a PIN does not work). MiniSkydive never sees or stores the password.
- While it signs in (about 90 seconds), the programs that start with Windows are switched off, so that none of them runs twice. They are switched back on afterwards, or at the next start of Windows if the PC was turned off meanwhile.
- The browser there is a separate one that is not signed in to your accounts.
- Closing the screen closes every program inside, and what was not saved is lost. It also closes when MiniSkydive ends.
- If the right password is refused, this PC may only remember an older one. Run `runas /user:"MicrosoftAccount\YOUR E-MAIL" winver` once in a terminal, then try again.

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

`profile` and `agent` also know `list`, `set` and `delete`, and `--help` explains each command. Every answer is JSON, and the exit code is 1 if something was refused. Changes are checked and saved the same way as in the settings window, and are refused while that window or the API drawer is open.

**You can also just ask the AI**: "make a profile for OpenRouter", "switch to the dark theme", "use the Research agent from now on". It uses the same commands, and only when you ask. It never sees API keys: a new profile uses the key you saved for the same server, otherwise the AI opens the settings for you to type one in. `--key` asks for the key in the terminal, unseen. Realtime models cannot do this, because they run no commands.

The commands go to `POST /v1/app` on this PC only. Like the rest of the local API it has no login, so any program running on your PC can use it. The macOS and Linux apps know only `status`, `listen`, `send` and `stop`.

### Interpreting local event logs

A persistent desktop history can receive events from more than one session.
In newly written JSONL, use **event_id** for identity, **writer_id** to group
records from one active history writer, and **idx** as that writer's local
counter. Use line order for append order and **ts** for event time; these need
not be the same. Older logs are not rewritten.
