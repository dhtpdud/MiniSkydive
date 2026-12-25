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


### Interpreting local event logs

A persistent desktop history can receive events from more than one session.
In newly written JSONL, use **event_id** for identity, **writer_id** to group
records from one active history writer, and **idx** as that writer's local
counter. Use line order for append order and **ts** for event time; these need
not be the same. Older logs are not rewritten.
