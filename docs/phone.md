# MiniSkydive Phone & TV Control (Android Standalone `.apk` & ADB)

MiniSkydive supports two ways to control an Android phone with real-time voice and screen annotations. Say "stop" at any time to end a task:

## Option 1 · Standalone Android App (`.apk`, No Computer or ADB Needed)

1. Download [**`MiniSkydive-Android.apk`**](https://github.com/MiG-NJU/MiniSkydive/releases/latest/download/MiniSkydive-Android.apk) directly onto your Android 11+ (`arm64-v8a`) phone and install it.
2. Open **MiniSkydive** and grant the 3 required permissions:
   - **Accessibility Service** (*MiniSkydive 实时语音控屏*) — on Android 13+, if the switch is grayed out, tap **Allow Restricted Settings** in *App Info → ⋮* first;
   - **Display Over Other Apps** (Floating Capsule & Screen Ink);
   - **Microphone** (built-in offline `SenseVoice-Small int8` + `Silero VAD` are pre-bundled inside the APK — **zero ASR key or model download required**).
3. Pick your AI provider (OpenAI, Gemini, Claude, OpenRouter, a server on your PC, …), enter the API key, choose a **vision model** from the list, and tap **Test connection**. Then tap **Save & Launch Floating Capsule**.
4. Say **"hey sky"** (or "헤이 스카이") and your command. The capsule shows only its state; tap it to open it, tap elsewhere to fold it. In the settings you can choose other wake words, turn the wake word off, or enroll your voice so that only you are heard. Enrolling downloads a voice model of about 27 MB once.

### On an Android TV or Google TV

The same `.apk` runs on TVs with Android 11 or newer, 64-bit or 32-bit (`armeabi-v7a`).

1. Install it with `adb connect <tv-ip>:5555` and `adb install MiniSkydive-Android.apk`, or with a file manager app on the TV. It then appears on the TV's home screen.
2. Turn on the **Accessibility Service** (in the TV's settings: *Device Preferences* or *System* → *Accessibility*). It is the only permission a TV needs. If the TV does not let you, run `adb shell appops set ai.miniskydive.app ACCESS_RESTRICTED_SETTINGS allow` and try again.
3. Set up your AI provider as above, and choose **Save & Launch** at the top of the screen.
4. **Hold BACK on the remote control** in any app to open the input field, type or dictate with the TV's keyboard, and press its Send key. Holding BACK also stops a running task. A short press of BACK closes the field.

- The wake word needs a microphone that apps may use, such as a USB microphone or webcam. The one in the remote control usually serves only the TV's own assistant and keyboard.
- The assistant moves the focus with the remote control's keys. Before Android 13 no app may press them, so there it works only in apps that show their items to accessibility services, and a search field may keep the text without sending it. If an app does not work, control the TV from your desktop with Option 2, which can press every key. To type anything but English that way, most devices need the ADBKeyboard app.
- Copy-protected films are black in screenshots, so the assistant cannot see them.

---

## Option 2 · Control from Desktop via USB or Wireless ADB

This also works for a TV: turn on USB or network debugging in its developer options, and connect with `adb connect <tv-ip>:5555`.

1. On your Android phone, enable **Developer Options → USB Debugging** (and *USB Debugging (Security Settings)* on Xiaomi/HyperOS so touch injection is permitted).
2. Connect the phone via USB cable (or wirelessly via `adb connect <phone-ip>:5555`) and tap **Allow USB debugging** on the phone screen.
3. Switch MiniSkydive's **Control Target** to **Android Phone (ADB)** in any of three ways:
   - **macOS App (`.dmg`)**: Open **Settings → General → Control Target** → select **`Android Phone (ADB)`** → click **`Open Live Phone Mirror`**.
   - **Windows App (`.exe`)**: Click **`⚙`** on the Floating Bar → select **`📱 Android Phone (ADB)`** → **Save & Apply**.
   - **CLI / Source**: Run `./start_phone.sh` (or `skydive-agent serve --target phone --live`) and open `http://127.0.0.1:8790/phone`.

## Features

Of the standalone app:

- **Agent Profiles**: Save several agents and pick the one you talk to. Each has its own instructions and its own AIs: a **duo** has one model act and another plan, a **solo** has one model do it all. They come along when you import the settings file of the Windows app.
- **Model Profiles**: Save several AIs for the agents to use. API keys are encrypted with the Android Keystore, and a key is only ever sent to the server it was saved for.
- **Hands-Free Without Mishaps**: Wake word, optional standby before sound plays, and a running task that carries on while people talk nearby.
- **Shows Your Words as You Speak**: What you say to the assistant appears beside the capsule while you are still speaking. Needs the speech recognition on the phone, not a remote one, and the captions switched on.
- **Listens While It Works**: Say or type something else during a task, and a short AI call of its own decides whose job it is. A correction goes to the running task. Something new for the screen waits its turn (⏭ on the capsule). Something to look up starts at once in the background, and you are told the result while the task goes on. "Forget the music" takes one task off the list, "stop" ends everything. On a TV, speak: opening the text field with the remote stops the task and empties the list.
- **Keeps the Screen On While It Works**: If you turn it off anyway, the AI finishes its answer and goes on once the phone is unlocked again within 10 minutes. It cannot touch apps while the screen is off or locked. Where Android hides floating windows, such as permission dialogs, the usual display timeout may still apply.
- **Remembers What Was Said and Done**: Requests, answers, actions and screenshots are kept encrypted on the phone, so you can ask about them later, even after a restart ("what was that price yesterday?"). Your AI gets a part of it only when it looks something up. The settings say for how long it is kept (for good by default, screenshots up to 500 MB), and list the recent tasks, each with a button to run it again.
- **Watches the Screen for You**: "Tell me when the download is done", "say when it is my turn". It keeps the screen on and looks by itself for up to an hour, shown by 👁 on the capsule. Your AI gets a screenshot only when the screen has changed, at most every 10 seconds once nothing has come of it a few times. "Stop" ends it.
- **Helpers in the Background**: While you go on using the phone, up to 4 helpers look things up on web pages that you do not see. They can work with your other agents, by what you wrote under *Use it for*. They cannot operate other apps.
- **Changes Its Own Settings**: "Switch to the light look", "use the research agent from now on", "add a profile for OpenRouter". Only when you ask, and it never sees or enters an API key.
- **Quicker Than Your Sentence**: "Open YouTube and …" opens YouTube while you are still speaking. Arithmetic said to an open calculator is typed as you speak. Both need the speech recognition on the phone, not a remote one.
- **OpenAI Realtime Models**: Choose the preset **OpenAI Realtime** to use them like any other AI. Speech is still recognized on the phone and sent as text. Gemini Live is not supported, because its models answer in sound only.
- **Looks as You Like**: English, Korean or Chinese, dark, light or clear glass, and the size and quality of the screenshots sent to the AI.
- **Learns What Worked**: Keeps the steps of finished tasks as short notes on the phone, without typed text, and uses them for similar requests.
- **Your Own Names for Apps and Sites**: Tell it once what you call an app ("this is KakaoTalk, open it when I say Katalk"). From then on "open Katalk" opens it at once, without asking the AI, and so does "open" with the exact name of any installed app. If the wrong one opens, just say so and the AI corrects it. The names are encrypted on the phone and sent to your AI with each request.
- **Shows What It Is Doing**: A short caption beside the capsule tells what the AI does and thinks. Captions never quote what it types; only a thought that mentions such text without quotation marks can show it. You can turn the captions off in the settings.
- **Shared Settings File**: Export the settings here and import them in the Windows app, or the other way around. API keys are included only if you ask for it. Profiles that use Claude Code on the PC use the Claude Code in [Termux](https://termux.dev) here, and the app offers to connect it.

What the Windows app can do and this one cannot: work on several apps at once or on a screen of its own (Android lets an app operate only what is in front, so tasks for the screen are done one after the other), let you choose the agent that manages the tasks, ask before it sends, pays or deletes something, paint over passwords and card numbers in screenshots, stop at a daily cost limit, do things at a set time, undo what it did, scroll, press keys or change the volume at once without asking the AI, play rhythm, shell and bridge-drawing games (screenshots come 1 to 3 times a second), hide captions from recordings, and run commands in a shell.

- **100% Bundled Offline Speech Engine**: Pre-packaged `SenseVoice-Small int8` + `Silero VAD` inside the `.apk` — works offline on all Android ROMs without Google Play Services or first-launch HuggingFace downloads.
- **Automatic Orientation Sync**: Tracks portrait (`1080×2400`) and landscape (`2400×1080`) rotation automatically with subpixel touch mapping.
- **Natural Touch Gestures & Screen Ink**: Tap, double-tap, long-press, drag, natural edge-safe touch scrolling, and floating screen annotations: art tools from pencil to watercolor, filled shapes, and styled, animated labels that can stay until you clear them.
- **Chinese / Unicode Input & Direct App Launch**: Native Accessibility `ACTION_SET_TEXT` / clipboard input plus built-in package aliases for 30+ popular apps (`WeChat`, `Alipay`, `Meituan`, `Taobao`, `JD`, `Xiaohongshu`, `Douyin`, `Bilibili`, `Chrome`, `Settings`, etc.).
