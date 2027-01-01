# MiniSkydive Windows 10/11 (x64) 使用指南

MiniSkydive 原生支持 Windows 10 / 11（x64），无 Electron 臃肿依赖，提供底部悬浮条、全屏鼠标穿透透明墨迹 / 字幕 / **虚拟 AI 鼠标光标（Virtual AI Cursor）**画布（`WS_EX_LAYERED | WS_EX_TRANSPARENT`，默认在 OBS 显示器采集和屏幕共享中可见（可在“设置 → 通用”中关闭），但始终不会出现在智能体自己的截图里，以免光标遮挡视觉识别）、高分屏 Per-Monitor DPI v2 零偏移坐标映射、Win32 `SendInput` 中文/Emoji 直接输入、原生全双工 **OpenAI Realtime** 与 **Google Gemini Live** 实时流式接口（自动兼容 Clash / v2rayN 系统代理），以及内置离线 `SenseVoice-Small int8` 本地流式语音识别。

智能体也可以把文字直接显示在屏幕上最合适的位置，而不再总是出现在悬浮条上方。直接说出想要的效果即可（“在屏幕中间用金色发光大字显示”）：字体、字号、粗细、斜体 / 下划线 / 删除线、字间距、对齐、旋转、不透明度、颜色或渐变、描边、阴影、发光、底板、入场动画与停留时长。文字和绘图最长可停留 10 分钟，也可以一直保留到您移除为止（“一直显示在那里”）：让智能体清除屏幕，或在画笔面板中点击 **清除标注**。新的请求和“停止”不会移除它们，退出应用则会。

智能体还可以用整套绘画工具直接在屏幕上作画：钢笔、马克笔、铅笔、炭笔、蜡笔、画笔、油画、书法笔、霓虹、荧光笔、水彩与喷枪，各自具有真实的质感与透明度；图形可以填色，任何笔触都可以设置渐变和不透明度。既可以做简单标注（“把这句话用荧光笔标出来”），也可以画完整的画（“用油画画一幅群山日落”）；说“清除画笔”即可清除。这些质感目前仅在 Windows 上绘制：macOS 会把同样的命令画成普通的钢笔 / 马克笔轮廓，Linux 与 Android 应用暂不支持这些绘画工具。

**多显示器。** 按住悬浮条的拖动手柄，即可像普通窗口一样把它拖到任意显示器。智能体看到的是悬浮条所在的显示器，因此截图大小与单显示器时相同。如果请求涉及其他显示器（“我的第二个屏幕上有什么？”），或所需内容不在当前显示器上，它会另外截取那台显示器，并在其上操作直到任务完成。同时运行多个任务时，每个任务看到的是自己窗口所在的显示器，也可以查看其他显示器。点击、文字和绘图可用于所有显示器。没有任务时，它只观察悬浮条所在的显示器；**OpenAI Realtime** 与 **Gemini Live** 则始终只能看到这台显示器：请把悬浮条拖到希望它们看到的显示器上。

## 方式一 · 单文件安装包（`.exe`）

1. 前往 [GitHub Releases](https://github.com/MiG-NJU/MiniSkydive/releases/latest) 下载 [**`MiniSkydive-Windows-x64-Setup.exe`**](https://github.com/MiG-NJU/MiniSkydive/releases/latest/download/MiniSkydive-Windows-x64-Setup.exe)（或免安装绿色包 [**`MiniSkydive-Windows-x64.zip`**](https://github.com/MiG-NJU/MiniSkydive/releases/latest/download/MiniSkydive-Windows-x64.zip)）。
2. 双击运行 **`MiniSkydive-Windows-x64-Setup.exe`**：
   - 自动解压安装至 `%LOCALAPPDATA%\Programs\MiniSkydive` 并创建桌面与开始菜单快捷方式；
   - 首次启动自动准备独立 Python 3.12 运行环境（无需提前安装 Python），并内置离线 `silero_vad.onnx` 与 `SenseVoice-Small int8`；
   - 自动拉起无黑框原生 `MiniSkydive.exe` 悬浮栏。
3. 将鼠标移到屏幕底部的状态按钮上展开悬浮栏（移开鼠标会自动收起，输入时则在点击其他位置后收起；拖动双线手柄可移动位置），再点击右侧 **`⚙`** 设置按钮：
   - 一键选择 **`HTTP VLM`**、**`OpenAI Realtime`**（自动填充 `wss://api.openai.com/v1/realtime` 与 `gpt-4o-realtime-preview`）或 **`Gemini Live`**（自动填充 `BidiGenerateContent` 与 `gemini-2.0-flash-live-001`），填入对应 API Key；
   - 按需开启或关闭 **`↖ Virtual AI Cursor ON / OFF`** 虚拟鼠标平滑滑行指示器；
   - 可按需设置 **`Capture max edge`**（640–3840）与 **`Capture JPEG quality`**（30–95）调整抓帧分辨率 / JPEG 质量（同一组值保存在 `config.toml` 的 `[agent] watch_max_edge` / `jpeg_quality`，Windows 客户端每次连接 / 重连会从 `/v1/config` 同步）；
   - 点击 **`Save & Apply`** 即可免重启实时生效。
4. 直接开口或输入指令控制电脑；随时说“停下”、按 **`Esc`**，或在任务执行时将鼠标移到状态按钮上并点击 **停止** 即可打断，连按两次 **`Esc × 2`** 暂停监听。没有任务执行时，同一个按钮会变为麦克风的 **静音**（或 **解除静音**）。
   - 任务执行期间，MiniSkydive 还会识别电脑正在播放的语音（游戏、视频、通话；仅限默认输出设备），并把文字、每句话开始的时间以及当时的屏幕画面交给 AI。这些内容会发送给您的 AI 模型并写入记录，但不会被当作您说的话。静音后不再监听。

## 方式二 · 从源码在 Windows 上运行

```bat
git clone https://github.com/MiG-NJU/MiniSkydive.git
cd MiniSkydive
windows\install_windows.bat
windows\start_windows.bat
```

## 智能体配置

模型配置相当于大脑：服务器、密钥和模型。智能体则是用它工作的一方：决定使用哪些模型、它们如何配合，以及可以做什么。在 **设置 → API 与模型** 中分为两个部分：

- **默认智能体**：您直接对话的智能体。MiniSkydive 使用哪个智能体只由这里决定。由于任务由它分配，下面两项设置也在这里，更换默认智能体时保持不变：
  - **允许的最大子智能体数**：它最多可以让多少个子智能体同时工作，它自己在您的屏幕上工作时也可以调用，见下文；同一个被调用两次算 2 个。设为 0 时不调用，由 AI 独自逐个完成这类任务。4 个或更多会消耗多得多的 token，本地模型还可能显存不足。
  - **AI 专用屏幕**：当智能体需要鼠标和键盘时，是否允许 AI 打开自己的屏幕，而不占用您的，见下文。需要时由 AI 打开，由您关闭。
- **智能体配置**：列出所有智能体。默认提供“普通”和“深度”两个，您可以添加、复制和删除，也可以点击某一个进行修改。这不会改变默认智能体。

每个智能体包含：

- **适用场景**：用一句话说明该智能体擅长什么，例如“简单查询和比价”。AI 分配任务时会参考，见下文。
- **方式**：*双模型*（执行模型操作，规划模型负责计划并检查）或 *单模型*（由一个模型独自完成规划、操作和检查）。
- **执行模型**，以及双模型方式下的**规划模型**：该智能体使用的模型配置。未选择规划模型时，由执行模型兼任规划。
- **智能体指令**：您对该智能体的要求，与它使用哪些模型无关。模型配置中的**模型指令**则跟随模型，在每个使用该模型的智能体中生效；两者冲突时以智能体指令为准。

### 为每项任务选择智能体

默认智能体在后台分配任务时，可以根据 **适用场景** 从您的智能体中挑选：简单查询用轻量模型的智能体，困难任务用强力模型的智能体。被选中的智能体会作为子智能体，按自己的方式、模型和指令工作；未指定时，按默认智能体的设置工作。使用实时模型的智能体不会提供给它。

如果没有合适的智能体，AI 可以用您已有的模型配置为这次请求临时创建一个。它不能添加服务器或密钥，默认智能体的指令也始终有效。除非您在智能体配置中点击它旁边的 **保留**，否则关闭 MiniSkydive 后它就会消失。

## 子智能体

凡是既不需要您的窗口也不需要您的登录状态的工作，MiniSkydive 都会交给子智能体，不会妨碍您操作：

- **整个任务**，例如“在五家店里比价”“按日期重命名这个文件夹里的照片”。期间您可以照常使用屏幕、鼠标和键盘，完成后会告诉您结果。
- **您屏幕上的工作的一部分**，例如“把这张表里缺少的电话号码填上”。子智能体去查号码，MiniSkydive 同时在您的屏幕上做能做的部分，查到后再填进去。

子智能体在哪里工作取决于它需要什么：

| 需要 | 工作的地方 | 是否要等其他子智能体 |
|---|---|---|
| 网页 | 各自的隐藏浏览器（Google Chrome 或 Microsoft Edge） | 否 |
| 文件和命令 | 不需要屏幕 | 否 |
| 其他应用，即需要鼠标和键盘 | AI 专用屏幕（需要时打开） | 是，轮流使用一套鼠标和键盘 |

- 隐藏浏览器没有登录您的帐户，任务结束后其中的一切都会清除。下载的文件保留在该任务的文件夹中。
- 有些网站不允许隐藏浏览器访问。MiniSkydive 不会设法绕过：如果 AI 专用屏幕已开启，就在那里的普通浏览器中打开；否则会告诉您，或在任务离不开该网页时打开该屏幕。
- 要停止工作，请点击 **停止**、连按两次 `Esc`，或说“停下”。如果完全不需要，请把 **允许的最大子智能体数** 设为 0，并把 **AI 专用屏幕** 设为 **不允许**。

## AI 专用屏幕

当智能体需要鼠标和键盘时，这个屏幕会为此打开，不占用您的鼠标和键盘；不需要时不会打开。AI 会自行打开，之后一直保持打开，下次使用无需再次登录。不再需要时，请点击该窗口的 X 关闭。默认智能体中的 **AI 专用屏幕** 设置只决定是否允许 AI 使用这样的屏幕。它是这台电脑的第二个 Windows 会话，显示在一个可以遮住或最小化的窗口里，因此您自己的鼠标和键盘不受影响。子智能体在那里共用一套鼠标和键盘，轮流使用。

- 您自己屏幕上已打开的窗口和登录状态在那里并不存在。涉及它们的工作仍在您的屏幕上用您的鼠标和键盘完成。
- 如果您拒绝或关闭该窗口，MiniSkydive 会告诉您哪些没能完成，并且不会为同一个请求再次询问。
- 游戏或视频在该屏幕上说的话会被识别成文字，连同每句话开始的时间和当时的画面一起交给在那里工作的子智能体。两者都会发送给您的 AI 模型并写入记录。您听不到这些声音，除非在该屏幕自己的任务栏中打开声音。
- 打开时需要管理员批准和 Windows 帐户的密码（Microsoft 帐户则为该帐户的密码，PIN 无效）。MiniSkydive 不会看到也不会保存密码。
- 登录期间（约 90 秒）会暂时关闭随 Windows 启动的程序，以免它们重复运行；之后会自动恢复。如果期间电脑关机，则在下次启动 Windows 时恢复。
- 那里的浏览器是独立的，没有登录您的帐户。
- 关闭该屏幕会关闭其中的所有程序，未保存的内容将丢失。MiniSkydive 退出时它也会关闭。
- 如果正确的密码被拒绝，可能是这台电脑只记得旧密码。请在终端中运行一次 `runas /user:"MicrosoftAccount\您的邮箱" winver`，然后重试。

## 用命令行控制应用

MiniSkydive 运行时，可以在安装目录的终端或脚本中用 `skydive-agent app` 控制它：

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

`profile` 和 `agent` 还支持 `list`、`set` 和 `delete`，`--help` 会说明每个命令。结果都是 JSON；被拒绝时退出码为 1。更改的检查和保存方式与设置窗口相同。如果设置窗口或 API 抽屉已打开，更改会立即显示在其中；您在其中修改但尚未保存的内容会保持原样，也不会被一并保存。

**也可以直接让 AI 来做**：“新建一个 OpenRouter 配置”“换成深色主题”“以后用 Research 智能体”。它使用同样的命令，并且只在你要求时才使用。AI 看不到 API 密钥：新配置会使用你为同一服务器保存的密钥，否则 AI 会打开设置让你自己输入。`--key` 会在终端中询问密钥且不显示。实时模型不能运行命令，因此做不到这一点。

这些命令只在本机发送到 `POST /v1/app`。与其他本地 API 一样，它没有登录，因此本机上运行的任何程序都可以使用。macOS 和 Linux 应用只支持 `status`、`listen`、`send` 和 `stop`。

### 安全与费用设置

位于 **设置 → 通用**；在那里选择之前，以 `config.toml` 为准。更改立即生效，对正在进行的任务也一样。

| 设置 | 名称 | 默认 |
|---|---|---|
| 发送、付款或删除前先询问 | `confirm_actions` | 开 |
| 在截图中遮盖密码和卡号 | `hide_secrets` | 开 |
| 每日费用上限（美元） | `daily_limit_usd` | 5（0 = 不限） |
| 按名称点击按钮（在 **交互** 中） | `read_controls` | 开 |

也可以用 `app settings set daily_limit_usd 10`，或直接让 AI 修改。但任何 `app` 命令都不能关闭 `confirm_actions` 或 `hide_secrets`，否则网页可能诱使 AI 这样做：只有您能在设置窗口中关闭。如果导入的设置文件会关闭其中一项，导入前会提示您。这并不能阻止本机上的其他程序，因为本地 API 没有登录。

前两项只是安全网，不能保证万无一失：没有名称或名称特殊的按钮、由脚本执行的删除等不会询问；图片、PDF 和正文中的号码不会被遮盖。如果旁边有其他人说话，请在设置中录入您的声音，否则任何人说的“是”都算数。详见英文说明：[Asking you first](windows.md#asking-you-first)、[Passwords and card numbers in screenshots](windows.md#passwords-and-card-numbers-in-screenshots)。

### 历史记录保留多久

`runs/` 保存对话、操作和截图，并用您的 Windows 帐户加密。默认一直保留；可以在 **设置 → 通用 → 历史记录** 中选择期限（也可以用 `app settings set history_days 30`，或 `config.toml` 中的 `history_days`；0 = 一直保留）。之后，超过期限的内容会在选择约一分钟后以及每天一次被永久删除。智能体保存在其文件夹中的文件、持续性要求和任务记忆会保留。
