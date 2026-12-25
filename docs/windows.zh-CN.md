# MiniSkydive Windows 10/11 (x64) 使用指南

MiniSkydive 原生支持 Windows 10 / 11（x64），无 Electron 臃肿依赖，提供底部悬浮条、全屏鼠标穿透透明墨迹 / 字幕 / **虚拟 AI 鼠标光标（Virtual AI Cursor）**画布（`WS_EX_LAYERED | WS_EX_TRANSPARENT`，默认在 OBS 显示器采集和屏幕共享中可见（可在“设置 → 通用”中关闭），但始终不会出现在智能体自己的截图里，以免光标遮挡视觉识别）、高分屏 Per-Monitor DPI v2 零偏移坐标映射、Win32 `SendInput` 中文/Emoji 直接输入、原生全双工 **OpenAI Realtime** 与 **Google Gemini Live** 实时流式接口（自动兼容 Clash / v2rayN 系统代理），以及内置离线 `SenseVoice-Small int8` 本地流式语音识别。

智能体也可以把文字直接显示在屏幕上最合适的位置，而不再总是出现在悬浮条上方。直接说出想要的效果即可（“在屏幕中间用金色发光大字显示”）：字体、字号、粗细、斜体 / 下划线 / 删除线、字间距、对齐、旋转、不透明度、颜色或渐变、描边、阴影、发光、底板、入场动画与停留时长。文字和绘图最长可停留 10 分钟，也可以一直保留到您移除为止（“一直显示在那里”）：让智能体清除屏幕，或在画笔面板中点击 **清除标注**。新的请求和“停止”不会移除它们，退出应用则会。

智能体还可以用整套绘画工具直接在屏幕上作画：钢笔、马克笔、铅笔、炭笔、蜡笔、画笔、油画、书法笔、霓虹、荧光笔、水彩与喷枪，各自具有真实的质感与透明度；图形可以填色，任何笔触都可以设置渐变和不透明度。既可以做简单标注（“把这句话用荧光笔标出来”），也可以画完整的画（“用油画画一幅群山日落”）；说“清除画笔”即可清除。这些质感目前仅在 Windows 上绘制：macOS 会把同样的命令画成普通的钢笔 / 马克笔轮廓，Linux 与 Android 应用暂不支持这些绘画工具。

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
4. 直接开口或输入指令控制电脑；随时说“停下”、按 **`Esc`**，或在任务执行时将鼠标移到状态按钮上并点击 **停止** 即可打断，连按两次 **`Esc × 2`** 暂停监听。

## 方式二 · 从源码在 Windows 上运行

```bat
git clone https://github.com/MiG-NJU/MiniSkydive.git
cd MiniSkydive
windows\install_windows.bat
windows\start_windows.bat
```
