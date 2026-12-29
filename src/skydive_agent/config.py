"""Typed configuration for skydive-agent (defaults -> TOML -> SKYDIVE_DS_* env overrides)."""
from __future__ import annotations

import ctypes
import math
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]")
_NON_VISIBLE_ASCII_RE = re.compile(r"[^\x21-\x7e]+")


def sanitize_ascii_field(raw: str | None) -> str:
    """Normalize mobile/macOS IME punctuation & strip non-ASCII/control/Option-key chars (e.g. '\\xdf' ß, '\\xa0')."""
    if not raw:
        return ""
    s = _UNICODE_DASH_RE.sub("-", raw).replace("：", ":").replace("／", "/").strip()
    return _NON_VISIBLE_ASCII_RE.sub("", s)


def sanitize_api_token(raw: str | None) -> str:
    """Strip whitespace and any non-ASCII bytes from HTTP Bearer tokens so httpx never fails ASCII header encoding."""
    return sanitize_ascii_field(raw)


def _safe_cwd() -> Path | None:
    """Return `Path.cwd()` or `None` if the process working directory was deleted/unmounted."""
    try:
        return Path.cwd()
    except OSError:
        return None


def _default_user_data_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Skydive-Agent"
    if sys.platform == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA")
        base = Path(local_appdata) if local_appdata else (Path.home() / "AppData" / "Local")
        return base / "MiniSkydive"
    return Path.home() / ".local" / "share" / "skydive-agent"


def system_speech_language() -> str:
    """ASR language for this computer's user: "ko" if its display language or region is Korean, else "" (detect).

    Detection is as accurate as a fixed language for English, Japanese and Chinese, but mishears short Korean;
    fixing "ko" for everyone would garble short English and Japanese instead.
    """
    if sys.platform == "win32":
        k32 = ctypes.windll.kernel32
        ids = (k32.GetUserDefaultUILanguage(), k32.GetUserDefaultLCID())
        return "ko" if any(i & 0x3FF == 0x12 for i in ids) else ""  # LANG_KOREAN
    if sys.platform == "darwin":  # apps started from Finder get no LANG
        try:
            cmd = ["defaults", "read", "-g", "AppleLanguages"]
            tags = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return ""
    else:
        tags = " ".join(os.environ.get(name, "") for name in ("LC_ALL", "LC_CTYPE", "LC_MESSAGES", "LANG"))
    return "ko" if re.search(r"\bko(?![a-z])", tags) else ""


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8790
    # Extra Host names (besides localhost and IP addresses) and extra browser origins that may use
    # the local API. Empty by default: only native clients and the brain's own /console page.
    allowed_hosts: list[str] = field(default_factory=list)
    allowed_origins: list[str] = field(default_factory=list)


@dataclass
class LLMConfig:
    dialect: str = "deepseek"  # OpenAI-compatible wire dialect ("deepseek" | "qwen4")
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "your-vision-model"
    api_key_env: str = "SKYDIVE_API_TOKEN"
    api_key_value: str = ""
    api_key_cleared: bool = False
    fallback_base_url: str = ""
    fallback_model: str = ""
    fallback_api_key_value: str = ""
    timeout_s: float = 60.0
    action_max_tokens: int = 4096  # Room for a picture of about 60 strokes; ordinary actions stop far earlier
    reflect_max_tokens: int = 6144
    reflect_reasoning_effort: str = "low"  # "none" (off; "low" where it cannot be turned off, with Sonnet 5.6 also asked to hardly think) | low | medium | high | xhigh | max
    reflect_effort_int: int | None = 25
    instructions: str = ""  # The user's own words for this model, after the system prompt
    web_search: bool = False  # Let Claude search the web on Anthropic's servers; other servers ignore it
    fast: LLMConfig | None = None  # Picks each action in normal mode, at its own effort; None = this one, not thinking

    def api_key(self) -> str | None:
        if self.api_key_cleared:
            return None
        if self.api_key_value:
            cleaned = sanitize_api_token(self.api_key_value)
            if cleaned:
                return cleaned
        for env_name in (
            self.api_key_env,
            "SKYDIVE_LLM_API_KEY",
            "SKYDIVE_API_TOKEN",
            "SKYDIVE_DS_LLM_API_KEY",
            "OPENAI_API_KEY",
        ):
            if env_name and (val := os.environ.get(env_name)):
                if cleaned := sanitize_api_token(val):
                    return cleaned
        return None


@dataclass
class ContextConfig:
    max_tokens: int = 131072  # 128K context window (auto-clamped if server advertises a smaller max_model_len)
    reserve_output_tokens: int = 4096
    evict_high_ratio: float = 0.90
    rollover_idle_ratio: float = 0.85  # Proactive rollover + background KV re-prefill once model output stops
    evict_target_ratio: float = 0.50  # Keep ~50% recent fast/slow interaction tail + compacted summary on rollover
    pin_prefix_tokens: int = 0  # 0 = lock System Prompt only (optional >0 pins earliest N tokens)
    keep_initial_frame: bool = False  # False = avoid pinning stale hours-old screenshots in 7x24 sessions
    compact_evicted_summary: bool = True
    prefill_on_rollover: bool = True
    max_summary_chars: int = 3200
    image_token_estimate: int = 900
    runs_dir: str = "runs"
    persistent_desktop_memory: bool = True  # Also learns how repeated desktop tasks are done (task_routes.jsonl)
    desktop_memory_id: str = "desktop"
    restore_recent_memory: bool = True
    keep_requests: bool = False  # True = carry on with ongoing requests ("subtitle every line") after a restart
    route_min_actions: int = 3  # Learn how a task is done if doing it once took at least this many screen actions
    route_max_mb: int = 10  # Size of task_routes.jsonl; the model sees only what may help with the request
    history_days: int = 0  # Delete conversations, actions and screenshots in runs_dir after this many days; 0 = never


@dataclass
class VADConfig:
    backend: str = "silero"  # silero (local CPU ONNX) | auto | energy
    sample_rate: int = 16000
    frame_ms: int = 30
    speech_dbfs: float = -38.0
    silero_threshold: float = 0.5
    silero_model_path: str = ""
    start_ms: int = 90
    hangover_ms: int = 450
    streaming_partial: bool = True
    partial_min_ms: int = 300
    partial_interval_ms: int = 250


@dataclass
class ASRConfig:
    mode: str = "local"  # local (built-in SenseVoice-Small int8) | http (remote OpenAI-compatible) | ws | auto | mock
    endpoint: str = "http://127.0.0.1:8001/v1/audio/transcriptions"
    model: str = "FunAudioLLM/SenseVoiceSmall"
    local_model_dir: str = ""
    api_key_env: str = "SKYDIVE_ASR_TOKEN"
    api_key_value: str = ""
    api_key_cleared: bool = False
    language: str = ""  # "" = detect per utterance; load_config turns "system" into system_speech_language()
    timeout_s: float = 15.0

    def api_key(self) -> str | None:
        if self.api_key_cleared:
            return None
        if self.api_key_value:
            cleaned = sanitize_api_token(self.api_key_value)
            if cleaned:
                return cleaned
        for env_name in (self.api_key_env, "SKYDIVE_ASR_API_KEY", "SKYDIVE_ASR_TOKEN", "SKYDIVE_DS_ASR_API_KEY"):
            if env_name and (val := os.environ.get(env_name)):
                if cleaned := sanitize_api_token(val):
                    return cleaned
        return None


@dataclass
class VoiceConfig:
    wake_enabled: bool = False  # True = ignore the microphone until a wake word is said
    # Clients show the first one in the user's language; the variants are what the ASR writes when the soft "h" is lost in noise
    wake_words: list[str] = field(
        default_factory=lambda: ["헤이 스카이", "페이 스카이", "케이 스카이", "에이 스카이", "hey sky"]
    )
    idle_timeout_s: float = 30.0  # Seconds without a running task before the wake word is needed again
    auto_standby: bool = True  # Need the wake word again before it plays sound; "rest" does that either way
    # Only used once a voice is enrolled: cosine similarity an utterance needs to count as that person
    speaker_threshold: float = 0.5
    speaker_model_path: str = ""  # Empty = download to the user data dir at first enrollment


@dataclass
class AIProfile:
    """One of the user's AIs, for sub-agents that work with another one than the chosen mode."""

    id: str
    name: str
    llm: LLMConfig


@dataclass
class ModeProfile:
    """An agent as the user sees it (a "mode" in earlier versions and in saved files): how a sub-agent works. The fields are those of the settings; `chosen` = the mode of the AI itself."""

    name: str
    agent_mode: str  # as `AgentConfig.mode`
    fast_profile: str  # id of the AI that acts
    planner_profile: str = ""  # id of the one that plans; empty = the same
    use_for: str = ""
    common_instructions: str = ""
    chosen: bool = False
    manages: bool = False  # the user wants this one as task manager; if none is, the AI chooses


@dataclass
class AgentConfig:
    max_steps_per_task: float = math.inf  # No limit: a task goes on while the planner says work is left
    fast_burst_max_steps: int = 24  # Fast closed-loop steps before escalating to slow planner/verifier
    mode: str = "normal"  # "normal" (`llm.fast` acts, `llm` plans and checks) | "deep" (`llm` picks every action)
    common_instructions: str = ""  # The user's own words for every model
    own_screen: bool = True  # An agent that needs a mouse and keyboard may open the AI's own screen for it (Windows)
    max_tasks: int = 1  # The most requests worked on at once, each with a lead of its own. 1 = a new one takes the place of the last
    max_agents: int = 3  # The most sub-agents at work at once. 0 = none, the AI does it alone, and only on its own screen
    profiles: list[AIProfile] = field(default_factory=list)  # Sent by the client, as are the modes
    modes: list[ModeProfile] = field(default_factory=list)
    reflect_mode: str = "smart"  # "smart" (skip slow only for pure non-GUI Q&A; ALWAYS verify GUI tasks) | "always"
    coord_space: str = "pixel"  # "pixel" (native WxH screenshot pixels) | "normalized" (0..1000)
    device_target: str = "auto"  # "auto" (macos/windows/linux host) | "macos" | "windows" | "linux" | "android" ("phone")
    adb_serial: str = ""  # Optional Android ADB device serial (e.g. "emulator-5554" or "192.168.1.20:5555")
    adb_path: str = "adb"
    dry_run: bool = True
    virtual_cursor: bool = True  # Show smooth click-through AI virtual pointer overlay on desktop shells
    show_thoughts: bool = False  # Ask for what the model is thinking; a client that shows it turns this on
    # Windows only
    read_controls: bool = True  # Tell the model the names of the buttons and fields, so that it can press them by name
    hide_secrets: bool = True  # Paint over passwords and card numbers in screenshots
    confirm_actions: bool = True  # Ask the user before sending, paying or deleting
    daily_limit_usd: float = 5.0  # Ask before the AI costs more than this on one day. 0 = no limit
    post_action_settle_ms: int = 250  # On Windows a click waits at most this long: less once its result is on screen
    post_action_fresh_timeout_ms: int = 400
    auto_capture_screen: bool = False
    # Continuous visual screen-change trigger (audio + vision dual-driven)
    proactive_screen_watch: bool = False
    watch_min_interval_s: float = 0.6
    watch_min_change_ratio: float = 0.03
    watch_post_action_cooldown_s: float = 0.8
    active_stream_min_interval_s: float = 0.12
    active_stream_min_change_ratio: float = 0.012
    think_frame_interval_ms: int = 180
    watch_max_edge: int = 1470
    jpeg_quality: int = 65
    # Streaming partial-speech speculative early execution
    early_action_on_partial: bool = True
    early_action_min_chars: int = 3
    early_action_max_per_utterance: int = 5
    # Slow-model memory recall & controlled bash tool loop
    allow_slow_bash: bool = True
    slow_bash_timeout_s: float = 30.0
    slow_max_tool_rounds: int = 12

    def llm_of(self, mode: ModeProfile) -> LLMConfig | None:
        """The model(s) of a mode as `AppConfig.llm`. None if its AI is gone."""
        llms = {p.id: p.llm for p in self.profiles}
        acting = llms.get(mode.fast_profile)
        if acting is None or mode.agent_mode == "deep":
            return acting
        return replace(llms.get(mode.planner_profile, acting), fast=acting)


@dataclass
class AppConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)


def _apply_section(target: Any, data: dict[str, Any]) -> None:
    for k, v in data.items():
        if hasattr(target, k):
            setattr(target, k, v)


def _load_local_env(env_path: Path) -> None:
    """Populate missing env vars from a local gitignored `.env.local` file."""
    if not env_path.is_file():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg = AppConfig()
    if path is not None:
        p = Path(path).expanduser().resolve()
        in_app_bundle = ".app/Contents/" in p.as_posix()
        if in_app_bundle:
            _load_local_env(_default_user_data_dir() / ".env.local")
        _load_local_env(p.parent / ".env.local")
        with p.open("rb") as fh:
            raw = tomllib.load(fh)
        for sec in ("server", "llm", "context", "vad", "asr", "voice", "agent"):
            if isinstance(raw.get(sec), dict):
                _apply_section(getattr(cfg, sec), raw[sec])
        if isinstance(cfg.voice.wake_words, str):
            cfg.voice.wake_words = [cfg.voice.wake_words]
        # Resolve relative runs_dir safely: never write inside a signed/read-only `.app` bundle or read-only DMG!
        runs_p = Path(cfg.context.runs_dir).expanduser()
        if not runs_p.is_absolute():
            base_dir = _default_user_data_dir() if (in_app_bundle or not os.access(p.parent, os.W_OK)) else p.parent
            cfg.context.runs_dir = str((base_dir / runs_p).resolve())
    else:
        runs_p = Path(cfg.context.runs_dir).expanduser()
        if not runs_p.is_absolute():
            cwd = _safe_cwd()
            if cwd is None or not os.access(cwd, os.W_OK):
                cfg.context.runs_dir = str((_default_user_data_dir() / runs_p).resolve())

    if v := os.environ.get("SKYDIVE_DS_HOST"):
        cfg.server.host = v
    if v := os.environ.get("SKYDIVE_DS_PORT"):
        cfg.server.port = int(v)
    if v := os.environ.get("SKYDIVE_DS_DIALECT"):
        cfg.llm.dialect = v
    if v := (os.environ.get("SKYDIVE_API_BASE_URL") or os.environ.get("SKYDIVE_DS_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")):
        cfg.llm.base_url = v.rstrip("/")
    if v := (os.environ.get("SKYDIVE_MODEL") or os.environ.get("SKYDIVE_DS_LLM_MODEL")):
        cfg.llm.model = v
    if v := (
        os.environ.get("SKYDIVE_LLM_API_KEY")
        or os.environ.get("SKYDIVE_API_TOKEN")
        or os.environ.get("SKYDIVE_DS_LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    ):
        cfg.llm.api_key_value = v
    if v := (os.environ.get("SKYDIVE_FALLBACK_API_BASE_URL") or os.environ.get("SKYDIVE_FALLBACK_LLM_BASE_URL")):
        cfg.llm.fallback_base_url = v.rstrip("/")
    if v := (os.environ.get("SKYDIVE_FALLBACK_MODEL") or os.environ.get("SKYDIVE_FALLBACK_LLM_MODEL")):
        cfg.llm.fallback_model = v
    if v := (os.environ.get("SKYDIVE_FALLBACK_API_TOKEN") or os.environ.get("SKYDIVE_FALLBACK_API_KEY")):
        cfg.llm.fallback_api_key_value = v
    if v := (os.environ.get("SKYDIVE_ASR_MODE") or os.environ.get("SKYDIVE_DS_ASR_MODE")):
        cfg.asr.mode = v
    if v := os.environ.get("SKYDIVE_LOCAL_ASR_DIR"):
        cfg.asr.local_model_dir = v
    if v := (os.environ.get("SKYDIVE_ASR_URL") or os.environ.get("SKYDIVE_DS_ASR_ENDPOINT")):
        cfg.asr.endpoint = v
    if v := (os.environ.get("SKYDIVE_ASR_MODEL") or os.environ.get("SKYDIVE_DS_ASR_MODEL")):
        cfg.asr.model = v
    if v := (
        os.environ.get("SKYDIVE_ASR_API_KEY")
        or os.environ.get("SKYDIVE_ASR_TOKEN")
        or os.environ.get("SKYDIVE_DS_ASR_API_KEY")
    ):
        cfg.asr.api_key_value = v
    if not 0 < cfg.agent.daily_limit_usd < 1e9:  # `inf` in the file means no limit too, but JSON cannot say it
        cfg.agent.daily_limit_usd = 0.0
    if cfg.asr.language == "system":
        cfg.asr.language = system_speech_language()
    if v := os.environ.get("SKYDIVE_DS_DRY_RUN"):
        cfg.agent.dry_run = v.lower() in {"1", "true", "yes", "on"}
    if v := (os.environ.get("SKYDIVE_TARGET") or os.environ.get("SKYDIVE_DEVICE_TARGET")):
        cfg.agent.device_target = v.strip().lower()
    if v := (os.environ.get("SKYDIVE_ADB_SERIAL") or os.environ.get("ANDROID_SERIAL")):
        cfg.agent.adb_serial = v.strip()
    if v := os.environ.get("SKYDIVE_ADB_PATH"):
        cfg.agent.adb_path = v.strip()
    return cfg
