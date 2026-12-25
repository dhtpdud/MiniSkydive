"""Wake word matching on ASR text, and on-device speaker verification (sherpa-onnx CAM++ embeddings)."""
from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from ..config import VoiceConfig, _default_user_data_dir
from .asr import default_local_asr_dir, download_first

_SPEAKER_MODEL = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
_SPEAKER_MIRRORS = (
    f"https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{_SPEAKER_MODEL}",
    f"https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/{_SPEAKER_MODEL}",
)


def split_wake_word(text: str, words: list[str]) -> tuple[str, str] | None:
    """Return the text (before, after) the first wake word, or None if it was not said."""
    found: list[re.Match[str]] = []
    for word in words:
        letters = re.sub(r"\W", "", word)
        if not letters:
            continue
        # ASR spacing and punctuation vary ("헤이스카이", "헤이, 스카이야"), so only the letters have to match.
        pattern = r"\W*".join(map(re.escape, letters)) + r"(?:[야아](?!\w))?(?![A-Za-z])"
        if m := re.search(pattern, text, re.IGNORECASE):
            found.append(m)
    if not found:
        return None
    # The longest of those that start first: "스카이" must not leave the "헤이" of "헤이 스카이" as something said before
    m = min(found, key=lambda m: (m.start(), -m.end()))
    return re.sub(r"^\W+|\W+$", "", text[: m.start()]), re.sub(r"^\W+", "", text[m.end() :])


class SpeakerVerifier:
    """Checks that an utterance was spoken by the enrolled user. Only an averaged voice vector is stored, locally."""

    def __init__(self, cfg: VoiceConfig):
        self.cfg = cfg
        self.profile_path = Path(
            os.environ.get("SKYDIVE_VOICE_PROFILE") or _default_user_data_dir() / "voice_profile.npy"
        )
        self._extractor: Any = None
        self._lock = threading.Lock()
        self._profile: np.ndarray | None = None
        if self.profile_path.is_file():
            try:
                self._profile = np.load(self.profile_path, allow_pickle=False)
            except (OSError, ValueError, EOFError) as exc:
                print(f"[SPEAKER] WARNING: voice profile unreadable, enroll again ({exc})", flush=True)

    @property
    def enrolled(self) -> bool:
        return self._profile is not None

    def prepare(self) -> None:
        """Load the embedding model, downloading it (~27 MB) on first use."""
        with self._lock:
            if self._extractor is not None:
                return
            import sherpa_onnx

            path = Path(self.cfg.speaker_model_path or default_local_asr_dir().parent / "speaker" / _SPEAKER_MODEL)
            path = path.expanduser()
            if not path.is_file():
                download_first(_SPEAKER_MIRRORS, path, "speaker verification model")
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
                sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=2)
            )

    def _embed(self, pcm16k: bytes) -> np.ndarray | None:
        self.prepare()
        with self._lock:
            stream = self._extractor.create_stream()
            stream.accept_waveform(16000, np.frombuffer(pcm16k, dtype=np.int16).astype(np.float32) / 32768.0)
            stream.input_finished()
            if not self._extractor.is_ready(stream):
                return None  # too short to tell
            vec = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        return vec / max(float(np.linalg.norm(vec)), 1e-9)

    def score(self, pcm16k: bytes) -> float:
        """Cosine similarity to the enrolled voice; 0 when the audio is too short to tell."""
        vec = self._embed(pcm16k)
        score = float(vec @ self._profile) if vec is not None and self._profile is not None else 0.0
        print(f"[SPEAKER] score={score:.2f} ({len(pcm16k) / 32000:.1f}s)", flush=True)
        return score

    def enroll(self, samples: list[bytes]) -> bool:
        """Store the averaged voice of `samples`; False (nothing stored) if they do not sound like one person."""
        vecs = [self._embed(s) for s in samples]
        if not vecs or any(v is None for v in vecs):
            return False
        mean = np.mean(vecs, axis=0)
        mean /= max(float(np.linalg.norm(mean)), 1e-9)
        if min(float(v @ mean) for v in vecs) < self.cfg.speaker_threshold:
            return False
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.profile_path.with_name(self.profile_path.name + ".part")
        with tmp.open("wb") as fh:
            np.save(fh, mean)
        tmp.replace(self.profile_path)
        self._profile = mean
        return True

    def delete(self) -> None:
        self.profile_path.unlink(missing_ok=True)
        self._profile = None
