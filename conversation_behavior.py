"""Local conversation-behavior helpers for Atlas room audio."""

from __future__ import annotations

import math
import re
from collections import deque

import numpy as np

STRONG_TERMINAL_PATTERNS = (
    r"\bthat'?s all\b",
    r"\bgood ?night\b",
    r"\bbye\b",
    r"\bnever ?mind\b",
    r"\bgo to sleep\b",
    r"\byou can sleep\b",
    r"\bstop listening\b",
)

SHORT_ACK_PATTERNS = (
    r"\bthanks\b",
    r"\bthank you\b",
)

CONTINUE_PATTERNS = (
    r"\bwait\b",
    r"\bhold on\b",
    r"\bhang on\b",
    r"\bstay awake\b",
    r"\bone more thing\b",
    r"\bdon'?t go to sleep\b",
)

QUESTION_HINTS = (
    "would you like",
    "do you want",
    "want me to",
    "should i",
    "which one",
    "what would you",
)


def pcm16_dbfs(data: bytes) -> float:
    """Return frame RMS in dBFS, clamped to a useful floor."""
    if not data:
        return -80.0
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return -80.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms <= 1e-6:
        return -80.0
    return max(-80.0, 20.0 * math.log10(rms / 32768.0))


def apply_pcm16_gain(data: bytes, gain: float) -> bytes:
    """Apply bounded digital gain without clipping."""
    if not data:
        return data
    gain = max(0.0, min(float(gain), 1.5))
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    samples *= gain
    return np.clip(samples, -32768, 32767).astype(np.int16).tobytes()


def _matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    lowered = (text or "").strip().lower()
    return any(re.search(pattern, lowered) for pattern in patterns)


def idle_timeout_for_context(
    user_text: str,
    assistant_text: str,
    *,
    normal_seconds: float = 8.0,
    question_seconds: float = 24.0,
    continue_seconds: float = 30.0,
    terminal_seconds: float = 1.5,
) -> float:
    """Choose a post-turn listening window from the conversational context."""
    user_text = (user_text or "").strip()
    assistant_text = (assistant_text or "").strip()

    if _matches_any(user_text, CONTINUE_PATTERNS):
        return continue_seconds
    if _matches_any(user_text, STRONG_TERMINAL_PATTERNS):
        return terminal_seconds

    # A short acknowledgement like "thanks" usually closes the exchange, but
    # "thanks, can you also..." should not force Atlas to sleep early.
    word_count = len(re.findall(r"\b\w+\b", user_text))
    if word_count <= 6 and _matches_any(user_text, SHORT_ACK_PATTERNS):
        return terminal_seconds

    assistant_lower = assistant_text.lower()
    if assistant_text.endswith("?") or any(hint in assistant_lower for hint in QUESTION_HINTS):
        return question_seconds

    return normal_seconds


class TurnLog:
    """Collect a conversation's transcripts in conversation order.

    User transcription finishes asynchronously, so it can arrive after Atlas's
    reply. Items are ordered by when the conversation created them, and each
    transcript is slotted into its item.
    """

    def __init__(self) -> None:
        self._order: list[str] = []
        self._texts: dict[str, tuple[str, str]] = {}

    def item_added(self, item_id: str) -> None:
        if item_id and item_id not in self._order:
            self._order.append(item_id)

    def transcript(self, item_id: str, role: str, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        key = item_id or f"_unknown_{len(self._texts)}"
        self.item_added(key)
        self._texts[key] = (role, text)

    def turns(self) -> list[tuple[str, str]]:
        return [self._texts[item_id] for item_id in self._order if item_id in self._texts]


class AdaptiveVolume:
    """Track local room/user level and choose a stable speaker gain per turn."""

    def __init__(
        self,
        *,
        default_gain: float = 0.78,
        min_gain: float = 0.28,
        max_gain: float = 1.00,
    ) -> None:
        self.min_gain = max(0.05, float(min_gain))
        self.max_gain = max(self.min_gain, float(max_gain))
        self.output_gain = max(self.min_gain, min(float(default_gain), self.max_gain))
        self.noise_floor_db = -60.0
        self._speech_levels: deque[float] = deque(maxlen=240)

    def observe(self, level_db: float, *, user_speaking: bool, assistant_speaking: bool) -> None:
        level_db = max(-80.0, min(float(level_db), 0.0))
        if user_speaking:
            self._speech_levels.append(level_db)
            return
        if assistant_speaking:
            return

        # Slow EMA so a single cough or first syllable does not redefine the room.
        self.noise_floor_db = (0.985 * self.noise_floor_db) + (0.015 * level_db)

    def begin_user_turn(self) -> None:
        self._speech_levels.clear()

    def finish_user_turn(self) -> tuple[float, float | None]:
        if len(self._speech_levels) < 3:
            return self.output_gain, None

        speech_db = float(np.percentile(np.asarray(self._speech_levels), 65))

        # Rough absolute mapping: whisper/far speech around -46 dBFS should be quiet;
        # close/loud speech around -20 dBFS should approach normal maximum gain.
        normalized = (speech_db + 46.0) / 26.0
        normalized = max(0.0, min(normalized, 1.0))
        target = self.min_gain + normalized * (self.max_gain - self.min_gain)

        # In a noisy room raise the floor modestly, but never exceed max_gain.
        noise_compensation = max(0.0, min((self.noise_floor_db + 55.0) / 100.0, 0.12))
        target = min(self.max_gain, target + noise_compensation)

        # Smooth between turns so volume does not jump on one unusual utterance.
        self.output_gain = (0.58 * self.output_gain) + (0.42 * target)
        self.output_gain = max(self.min_gain, min(self.output_gain, self.max_gain))
        return self.output_gain, speech_db
