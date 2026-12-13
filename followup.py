"""Carry the last exchange into the next wake for natural follow-ups.

Every wake starts a fresh Realtime session, so "Hey Atlas, what about
tomorrow?" used to have nothing to refer to. If Atlas is woken again within
ATLAS_FOLLOWUP_SECONDS, the last few transcribed turns are handed to the new
session as a system note. They are kept in memory only and never written to
disk.
"""

from __future__ import annotations

import os
import threading
import time

FOLLOWUP_SECONDS = float(os.getenv("ATLAS_FOLLOWUP_SECONDS", "180"))
FOLLOWUP_MAX_TURNS = max(1, int(os.getenv("ATLAS_FOLLOWUP_MAX_TURNS", "6")))
MAX_TURN_CHARS = 400


def _clip(text: str) -> str:
    text = " ".join(str(text).split())
    if len(text) <= MAX_TURN_CHARS:
        return text
    return text[: MAX_TURN_CHARS - 3].rstrip() + "..."


def _describe_age(seconds: float) -> str:
    if seconds < 90:
        return f"{max(1, round(seconds))} seconds"
    return f"{round(seconds / 60)} minutes"


class RecentExchange:
    """Room observer that remembers the last few turns for a short time."""

    def __init__(
        self,
        *,
        ttl_seconds: float = FOLLOWUP_SECONDS,
        max_turns: int = FOLLOWUP_MAX_TURNS,
        clock=time.monotonic,
    ) -> None:
        self._ttl = ttl_seconds
        self._max_turns = max_turns
        self._clock = clock
        self._lock = threading.Lock()
        self._turns: list[tuple[str, str]] = []
        self._ended_at: float | None = None

    def conversation_ended(self, turns) -> None:
        # A wake with nothing said (a false wake) keeps the earlier exchange
        # without extending its lifetime.
        if not turns or self._ttl <= 0:
            return
        with self._lock:
            kept = self._turns if self._fresh() else []
            new_turns = [(role, _clip(text)) for role, text in turns]
            self._turns = (kept + new_turns)[-self._max_turns :]
            self._ended_at = self._clock()

    def wake_notes(self) -> list[str]:
        with self._lock:
            if not self._fresh():
                self._turns = []
                return []
            age = self._clock() - self._ended_at
            lines = [
                f"{'User' if role == 'user' else 'Atlas'}: {text}"
                for role, text in self._turns
            ]
        return [
            f"The user last spoke with Atlas {_describe_age(age)} ago. If this request "
            "follows up on that exchange (for example 'what about tomorrow?' or 'and the "
            "other one?'), continue from it; otherwise ignore it.\n" + "\n".join(lines)
        ]

    def _fresh(self) -> bool:
        return (
            bool(self._turns)
            and self._ended_at is not None
            and self._clock() - self._ended_at <= self._ttl
        )
