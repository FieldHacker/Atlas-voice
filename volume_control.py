"""Spoken volume control layered over Atlas adaptive speaker gain.

"Atlas, louder" / "quieter" / "volume 3" set a 1-10 level saved on the room
device. The level scales the adaptive gain rather than replacing it, so Atlas
still answers a whisper more softly than normal speech at any level.
"""

from __future__ import annotations

import threading

import conversation as base

SETTINGS_PATH = base.MEMORY_DIR / "room_settings.json"
MIN_LEVEL = 1
MAX_LEVEL = 10
DEFAULT_LEVEL = 5
MAX_STEPS = 5
# Each step below the default is 3 dB quieter, so level 1 is 12 dB down.
DB_PER_QUIETER_LEVEL = 3.0
# Speech gain is capped at 1.5 (conversation_behavior.apply_pcm16_gain) to
# avoid distortion. Louder levels spread the headroom between Atlas's default
# gain and that cap evenly, so level 10 is as loud as Atlas can play cleanly
# and every level up to it is audibly louder than the one before.
LOUDEST_GAIN = 1.5

SET_VOLUME_TOOL = {
    "type": "function",
    "name": "set_volume",
    "description": (
        "Change how loudly Atlas speaks on the room speaker. Use change='up' or 'down' for "
        "louder or quieter (steps defaults to 1; use 2 or 3 for 'much louder'), or level for an "
        "exact 1-10 setting. Call with no arguments to read the current level."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "level": {"type": "integer", "minimum": MIN_LEVEL, "maximum": MAX_LEVEL},
            "change": {"type": "string", "enum": ["up", "down"]},
            "steps": {"type": "integer", "minimum": 1, "maximum": MAX_STEPS},
        },
        "additionalProperties": False,
    },
}


def level_scale(level: int, default_gain: float) -> float:
    """Gain multiplier for a level; 1.0 at the default level."""
    if level <= DEFAULT_LEVEL:
        return 10.0 ** (-(DEFAULT_LEVEL - level) * DB_PER_QUIETER_LEVEL / 20.0)
    headroom = max(1.0, LOUDEST_GAIN / default_gain)
    return headroom ** ((level - DEFAULT_LEVEL) / (MAX_LEVEL - DEFAULT_LEVEL))


def _clamp(level: int) -> int:
    return max(MIN_LEVEL, min(level, MAX_LEVEL))


class VolumeSetting:
    """The user's preferred loudness level, persisted on the room device."""

    def __init__(self, path=SETTINGS_PATH, *, default_gain: float = 0.78) -> None:
        self._path = path
        self._default_gain = default_gain
        self._lock = threading.Lock()
        self.level = self._load()
        self._scale = level_scale(self.level, default_gain)

    def scale(self) -> float:
        # Called for every audio delta, so this only reads a cached value.
        return self._scale

    def adjust(self, level=None, change=None, steps=1) -> dict:
        try:
            requested_level = None if level is None else int(level)
            steps = max(1, min(int(steps or 1), MAX_STEPS))
        except (TypeError, ValueError):
            return {"ok": False, "error": "level and steps must be whole numbers."}

        with self._lock:
            previous = self.level
            if requested_level is not None:
                target = requested_level
            elif change == "up":
                target = previous + steps
            elif change == "down":
                target = previous - steps
            else:
                return self._result(previous, previous)

            self.level = _clamp(target)
            self._scale = level_scale(self.level, self._default_gain)
            saved = self.level == previous or self._save()

        result = self._result(self.level, previous)
        if target > MAX_LEVEL:
            result["note"] = "Already at the loudest setting."
        elif target < MIN_LEVEL:
            result["note"] = "Already at the quietest setting."
        if not saved:
            result["warning"] = "The new level applies now but could not be saved for next time."
        return result

    def _result(self, level: int, previous: int) -> dict:
        return {
            "ok": True,
            "level": level,
            "previous_level": previous,
            "min_level": MIN_LEVEL,
            "max_level": MAX_LEVEL,
        }

    def _load(self) -> int:
        data = base._load_json_dict(self._path) if self._path else {}
        try:
            return _clamp(int(data.get("volume_level", DEFAULT_LEVEL)))
        except (TypeError, ValueError):
            return DEFAULT_LEVEL

    def _save(self) -> bool:
        if not self._path:
            return True
        data = base._load_json_dict(self._path)
        data["volume_level"] = self.level
        try:
            base._save_json_dict(self._path, data)
        except OSError as exc:
            print(f"[volume] Could not save volume level: {exc}", flush=True)
            return False
        return True
