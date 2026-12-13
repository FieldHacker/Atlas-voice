"""The Atlas room runtime: Realtime session, tools and settings.

Everything the room assistant presents to OpenAI Realtime is defined here: the
tool list, the instructions and the session configuration, plus the warm
standby session. The conversation loop itself lives in duplex_runtime, which
reads its settings and audio streams from this module.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time

from openai import AsyncOpenAI

import conversation as base
import duplex_runtime
from brain_inbox import INBOX, INBOX_INSTRUCTIONS, NOTE_TO_BRAIN_TOOL, inbox_enabled
from brain_search import BRAIN, BRAIN_INSTRUCTIONS, granted_arms, search_brain_tool
from core_client import call_core
from followup import RecentExchange
import timers
from timers import TIMER_INSTRUCTIONS, TIMER_TOOLS, TimerAlarm, TimerManager
from volume_control import MAX_LEVEL, SET_VOLUME_TOOL, VolumeSetting

# duplex_runtime reads the audio streams and these helpers from this module, so
# tests can hand it a fake runtime instead.
import sounddevice as sd  # noqa: F401
from conversation_behavior import (  # noqa: F401
    AdaptiveVolume,
    apply_pcm16_gain,
    idle_timeout_for_context,
    pcm16_dbfs,
)

DEVICE = base.DEVICE
MIC_RATE = base.MIC_RATE
API_RATE = base.API_RATE
SPEAKER_RATE = base.SPEAKER_RATE
MIC_FRAME = base.MIC_FRAME
SPEAKER_FRAME = base.SPEAKER_FRAME
MODEL = base.MODEL
VOICE = base.VOICE
WARM_REFRESH_SECONDS = base.WARM_REFRESH_SECONDS
migrate_legacy_memory = base.migrate_legacy_memory
replay_pending_memory = base.replay_pending_memory

TRANSCRIPTION_MODEL = os.getenv("ATLAS_TRANSCRIPTION_MODEL", "gpt-transcribe")
SEMANTIC_EAGERNESS = os.getenv("ATLAS_SEMANTIC_VAD_EAGERNESS", "medium").strip().lower()
if SEMANTIC_EAGERNESS not in {"low", "medium", "high", "auto"}:
    SEMANTIC_EAGERNESS = "medium"
NORMAL_IDLE_SECONDS = float(os.getenv("ATLAS_IDLE_NORMAL_SECONDS", "8.0"))
QUESTION_IDLE_SECONDS = float(os.getenv("ATLAS_IDLE_QUESTION_SECONDS", "24.0"))
CONTINUE_IDLE_SECONDS = float(os.getenv("ATLAS_IDLE_CONTINUE_SECONDS", "30.0"))
TERMINAL_IDLE_SECONDS = float(os.getenv("ATLAS_IDLE_TERMINAL_SECONDS", "1.5"))
# While a tool call or model response is in flight the normal listen window is
# paused; this caps how long a stalled call can hold the conversation open.
BUSY_IDLE_LIMIT_SECONDS = float(os.getenv("ATLAS_IDLE_BUSY_LIMIT_SECONDS", "60.0"))
ECHO_GUARD_SECONDS = float(os.getenv("ATLAS_BARGE_IN_ECHO_GUARD_SECONDS", "0.20"))
DEFAULT_OUTPUT_GAIN = float(os.getenv("ATLAS_DEFAULT_OUTPUT_GAIN", "0.78"))
MIN_OUTPUT_GAIN = float(os.getenv("ATLAS_MIN_OUTPUT_GAIN", "0.28"))
MAX_OUTPUT_GAIN = float(os.getenv("ATLAS_MAX_OUTPUT_GAIN", "1.00"))

# The user's spoken volume level ("louder", "volume 3"), saved in
# ~/.config/atlas/room_settings.json. It scales the adaptive gain.
VOLUME = VolumeSetting(default_gain=DEFAULT_OUTPUT_GAIN)

APPLE_CALENDAR_TOOL = {
    "type": "function",
    "name": "apple_calendar",
    "description": (
        "Read events from the Apple Calendar app on the Atlas core. This is read-only. "
        "Use get_current_time first when a relative date such as today or tomorrow needs to be "
        "resolved, then pass exact ISO-8601 start/end timestamps with timezone offsets."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "start": {
                "type": "string",
                "description": "Inclusive ISO-8601 start date/time with timezone offset.",
            },
            "end": {
                "type": "string",
                "description": "Exclusive ISO-8601 end date/time with timezone offset.",
            },
            "search": {
                "type": "string",
                "description": "Optional text to match against event title, location, notes, or calendar name.",
            },
            "calendar": {
                "type": "string",
                "description": "Optional calendar-name filter.",
            },
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
            },
        },
        "required": ["start", "end"],
        "additionalProperties": False,
    },
}

APPLE_CALENDAR_CREATE_TOOL = {
    "type": "function",
    "name": "apple_calendar_create",
    "description": (
        "Create one event in Apple Calendar on the Atlas core. Use this only when the user "
        "explicitly asks to add, create, schedule, or put an event on their calendar. Resolve "
        "relative dates with get_current_time first. If end is omitted, Atlas core defaults an "
        "ordinary event to one hour and an all-day event to one day."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Event title."},
            "start": {
                "type": "string",
                "description": "ISO-8601 start date/time with timezone offset.",
            },
            "end": {
                "type": "string",
                "description": "Optional ISO-8601 end date/time with timezone offset.",
            },
            "calendar": {
                "type": "string",
                "description": "Optional exact Apple Calendar name. Omit to use the configured/default writable calendar.",
            },
            "location": {"type": "string", "description": "Optional event location."},
            "notes": {"type": "string", "description": "Optional event notes."},
            "all_day": {"type": "boolean", "description": "Whether this is an all-day event."},
        },
        "required": ["title", "start"],
        "additionalProperties": False,
    },
}

TOOLS = [dict(tool) for tool in base.TOOLS] + [
    APPLE_CALENDAR_TOOL,
    APPLE_CALENDAR_CREATE_TOOL,
    SET_VOLUME_TOOL,
    *TIMER_TOOLS,
]


def session_tools() -> list[dict]:
    """The tools offered to Realtime. search_brain only when the user has shared arms of the Second Brain,
    note_to_brain only when they have turned on Second Brain notes."""
    allowed = granted_arms()
    return (
        TOOLS
        + ([search_brain_tool(allowed)] if allowed else [])
        + ([NOTE_TO_BRAIN_TOOL] if inbox_enabled() else [])
    )

# Tools that go to the Atlas core and can take seconds (web search up to 30 s).
# Memory and clock tools answer in milliseconds and need no acknowledgement.
SLOW_TOOLS = ("web_search", "connected_data", "apple_calendar", "apple_calendar_create")
SLOW_TOOL_ACKNOWLEDGEMENT = (
    "Before calling "
    + ", ".join(SLOW_TOOLS)
    + ", first say a very short, natural acknowledgement in the same turn, such as "
    "'Let me check.' or 'One moment.', so the room is not silent while the lookup runs. "
    "Vary the wording, keep it to a few words, and do not acknowledge memory or clock tools."
)


def build_instructions() -> str:
    return (
        base.build_instructions()
        + "\n\nConversation behavior: mirror the user's vocal energy without exaggerating it. "
        "If the user whispers or speaks very softly, answer in a soft, whisper-like delivery. "
        "If the user speaks normally, use a normal room voice. Never shout. The user may interrupt "
        "you at any time; stop yielding the floor and respond to the interruption naturally. "
        "Do not force unnecessary follow-up questions when the request is complete. "
        + SLOW_TOOL_ACKNOWLEDGEMENT
        + " "
        "Use apple_calendar for events visible in the Apple Calendar app on the Atlas core. "
        "Apple Calendar can read events and create new ones; it cannot edit, move, or delete events."
        "\nApple Calendar writes: use apple_calendar_create only after an explicit user request "
        "to add, create, schedule, or put something on their calendar. A casual mention of a "
        "future activity is not permission to create an event. Resolve relative dates/times with "
        "get_current_time. If the requested date or time is materially ambiguous, ask rather than "
        "creating the wrong event. After a successful creation, briefly confirm the title and time. "
        "Do not claim to edit or delete Apple Calendar events; those actions are not enabled yet."
        f"\nVolume: the speaker volume is level {VOLUME.level} of {MAX_LEVEL}. When the user asks "
        "you to speak louder, quieter, or at a set level, call set_volume. The change applies "
        "immediately, so confirm in a few words. If they want it louder at level 10, suggest "
        "turning up the speaker itself.\n"
        + TIMER_INSTRUCTIONS
        + ("\n" + BRAIN_INSTRUCTIONS if granted_arms() else "")
        + ("\n" + INBOX_INSTRUCTIONS if inbox_enabled() else "")
    )


def execute_tool(name: str, arguments: dict) -> dict:
    if name == "apple_calendar":
        result = call_core("apple_calendar", arguments)
        if result.get("core_unavailable"):
            return {
                "ok": False,
                "error": "The Atlas core is offline, so Apple Calendar is temporarily unavailable.",
            }
        return result
    if name == "apple_calendar_create":
        result = call_core("apple_calendar_create", arguments)
        if result.get("core_unavailable"):
            return {
                "ok": False,
                "error": "The Atlas core is offline, so Apple Calendar cannot be changed right now.",
            }
        return result
    if name == "set_timer":
        return TIMERS.start(arguments.get("duration_seconds"), arguments.get("label", ""))
    if name == "set_reminder":
        return TIMERS.remind(
            arguments.get("time"), arguments.get("date", ""), arguments.get("message", "")
        )
    if name == "list_timers":
        return TIMERS.snapshot()
    if name == "cancel_timer":
        return TIMERS.cancel(arguments.get("timer", ""), bool(arguments.get("all", False)))
    if name == "set_volume":
        return VOLUME.adjust(arguments.get("level"), arguments.get("change"), arguments.get("steps", 1))
    if name == "search_brain":
        return BRAIN.search(
            arguments.get("query", ""),
            arguments.get("limit", 5),
            after=arguments.get("after"),
            before=arguments.get("before"),
            arm=arguments.get("arm"),
        )
    if name == "note_to_brain":
        if not inbox_enabled():
            return {"ok": False, "error": "Second Brain notes aren't switched on for this room."}
        return INBOX.add(arguments.get("text", ""), arguments.get("title"))
    return base.execute_tool(name, arguments)


def output_gain_scale() -> float:
    """Multiplier the conversation applies to its adaptive speaker gain."""
    return VOLUME.scale()


async def configure_realtime(conn) -> None:
    await conn.session.update(
        session={
            "type": "realtime",
            "model": MODEL,
            "output_modalities": ["audio"],
            "instructions": build_instructions(),
            "tools": session_tools(),
            "tool_choice": "auto",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": API_RATE},
                    "noise_reduction": {"type": "far_field"},
                    "transcription": {
                        "model": TRANSCRIPTION_MODEL,
                        "language": "en",
                    },
                    "turn_detection": {
                        "type": "semantic_vad",
                        "eagerness": SEMANTIC_EAGERNESS,
                        "create_response": True,
                        "interrupt_response": True,
                    },
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": API_RATE},
                    "voice": VOICE,
                },
            },
        }
    )


class WarmRealtime:
    """Keep a configured Realtime socket warm while idle audio remains local."""

    def __init__(self) -> None:
        self.client = AsyncOpenAI()
        self._manager = None
        self._connection = None
        self._lock = asyncio.Lock()

    @property
    def connection(self):
        return self._connection

    async def rotate(self):
        async with self._lock:
            started = time.perf_counter()
            print(
                "[standby] Opening fresh Realtime session; idle mic audio is OFF...",
                flush=True,
            )

            new_manager = self.client.realtime.connect(model=MODEL)
            try:
                new_connection = await new_manager.__aenter__()
                await configure_realtime(new_connection)
            except Exception as exc:
                try:
                    await new_manager.__aexit__(type(exc), exc, exc.__traceback__)
                except Exception:
                    pass
                if self._connection is not None:
                    print(
                        f"[standby] Refresh failed; keeping existing session: {exc}",
                        flush=True,
                    )
                    return self._connection
                raise

            old_manager = self._manager
            self._manager = new_manager
            self._connection = new_connection

            print(
                f"[standby] Realtime ready in {time.perf_counter() - started:.3f}s; "
                "idle mic audio is OFF",
                flush=True,
            )

            if old_manager is not None:
                try:
                    await old_manager.__aexit__(None, None, None)
                except Exception as exc:
                    print(f"[standby] Old session close warning: {exc}", flush=True)

            return new_connection

    async def close(self) -> None:
        async with self._lock:
            manager = self._manager
            self._manager = None
            self._connection = None
            if manager is not None:
                try:
                    await manager.__aexit__(None, None, None)
                except Exception:
                    pass
            try:
                await self.client.close()
            except Exception:
                pass


# The last few turns, kept in memory so a wake shortly after a conversation can
# continue it ("what about tomorrow?"). Never written to disk.
RECENT_EXCHANGE = RecentExchange()


# Countdown timers and reminders. They ring on the room speaker while Atlas
# sleeps and chime through the conversation while it is awake. Deadlines are
# saved to ~/.config/atlas/timers.json; restore_timers() reloads them at startup.
ALARM = TimerAlarm(sys.modules[__name__])
TIMERS = TimerManager(ALARM.ring)


def restore_timers(wait_for_clock=timers.wait_for_clock_sync) -> threading.Thread:
    """Reload saved timers in the background once the clock has synced."""

    def restore() -> None:
        if not wait_for_clock():
            print("[timers] Clock has not synced; restoring timers anyway", flush=True)
        try:
            restored = TIMERS.restore()
        except Exception as exc:
            print(f"[timers] Restore warning: {type(exc).__name__}: {exc}", flush=True)
            return
        if restored:
            print(f"[timers] Restored {restored} running timer(s)", flush=True)

    thread = threading.Thread(target=restore, name="restore-timers", daemon=True)
    thread.start()
    return thread


def preload_brain() -> threading.Thread | None:
    """Read the Second Brain index in the background at startup, if any of it is shared with Atlas."""
    return BRAIN.preload() if granted_arms() else None


def conversation_started(room) -> None:
    """Called before the conversation opens the speaker; stops any ringing."""
    ALARM.conversation_started(room)


def wake_notes() -> list[str]:
    """Context handed to the model as a system message when Atlas wakes."""
    return ALARM.wake_notes() + missed_reminder_notes() + RECENT_EXCHANGE.wake_notes()


def missed_reminder_notes() -> list[str]:
    missed = TIMERS.take_missed_reminders()
    if not missed:
        return []
    items = "; ".join(f"{entry['message']} (was due {entry['due']})" for entry in missed)
    return [
        f"These reminders came due while the Atlas room device was offline and never rang: "
        f"{items}. Tell the user about them first, briefly."
    ]


def conversation_ended(turns: list[tuple[str, str]]) -> None:
    """Receive one wake's transcript, as ordered (role, text) turns."""
    ALARM.conversation_ended(turns)
    RECENT_EXCHANGE.conversation_ended(turns)


async def run_conversation(warm, wake_time=None, ready_task=None, initial_audio=None) -> None:
    """Run one wake's conversation with this module's settings and tools."""
    await duplex_runtime.run_conversation(
        sys.modules[__name__],
        warm,
        wake_time=wake_time,
        ready_task=ready_task,
        initial_audio=initial_audio,
    )
