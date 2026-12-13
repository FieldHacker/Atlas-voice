"""Countdown timers and clock-time reminders that ring on the Atlas room speaker.

Timers run on the Pi, so they keep working while Atlas core is offline, and
their deadlines are saved to ~/.config/atlas so a service restart (an
update.sh deploy, say) does not lose them. While Atlas sleeps, a finished
timer rings for ATLAS_TIMER_RING_SECONDS and saying "Hey Atlas" stops it.
During a conversation the chime plays through the conversation's own speaker
queue and the model is told which timer finished.

Reminders are timers with a wall-clock deadline and a message. Atlas cannot
speak while it sleeps, so a due reminder rings like a timer and the message is
handed to the model on the next wake. The Pi has no battery-backed clock, so
saved timers are restored, and new reminders accepted, only once the system
clock has synced after a boot.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections import deque
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

import conversation as base

TIMERS_PATH = base.MEMORY_DIR / "timers.json"
MAX_TIMERS = 10
MAX_TIMER_SECONDS = 24 * 60 * 60
RECENT_SECONDS = 10 * 60
# A timer that came due while the service was down still rings on restart if
# it is at most this late; older ones are only reported as missed.
RESTORE_GRACE_SECONDS = 5 * 60
RING_SECONDS = float(os.getenv("ATLAS_TIMER_RING_SECONDS", "15"))
RING_GAP_SECONDS = 0.9
WAKE_NOTE_SECONDS = 90.0
MAX_REMINDERS = 20
MAX_REMINDER_DAYS = 31
# A reminder that rang while Atlas slept is still mentioned on a wake this late.
REMINDER_NOTE_SECONDS = 2 * 60 * 60
CLOCK_SYNC_WAIT_SECONDS = float(os.getenv("ATLAS_CLOCK_SYNC_WAIT_SECONDS", "300"))
TIMESYNC_FLAG = Path("/run/systemd/timesync/synchronized")

TIMER_TOOLS = [
    {
        "type": "function",
        "name": "set_timer",
        "description": (
            "Start a countdown timer on the Atlas room device. Convert the requested duration "
            "to whole seconds. It rings on the room speaker when it finishes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "duration_seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_TIMER_SECONDS,
                },
                "label": {
                    "type": "string",
                    "description": "Optional short name such as pasta or laundry.",
                },
            },
            "required": ["duration_seconds"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "set_reminder",
        "description": (
            "Set a reminder for a clock time on the Atlas room device, in the device's local "
            "time. It chimes on the room speaker when due and Atlas tells the user the "
            "message. Use set_timer instead for a duration such as 'in ten minutes'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "time": {
                    "type": "string",
                    "description": "Local 24-hour time HH:MM, such as 15:30.",
                },
                "date": {
                    "type": "string",
                    "description": (
                        "Optional local date YYYY-MM-DD. Omit for the next time the clock "
                        "reaches that time."
                    ),
                },
                "message": {
                    "type": "string",
                    "description": "What to remind the user of, such as call the dentist.",
                },
            },
            "required": ["time", "message"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "list_timers",
        "description": (
            "List running timers and pending reminders with the time remaining, plus those "
            "that finished in the last few minutes."
        ),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "type": "function",
        "name": "cancel_timer",
        "description": (
            "Cancel a running timer or pending reminder by label or id. Omit timer when only "
            "one is running; set all to true to cancel every timer and reminder."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "timer": {"type": "string"},
                "all": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
    },
]


def _plural(count: int, unit: str) -> str:
    return f"{count} {unit}" + ("" if count == 1 else "s")


def describe_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    parts = []
    if hours:
        parts.append(_plural(hours, "hour"))
    if minutes:
        parts.append(_plural(minutes, "minute"))
    if secs and not hours:
        parts.append(_plural(secs, "second"))
    return " ".join(parts) or "0 seconds"


def describe_clock(timestamp: float, now: float) -> str:
    """A local time as spoken, with the day when it is not today."""
    when = datetime.fromtimestamp(timestamp)
    today = datetime.fromtimestamp(now).date()
    spoken = when.strftime("%I:%M %p").lstrip("0")
    if when.date() == today:
        return spoken
    if when.date() == today + timedelta(days=1):
        return f"{spoken} tomorrow"
    return f"{spoken} on {when.strftime('%A, %B')} {when.day}"


def reminder_deadline(time_text, date_text, now: float):
    """Resolve HH:MM and an optional YYYY-MM-DD in local time to a timestamp."""
    try:
        hour, minute = (int(part) for part in str(time_text).strip().split(":"))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError
    except (TypeError, ValueError):
        return None, "time must be a 24-hour local time such as 15:30."

    today = datetime.fromtimestamp(now).date()
    date_text = str(date_text or "").strip()
    if date_text:
        try:
            day = date.fromisoformat(date_text)
        except ValueError:
            return None, "date must look like 2026-10-24."
    else:
        day = today

    deadline = datetime(day.year, day.month, day.day, hour, minute).timestamp()
    if deadline <= now:
        if date_text:
            return None, "That time has already passed."
        tomorrow = today + timedelta(days=1)
        deadline = datetime(tomorrow.year, tomorrow.month, tomorrow.day, hour, minute).timestamp()
    if deadline - now > MAX_REMINDER_DAYS * 24 * 60 * 60:
        return None, f"Reminders can be set up to {MAX_REMINDER_DAYS} days ahead."
    return deadline, ""


_clock_synced = False


def clock_synced() -> bool:
    """True once the system clock has synced since boot (or cannot be checked)."""
    global _clock_synced
    if _clock_synced or TIMESYNC_FLAG.exists():
        _clock_synced = True
        return True
    try:
        result = subprocess.run(
            ["timedatectl", "show", "--property=NTPSynchronized", "--value"],
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        _clock_synced = True  # no systemd to ask; trust the clock
        return True
    _clock_synced = result.returncode != 0 or result.stdout.strip() == "yes"
    return _clock_synced


def wait_for_clock_sync(
    *, synced=clock_synced, timeout=CLOCK_SYNC_WAIT_SECONDS, poll=2.0, sleep=time.sleep
) -> bool:
    """Block until the clock has synced or the timeout passes; returns whether it synced."""
    deadline = time.monotonic() + timeout
    while not synced():
        if time.monotonic() >= deadline:
            return False
        sleep(poll)
    return True


class TimerManager:
    """Thread-safe countdown timers whose deadlines survive restarts."""

    def __init__(
        self, on_finish, *, path=TIMERS_PATH, clock=time.time, clock_synced=clock_synced
    ) -> None:
        self._on_finish = on_finish
        self._path = path
        self._clock = clock  # wall clock, so saved deadlines mean the same after a restart
        self._clock_synced = clock_synced
        self._lock = threading.Lock()
        self._running: dict[str, dict] = {}
        self._handles: dict[str, threading.Timer] = {}
        self._finished: deque[dict] = deque(maxlen=10)
        self._missed_reminders: list[dict] = []
        self._unrestored: list | None = None  # saved entries not yet restored
        self._next_id = 1

    def start(self, seconds, label="") -> dict:
        try:
            seconds = int(seconds)
        except (TypeError, ValueError):
            return {"ok": False, "error": "duration_seconds must be a whole number of seconds."}
        if not 1 <= seconds <= MAX_TIMER_SECONDS:
            return {"ok": False, "error": "Timers can run from 1 second to 24 hours."}
        label = " ".join(str(label or "").split())[:60] or describe_duration(seconds)

        with self._lock:
            if self._count("timer") >= MAX_TIMERS:
                return {"ok": False, "error": f"At most {MAX_TIMERS} timers can run at once."}
            now = self._clock()
            timer = {"id": str(self._next_id), "label": label, "deadline": now + seconds}
            self._next_id += 1
            self._schedule(timer, now)
            self._save()
            return {"ok": True, "timer": self._describe(timer, now)}

    def remind(self, time_text, date_text, message) -> dict:
        message = " ".join(str(message or "").split())[:200]
        if not message:
            return {"ok": False, "error": "A reminder needs a message."}
        if not self._clock_synced():
            return {
                "ok": False,
                "error": (
                    "The room device's clock has not synced since it started, so a clock-time "
                    "reminder could go off at the wrong time. A timer for a duration still works."
                ),
            }

        with self._lock:
            if self._count("reminder") >= MAX_REMINDERS:
                return {"ok": False, "error": f"At most {MAX_REMINDERS} reminders can be set."}
            now = self._clock()
            deadline, error = reminder_deadline(time_text, date_text, now)
            if deadline is None:
                return {"ok": False, "error": error}
            reminder = {
                "id": str(self._next_id),
                "label": message[:60],
                "deadline": deadline,
                "kind": "reminder",
                "message": message,
            }
            self._next_id += 1
            self._schedule(reminder, now)
            self._save()
            return {"ok": True, "reminder": self._describe(reminder, now)}

    def cancel(self, target="", cancel_all=False) -> dict:
        target = " ".join(str(target or "").split()).lower()
        with self._lock:
            now = self._clock()
            running = [self._describe(t, now) for t in self._by_deadline()]
            if not self._running:
                return {"ok": False, "error": "No timers or reminders are running."}

            if cancel_all:
                ids = list(self._running)
            elif target:
                ids = self._matching(target)
            else:
                ids = list(self._running) if len(self._running) == 1 else []

            if not ids:
                error = (
                    f"No running timer matches '{target}'."
                    if target
                    else "Several are running; ask which one to cancel."
                )
                return {"ok": False, "error": error, "running": running}
            if len(ids) > 1 and not cancel_all:
                return {
                    "ok": False,
                    "error": "Several timers match; ask which one to cancel.",
                    "running": running,
                }

            cancelled = []
            for timer_id in ids:
                self._handles.pop(timer_id).cancel()
                cancelled.append(self._running.pop(timer_id)["label"])
            self._save()
        return {"ok": True, "cancelled": cancelled}

    def snapshot(self) -> dict:
        with self._lock:
            now = self._clock()
            running = [self._describe(t, now) for t in self._by_deadline()]
            finished = [
                {
                    "label": entry["label"],
                    "finished": describe_duration(now - entry["finished_at"]) + " ago",
                    "missed_while_offline": entry.get("missed", False),
                }
                for entry in self._finished
                if now - entry["finished_at"] <= RECENT_SECONDS
            ]
        return {"ok": True, "running": running, "recently_finished": finished}

    def take_missed_reminders(self) -> list[dict]:
        """Reminders that came due while Atlas was offline, each returned once."""
        with self._lock:
            missed, self._missed_reminders = self._missed_reminders, []
        return missed

    def restore(self) -> int:
        """Reschedule saved timers after a restart; returns how many are running.

        Call it once the clock has synced (see wait_for_clock_sync): before that
        a Pi's clock can be hours behind and every deadline would be wrong.
        """
        with self._lock:
            saved, self._unrestored = self._saved_entries(), []
            now = self._clock()
            for entry in saved:
                try:
                    timer = {
                        "id": str(entry["id"]),
                        "label": str(entry["label"]),
                        "deadline": float(entry["deadline"]),
                    }
                    if entry.get("kind") == "reminder":
                        timer["kind"] = "reminder"
                        timer["message"] = str(entry.get("message") or entry["label"])
                except (KeyError, TypeError, ValueError):
                    continue
                if timer["id"] in self._running:
                    # Set while restore waited for the clock; keep both.
                    timer["id"] = str(self._next_id)
                if timer["id"].isdigit():
                    self._next_id = max(self._next_id, int(timer["id"]) + 1)
                if now - timer["deadline"] > RESTORE_GRACE_SECONDS:
                    self._finished.append(
                        {"label": timer["label"], "finished_at": timer["deadline"], "missed": True}
                    )
                    if timer.get("kind") == "reminder":
                        self._missed_reminders.append(
                            {
                                "message": timer["message"],
                                "due": describe_clock(timer["deadline"], now),
                            }
                        )
                    print(f"[timers] '{timer['label']}' finished while Atlas was offline", flush=True)
                    continue
                self._schedule(timer, now)
            self._save()
            return len(self._running)

    def _schedule(self, timer: dict, now: float) -> None:
        handle = threading.Timer(max(0.0, timer["deadline"] - now), self._fire, args=(timer["id"],))
        handle.daemon = True
        self._running[timer["id"]] = timer
        self._handles[timer["id"]] = handle
        handle.start()

    def _fire(self, timer_id: str) -> None:
        with self._lock:
            timer = self._running.pop(timer_id, None)
            self._handles.pop(timer_id, None)
            if timer is None:  # cancelled while this thread was waking up
                return
            self._finished.append({"label": timer["label"], "finished_at": self._clock()})
            self._save()

        print(f"[timers] '{timer['label']}' finished", flush=True)
        try:
            if timer.get("kind") == "reminder":
                self._on_finish(timer["label"], reminder=timer["message"])
            else:
                self._on_finish(timer["label"])
        except Exception as exc:
            print(f"[timers] Alert failed: {type(exc).__name__}: {exc}", flush=True)

    def _matching(self, target: str) -> list[str]:
        if target in self._running:
            return [target]
        exact = [i for i, t in self._running.items() if t["label"].lower() == target]
        if exact:
            return exact
        return [i for i, t in self._running.items() if target in t["label"].lower()]

    def _by_deadline(self) -> list[dict]:
        return sorted(self._running.values(), key=lambda t: t["deadline"])

    def _saved_entries(self) -> list:
        if self._unrestored is None:
            saved = base._load_json_dict(self._path).get("timers", []) if self._path else []
            self._unrestored = saved if isinstance(saved, list) else []
        return self._unrestored

    def _count(self, kind: str) -> int:
        return sum(1 for t in self._running.values() if t.get("kind", "timer") == kind)

    def _describe(self, timer: dict, now: float) -> dict:
        remaining = max(0.0, timer["deadline"] - now)
        described = {
            "id": timer["id"],
            "kind": timer.get("kind", "timer"),
            "label": timer["label"],
            "remaining": describe_duration(remaining),
            "remaining_seconds": int(round(remaining)),
        }
        if timer.get("kind") == "reminder":
            described["at"] = describe_clock(timer["deadline"], now)
            described["message"] = timer["message"]
        return described

    def _save(self) -> None:
        if self._path is None:
            return
        data = {
            "timers": [
                {
                    key: t[key]
                    for key in ("id", "label", "deadline", "kind", "message")
                    if key in t
                }
                for t in self._by_deadline()
            ]
            # Until restore() runs, keep what the last run saved.
            + self._saved_entries()
        }
        try:
            base._save_json_dict(self._path, data)
        except OSError as exc:
            print(f"[timers] Could not save timers: {exc}", flush=True)


def chime_pcm(rate: int, gain: float = 1.0) -> bytes:
    """A soft two-note chime, about 0.6 s of mono PCM16."""

    def note(freq: float, seconds: float):
        t = np.arange(int(rate * seconds)) / rate
        envelope = np.minimum(1.0, t / 0.01) * np.exp(-5.0 * t)
        return np.sin(2 * np.pi * freq * t) * envelope

    # The user's volume level scales the chime, capped below clipping.
    gain = max(0.0, min(float(gain), 2.5))
    wave = np.concatenate([note(880.0, 0.22), note(1318.5, 0.4)]) * 0.35 * gain
    return (np.clip(wave, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


class TimerAlarm:
    """Room observer that rings finished timers without fighting over the speaker."""

    def __init__(self, runtime, *, ring_seconds: float = RING_SECONDS, clock=time.monotonic) -> None:
        self._runtime = runtime
        self._ring_seconds = ring_seconds
        self._clock = clock
        self._cond = threading.Condition()
        self._play_lock = threading.Lock()
        self._room = None
        self._standalone = 0  # rings that hold, or are waiting for, the speaker
        self._stop = False
        self._unacknowledged: list[tuple[str, str | None, float]] = []

    def ring(self, label: str, reminder: str | None = None) -> None:
        chime = chime_pcm(self._runtime.SPEAKER_RATE, self._runtime.output_gain_scale())
        with self._cond:
            room = self._room
            in_conversation = room is not None and room.play_alert(chime)
            if room is not None and not in_conversation:
                # The conversation is ending but still holds the speaker.
                self._cond.wait_for(lambda: self._room is not room, timeout=2.0)
                room = self._room
                in_conversation = room is not None and room.play_alert(chime)
            if not in_conversation:
                self._standalone += 1
                self._stop = False
                self._unacknowledged.append((label, reminder, self._clock()))

        if in_conversation:
            if reminder is None:
                room.add_note(f"The '{label}' timer just finished and chimed on the room speaker.")
            else:
                room.add_note(
                    f"A reminder is due now and chimed on the room speaker: {reminder}. "
                    "Tell the user in your next reply."
                )
            return

        try:
            with self._play_lock:
                self._ring_speaker(chime)
        finally:
            with self._cond:
                self._standalone -= 1
                self._cond.notify_all()

    def conversation_started(self, room) -> None:
        # Stop any ringing and wait for it to release the speaker before the
        # conversation opens its own output stream on the same device.
        with self._cond:
            self._room = room
            self._stop = True
            self._cond.wait_for(lambda: self._standalone == 0, timeout=1.0)

    def wake_notes(self) -> list[str]:
        now = self._clock()
        with self._cond:
            entries, self._unacknowledged = self._unacknowledged, []
        labels = [
            label for label, reminder, at in entries
            if reminder is None and now - at <= WAKE_NOTE_SECONDS
        ]
        reminders = [
            (reminder, now - at) for _, reminder, at in entries
            if reminder is not None and now - at <= REMINDER_NOTE_SECONDS
        ]
        notes = []
        if labels:
            names = ", ".join(f"'{label}'" for label in labels)
            notes.append(
                f"Timer {names} just finished and was ringing until the user woke Atlas; the "
                "ringing has stopped. If they say stop, okay, or thanks, acknowledge it briefly."
            )
        if reminders:
            items = "; ".join(
                f"{reminder} (due {describe_duration(ago)} ago)" if ago >= 60 else reminder
                for reminder, ago in reminders
            )
            notes.append(
                f"These reminders came due and chimed while Atlas was asleep: {items}. "
                "Tell the user the reminder first, briefly, then help with what they ask."
            )
        return notes

    def conversation_ended(self, turns) -> None:
        del turns
        with self._cond:
            self._room = None
            self._cond.notify_all()

    def _ring_speaker(self, chime: bytes) -> None:
        runtime = self._runtime
        frame_bytes = runtime.SPEAKER_FRAME * 2
        pattern = chime + bytes(int(runtime.SPEAKER_RATE * RING_GAP_SECONDS) * 2)
        pattern += bytes(-len(pattern) % frame_bytes)
        frames = [pattern[i : i + frame_bytes] for i in range(0, len(pattern), frame_bytes)]

        if self._stop:
            return
        deadline = self._clock() + self._ring_seconds
        try:
            with runtime.sd.RawOutputStream(
                device=runtime.DEVICE,
                samplerate=runtime.SPEAKER_RATE,
                channels=1,
                dtype="int16",
                blocksize=runtime.SPEAKER_FRAME,
            ) as speaker:
                while self._clock() < deadline:
                    for frame in frames:
                        if self._stop:
                            speaker.abort()
                            return
                        speaker.write(frame)
        except Exception as exc:
            print(f"[timers] Could not ring the speaker: {type(exc).__name__}: {exc}", flush=True)


TIMER_INSTRUCTIONS = (
    "Timers: use set_timer for countdowns such as 'set a timer for ten minutes', "
    "converting the duration to whole seconds (up to 24 hours) and passing a short label "
    "when the user names one. Use set_reminder for a clock time such as 'remind me at 3 to "
    "call home', in this device's local time as 24-hour HH:MM; call get_current_time first "
    "when the day or a.m. versus p.m. is unclear, and ask if it is still ambiguous. Use "
    "list_timers for what is pending and cancel_timer to cancel either. Both ring on this "
    "room speaker even while Atlas is asleep and work when Atlas core is offline. Confirm "
    "a new timer or reminder in a few words, saying the reminder's time."
)
