"""Shared settings, local tools and the offline memory cache for Atlas room.

conversation_runtime builds the Realtime session and its tools on top of this
module; duplex_runtime runs the conversation itself.
"""

import json
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
from scipy.signal import resample_poly

from core_client import call_core, migrate_local_json


_DEVICE = os.getenv("ATLAS_AUDIO_DEVICE", "0").strip()
# A sounddevice index (python3 audio/device.py lists them) or part of a device name.
DEVICE = int(_DEVICE) if _DEVICE.isdigit() else _DEVICE

MIC_RATE = 16000
API_RATE = 24000
SPEAKER_RATE = 48000

MIC_FRAME = 320       # 20 ms
SPEAKER_FRAME = 960   # 20 ms

WARM_REFRESH_SECONDS = 50 * 60

MODEL = os.getenv("ATLAS_REALTIME_MODEL", "gpt-realtime")
VOICE = os.getenv("ATLAS_VOICE", "cedar")

MEMORY_DIR = Path.home() / ".config" / "atlas"
LEGACY_MEMORY_PATH = MEMORY_DIR / "memory.json"
MEMORY_CACHE_PATH = MEMORY_DIR / "memory_cache.json"
# Memory changes made while Atlas core was unreachable, replayed when it is back.
MEMORY_PENDING_PATH = MEMORY_DIR / "memory_pending.json"

_pending_lock = threading.Lock()
_replay_lock = threading.Lock()
# Tool calls from different responses can run at the same time; serialise the
# cache file's read-modify-write so one update cannot overwrite another.
_cache_lock = threading.Lock()


def resample_pcm16(data, up, down):
    samples = np.frombuffer(data, dtype=np.int16)

    converted = resample_poly(
        samples.astype(np.float32),
        up,
        down,
    )

    return np.clip(
        converted,
        -32768,
        32767,
    ).astype(np.int16).tobytes()


def _load_json_dict(path):
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[memory] Could not load {path.name}: {exc}", flush=True)
        return {}


def _save_json_dict(path, data):
    # The file's own folder, so stores other than the memory cache (timers,
    # room settings) and tests using a temporary folder save correctly.
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass

    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")

    os.chmod(temporary, 0o600)
    temporary.replace(path)

    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _local_cache():
    cache = _load_json_dict(MEMORY_CACHE_PATH)
    if cache:
        return cache
    return _load_json_dict(LEGACY_MEMORY_PATH)


def _cache_memory(key, value):
    with _cache_lock:
        cache = _local_cache()
        cache[key] = value
        _save_json_dict(MEMORY_CACHE_PATH, cache)


def _forget_cached_memory(key):
    with _cache_lock:
        cache = _local_cache()
        removed = key in cache
        cache.pop(key, None)
        _save_json_dict(MEMORY_CACHE_PATH, cache)
        return removed


def _search_cached_memory(query, limit=8):
    query_terms = [term for term in query.lower().split() if term]
    matches = []
    for key, value in _local_cache().items():
        haystack = f"{key} {value}".lower()
        score = sum(1 for term in query_terms if term in haystack)
        if score:
            matches.append((score, str(key), str(value)))
    matches.sort(key=lambda item: (-item[0], item[1]))
    return [
        {
            "key": key,
            "value": value,
            "category": "offline_cache",
            "importance": 0.5,
            "pinned": False,
        }
        for _, key, value in matches[:limit]
    ]


def _pending_ops():
    ops = _load_json_dict(MEMORY_PENDING_PATH).get("ops", [])
    if not isinstance(ops, list):
        return []
    return [
        op
        for op in ops
        if isinstance(op, dict)
        and op.get("tool") in ("remember_memory", "forget_memory")
        and op.get("key")
        and isinstance(op.get("arguments"), dict)
    ]


def _queue_pending(tool, key, arguments):
    """Keep an offline memory change for the core; the latest change per key wins."""
    with _pending_lock:
        ops = [op for op in _pending_ops() if op["key"] != key]
        ops.append({"id": uuid.uuid4().hex, "tool": tool, "key": key, "arguments": arguments})
        _save_json_dict(MEMORY_PENDING_PATH, {"ops": ops})


def _drop_pending(key):
    """The core now has the user's latest word on this key; never replay an older one."""
    with _pending_lock:
        ops = _pending_ops()
        remaining = [op for op in ops if op["key"] != key]
        if len(remaining) != len(ops):
            _save_json_dict(MEMORY_PENDING_PATH, {"ops": remaining})


def replay_pending_memory():
    """Send memory changes made while Atlas core was unreachable, oldest first.

    Safe to call at any time and from any thread. Stops at the first sign the
    core is still unavailable; a change the core refuses outright is dropped.
    """
    if not _replay_lock.acquire(blocking=False):
        return {"ok": True, "busy": True}
    try:
        with _pending_lock:
            ops = _pending_ops()
        if not ops:
            return {"ok": True, "sent": 0, "dropped": [], "remaining": 0}

        finished = set()
        sent = 0
        dropped = []
        for op in ops:
            with _pending_lock:
                # Skip a change superseded since the snapshot (the user just
                # set or forgot this key again while the core was up).
                if not any(current["id"] == op["id"] for current in _pending_ops()):
                    continue
            result = call_core(op["tool"], op["arguments"])
            if result.get("ok"):
                sent += 1
            elif result.get("core_unavailable"):
                break
            else:
                dropped.append(op["key"])
            finished.add(op["id"])

        with _pending_lock:
            # Re-read: a conversation may have queued new changes meanwhile.
            remaining = [op for op in _pending_ops() if op["id"] not in finished]
            _save_json_dict(MEMORY_PENDING_PATH, {"ops": remaining})

        if sent:
            print(f"[memory] Synced {sent} offline memory change(s) to Atlas core", flush=True)
        if dropped:
            print(f"[memory] Atlas core refused offline changes for: {', '.join(dropped)}", flush=True)
        return {"ok": True, "sent": sent, "dropped": dropped, "remaining": len(remaining)}
    finally:
        _replay_lock.release()


def migrate_legacy_memory():
    result = migrate_local_json(LEGACY_MEMORY_PATH)
    if result.get("migrated"):
        legacy_backup = LEGACY_MEMORY_PATH.with_name(LEGACY_MEMORY_PATH.name + ".legacy")
        legacy_data = _load_json_dict(legacy_backup)
        if legacy_data:
            # The cache is newer than the legacy file, so its entries win.
            with _cache_lock:
                merged = dict(legacy_data)
                merged.update(_load_json_dict(MEMORY_CACHE_PATH))
                _save_json_dict(MEMORY_CACHE_PATH, merged)
        print(
            f"[memory] Migrated {result.get('imported', 0)} local memories to Atlas core",
            flush=True,
        )
        if result.get("refused"):
            print(
                "[memory] Atlas core refused these legacy memories, which stay only in "
                f"{legacy_backup.name}: {', '.join(result['refused'])}",
                flush=True,
            )
    elif result.get("deferred"):
        print("[memory] Shared-memory migration deferred until Atlas core is reachable", flush=True)
    return result


def memory_context():
    cache = _local_cache()
    if not cache:
        return (
            "Persistent memory is available through the search_memory tool. "
            "No offline cached user facts are available."
        )

    lines = []
    for key, value in sorted(cache.items())[:12]:
        lines.append(f"- {key}: {value}")

    return (
        "Offline cached Atlas memories (shared core is authoritative when reachable):\n"
        + "\n".join(lines)
    )


def build_instructions():
    return (
        "You are Atlas, a concise and natural room voice assistant. "
        "Always speak English unless the user explicitly asks for another language. "
        "The user may begin speaking immediately after saying the wake phrase 'Hey Atlas'. "
        "Respond to the command that follows the wake phrase. Do not respond merely to the wake phrase. "
        "Never claim to have used a device, clock, location source, memory system, web search, connected account, or other tool "
        "unless you actually called the corresponding tool and received its result. "
        "When the user explicitly asks you to remember, save, commit to memory, or keep a personal fact for "
        "future conversations, call remember_memory. Do not save passwords, API keys, authentication tokens, "
        "financial account credentials, or other secrets. "
        "Use search_memory whenever prior user context would materially improve the answer. "
        "Use web_search for current or external public facts rather than guessing. "
        "Use connected_data for the user's private connected Gmail, calendar, drive, Outlook, Dropbox, Teams, SharePoint, or health data. "
        "Connected-data access is read-only; never claim to send, create, modify, move, or delete external data. "
        "Use get_current_time whenever the user asks for the current time or date.\n\n"
        + memory_context()
    )


TOOLS = [
    {
        "type": "function",
        "name": "remember_memory",
        "description": (
            "Persist one user fact or preference in shared Atlas memory. "
            "Use when the user explicitly asks Atlas to remember or save something."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "value": {"type": "string"},
                "category": {"type": "string"},
                "importance": {"type": "number", "minimum": 0, "maximum": 1},
                "pinned": {"type": "boolean"},
            },
            "required": ["key", "value"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "search_memory",
        "description": "Search shared Atlas memory for facts relevant to the current question.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 12},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "forget_memory",
        "description": "Delete a persistent Atlas memory when the user explicitly asks to forget it.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "web_search",
        "description": (
            "Search the live public web through the Atlas core for current or external information. "
            "Use for news, prices, schedules, changing facts, or explicit web lookup requests."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "connected_data",
        "description": (
            "Read from one of the user's private connected data sources through Atlas core. "
            "Use for Gmail, Google Calendar, Google Drive, Outlook email/calendar, Dropbox, Teams, SharePoint, or health data. "
            "This capability is read-only."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "enum": [
                        "gmail",
                        "google_calendar",
                        "google_drive",
                        "outlook_email",
                        "outlook_calendar",
                        "dropbox",
                        "teams",
                        "sharepoint",
                        "health"
                    ]
                },
                "query": {"type": "string"}
            },
            "required": ["source", "query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_current_time",
        "description": "Read the current date and time from the Atlas room device clock.",
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "Optional IANA timezone such as America/New_York.",
                }
            },
            "additionalProperties": False,
        },
    },
]


# Memory refuses anything that mentions a credential. Keep this list in step with the Atlas core
# (the core server). Notes for the Second Brain (brain_inbox.py) refuse the same terms.
SECRET_TERMS = (
    "password",
    "passcode",
    "api key",
    "api_key",
    "access token",
    "refresh token",
    "secret key",
    "credit card",
    "bank account",
    "social security",
)


def execute_tool(name, arguments):
    if name == "remember_memory":
        key = str(arguments.get("key", "")).strip()
        value = str(arguments.get("value", "")).strip()
        if not key or not value:
            return {"ok": False, "error": "Both key and value are required."}

        lowered = f"{key} {value}".lower()
        if any(term in lowered for term in SECRET_TERMS):
            return {"ok": False, "error": "Atlas will not persist credentials or secrets."}

        result = call_core("remember_memory", arguments)
        if result.get("ok"):
            _cache_memory(key, value)
            _drop_pending(key)
            result["storage"] = "shared_core"
            return result
        if result.get("core_unavailable"):
            _cache_memory(key, value)
            _queue_pending("remember_memory", key, dict(arguments, key=key, value=value))
            return {
                "ok": True,
                "storage": "offline_cache",
                "warning": (
                    "Atlas core is unavailable; this memory is saved on the room device "
                    "and will be shared when the core is reachable again."
                ),
                "memory": {"key": key, "value": value},
            }
        return result

    if name == "search_memory":
        query = str(arguments.get("query", "")).strip()
        limit = max(1, min(int(arguments.get("limit", 8)), 12))
        if not query:
            return {"ok": False, "error": "A memory search query is required."}

        result = call_core("search_memory", {"query": query, "limit": limit})
        if result.get("ok"):
            for item in result.get("results", []):
                if isinstance(item, dict) and item.get("key") and item.get("value"):
                    _cache_memory(str(item["key"]), str(item["value"]))
            result["storage"] = "shared_core"
            return result
        if result.get("core_unavailable"):
            return {
                "ok": True,
                "storage": "offline_cache",
                "warning": "Atlas core is unavailable; results may be incomplete.",
                "results": _search_cached_memory(query, limit),
            }
        return result

    if name == "forget_memory":
        key = str(arguments.get("key", "")).strip()
        if not key:
            return {"ok": False, "error": "A memory key is required."}

        result = call_core("forget_memory", {"key": key})
        if result.get("ok"):
            _forget_cached_memory(key)
            _drop_pending(key)
            result["storage"] = "shared_core"
            return result
        if result.get("core_unavailable"):
            removed = _forget_cached_memory(key)
            _queue_pending("forget_memory", key, {"key": key})
            return {
                "ok": True,
                "storage": "offline_cache",
                "warning": (
                    "Atlas core is unavailable; this is forgotten on the room device and "
                    "will be forgotten in shared memory when the core is reachable again."
                ),
                "forgotten": removed,
                "key": key,
            }
        return result

    if name == "web_search":
        query = str(arguments.get("query", "")).strip()
        if not query:
            return {"ok": False, "error": "A web search query is required."}
        result = call_core("web_search", {"query": query})
        if result.get("core_unavailable"):
            return {
                "ok": False,
                "error": "The Atlas core is offline, so live web search is temporarily unavailable.",
            }
        return result

    if name == "connected_data":
        source = str(arguments.get("source", "")).strip()
        query = str(arguments.get("query", "")).strip()
        if not source or not query:
            return {"ok": False, "error": "Both connected-data source and query are required."}
        result = call_core("connected_data", {"source": source, "query": query})
        if result.get("core_unavailable"):
            return {
                "ok": False,
                "error": "The Atlas core is offline, so connected private data is temporarily unavailable.",
            }
        return result

    if name == "get_current_time":
        timezone_name = str(arguments.get("timezone", "")).strip()

        if timezone_name:
            try:
                now = datetime.now(ZoneInfo(timezone_name))
            except ZoneInfoNotFoundError:
                return {"ok": False, "error": f"Unknown timezone: {timezone_name}"}
        else:
            now = datetime.now().astimezone()

        return {
            "ok": True,
            "iso": now.isoformat(),
            "display": now.strftime("%A, %B %d, %Y at %-I:%M:%S %p %Z"),
            "utc_offset": now.strftime("%z"),
        }

    return {"ok": False, "error": f"Unknown tool: {name}"}
