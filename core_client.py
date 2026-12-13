"""Client for the authenticated Atlas core bridge.

The room satellite remains usable if the core is offline. Shared memory and web
search prefer the core; callers can fall back to local behavior when needed.

A result carries core_unavailable=True whenever the core could not do its job
right now: no HTTP response at all, a 5xx, or a rejected token. After a call
gets no response, further calls fail fast for RETRY_SECONDS instead of each
waiting out a timeout while the core is asleep or off the network.
"""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

CORE_URL = os.environ.get("ATLAS_CORE_URL", "").strip().rstrip("/")
CORE_TOKEN = os.environ.get("ATLAS_CORE_TOKEN", "").strip()
# The core's slowest tool (connected_data) allows itself 45 s, so wait a little
# longer for an answer. A dead or sleeping core is caught by the much shorter
# connect timeout instead.
TIMEOUT_SECONDS = float(os.environ.get("ATLAS_CORE_TIMEOUT", "50"))
CONNECT_TIMEOUT_SECONDS = float(os.environ.get("ATLAS_CORE_CONNECT_TIMEOUT", "4"))
RETRY_SECONDS = float(os.environ.get("ATLAS_CORE_RETRY_SECONDS", "30"))
HEALTH_TIMEOUT_SECONDS = 5.0

_down_lock = threading.Lock()
_down_until = 0.0


def configured() -> bool:
    return bool(CORE_URL and CORE_TOKEN)


def call_core(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if not configured():
        return _unavailable("Atlas core bridge is not configured on this room satellite.")

    retry_in = _seconds_until_retry()
    if retry_in > 0:
        return _unavailable(
            f"Atlas core did not respond moments ago; trying again in {retry_in:.0f} s."
        )

    try:
        status, body = _request(
            "POST",
            "/tool",
            {"name": name, "arguments": arguments},
            read_timeout=TIMEOUT_SECONDS,
        )
    except (OSError, http.client.HTTPException) as exc:
        _mark_down()
        print(
            f"[core] No response from Atlas core ({type(exc).__name__}: {exc}); "
            f"failing fast for {RETRY_SECONDS:.0f} s",
            flush=True,
        )
        return _unavailable(f"Atlas core unavailable: {type(exc).__name__}")

    parsed = _json_dict(body)
    if 200 <= status < 300:
        if parsed is None:
            return _unavailable("Atlas core returned an invalid response.")
        return parsed

    message = _error_message(parsed)
    if status in (401, 403):
        print(
            f"[core] Atlas core rejected this room's token (HTTP {status}); "
            "check that ATLAS_CORE_TOKEN matches on the Pi and the core",
            flush=True,
        )
        return _unavailable(
            "Atlas core rejected this room's token.",
            auth_failed=True,
        )
    if status >= 500:
        return _unavailable(message or f"Atlas core returned HTTP {status}.")
    return {
        "ok": False,
        "core_unavailable": False,
        "error": message or f"Atlas core returned HTTP {status}.",
    }


def health() -> dict[str, Any]:
    if not configured():
        return {"ok": False, "error": "Atlas core bridge is not configured."}

    try:
        status, body = _request(
            "GET",
            "/health",
            read_timeout=min(TIMEOUT_SECONDS, HEALTH_TIMEOUT_SECONDS),
        )
    except (OSError, http.client.HTTPException) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    parsed = _json_dict(body)
    if status == 200 and parsed is not None:
        return {"ok": True, "response": parsed}
    return {"ok": False, "error": f"Atlas core returned HTTP {status}."}


def migrate_local_json(memory_path: Path) -> dict[str, Any]:
    """Import the old room JSON store into shared core memory exactly once.

    Progress is saved after every key, so a restart resumes where it stopped
    instead of re-sending (and overwriting) keys the core already holds. A key
    the core refuses, such as one that looks like a secret, is skipped for good;
    only an unavailable core defers the rest.
    """
    marker = memory_path.with_name(memory_path.name + ".migrated")
    progress_path = memory_path.with_name(memory_path.name + ".progress")
    if marker.exists():
        return {"ok": True, "skipped": True, "reason": "already migrated"}
    if not memory_path.exists():
        return {"ok": True, "skipped": True, "reason": "no local memory file"}
    if not configured():
        return {"ok": False, "deferred": True, "error": "core not configured"}

    try:
        payload = json.loads(memory_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"Could not read local memory: {exc}"}
    if not isinstance(payload, dict):
        return {"ok": False, "error": "Local memory JSON is not an object."}

    progress = _read_json(progress_path)
    done = set(progress.get("done", []))
    refused = dict(progress.get("refused", {}))

    imported = 0
    for raw_key, raw_value in payload.items():
        key = str(raw_key).strip()
        value = str(raw_value).strip()
        if not key or not value or key in done or key in refused:
            continue
        result = call_core(
            "remember_memory",
            {
                "key": key,
                "value": value,
                "category": "profile",
                "importance": 0.6,
                "pinned": False,
            },
        )
        if result.get("ok"):
            done.add(key)
            imported += 1
        elif result.get("core_unavailable"):
            return {
                "ok": False,
                "deferred": True,
                "imported": imported,
                "error": "Atlas core became unavailable during migration.",
            }
        else:
            refused[key] = str(result.get("error") or "refused by Atlas core")[:200]
        _write_private_json(progress_path, {"done": sorted(done), "refused": refused})

    _write_private_json(marker, {"imported": len(done), "refused": refused})

    backup = memory_path.with_name(memory_path.name + ".legacy")
    try:
        memory_path.replace(backup)
    except OSError:
        # Migration is still complete; keep the marker authoritative.
        pass
    try:
        progress_path.unlink()
    except OSError:
        pass

    return {"ok": True, "imported": imported, "refused": sorted(refused), "migrated": True}


def _unavailable(error: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "core_unavailable": True, "error": error, **extra}


def _request(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    read_timeout: float,
) -> tuple[int, bytes]:
    """Send one request. Raises OSError or HTTPException if no response arrives."""
    parts = urlsplit(CORE_URL)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise http.client.InvalidURL(f"ATLAS_CORE_URL is not an http(s) URL: {CORE_URL!r}")
    connection_class = (
        http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    )
    connection = connection_class(parts.hostname, parts.port, timeout=CONNECT_TIMEOUT_SECONDS)
    headers = {
        "Authorization": "Bearer " + CORE_TOKEN,
        "Accept": "application/json",
    }
    body = None
    if payload is not None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    try:
        connection.connect()
        connection.sock.settimeout(read_timeout)
        connection.request(method, parts.path + path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def _seconds_until_retry() -> float:
    with _down_lock:
        return max(0.0, _down_until - time.monotonic())


def _mark_down() -> None:
    global _down_until
    with _down_lock:
        _down_until = time.monotonic() + RETRY_SECONDS


def _json_dict(body: bytes) -> dict[str, Any] | None:
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _error_message(parsed: dict[str, Any] | None) -> str | None:
    if parsed is None:
        return None
    error = parsed.get("error")
    if isinstance(error, str) and error:
        return error[:500]
    return None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_private_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    try:
        os.chmod(temporary, 0o600)
    except OSError:
        pass
    temporary.replace(path)
