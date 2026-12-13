"""Search the user's Second Brain from the room.

The Second Brain builder saves every note and passage (a note's opening and each of its sections, so each
prompt of an imported chat with its answer) as plain text when run with --index. A copy of that file on
the Pi, ~/.config/atlas/brain-index.json (or ATLAS_BRAIN_INDEX), is all this needs. The search runs here,
so it works with the Atlas core offline, and only the few passages it returns go into the conversation.

Passages Atlas reads go to OpenAI Realtime with the rest of the conversation, so the search is opt-in and
scoped (opt-in integrations, explicit authorization for content and
destination): ATLAS_BRAIN_ARMS names the arms of the Second Brain that the user allows Atlas to search and
speak from, or * for all of them. Without it the tool is not offered at all. Unsetting it revokes the grant.

Ranking is BM25 over passages, and a word matches at the start of a word ("essay" finds "essays"), the
same as the search in the Second Brain page. The model writes the queries: "what did I decide about the
wake word?" becomes a search for "wake word threshold".
"""

from __future__ import annotations

import bisect
import json
import math
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path.home() / ".config" / "atlas" / "brain-index.json"
MAX_RESULTS = 8
PER_NOTE = 2  # passages from one note, so one long chat can't fill every result
SNIPPET = 600  # characters of each passage handed to the model

STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from how i if in is it its me my of on or so that the "
    "this to was what when where which who why with you your".split()
)
WORD = re.compile(r"[^\W_]+")

# Passages are the user's own chats, which can hold pasted keys or passwords. Anything that looks like a
# credential is replaced before it reaches the conversation (and so the speaker).
SECRETS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bsk-[A-Za-z0-9_-]{16,}",  # OpenAI and similar API keys
        r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})",
        r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
        r"\bAKIA[0-9A-Z]{16}\b",
        r"\bAIza[0-9A-Za-z_-]{35}\b",
        r"\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*",
        r"\b(?:password|passcode|passwd|pin|api[ _]key|access[ _]token|refresh[ _]token|secret[ _]key)\b\s*[:=]\s*\S+",
        r"\b\d(?:[ -]?\d){12,18}\b",  # card and account numbers
        r"\b\d{3}-\d{2}-\d{4}\b",  # social security numbers
    )
]
# A long run of letters and digits with no spaces is a key or token; one with several slashes is a path,
# which is worth saying.
LONG_TOKEN = re.compile(r"[A-Za-z0-9+/=_-]{32,}")


def _hide_token(match: re.Match) -> str:
    token = match.group(0)
    if token.count("/") > 1 or not re.search(r"\d", token) or not re.search(r"[A-Za-z]", token):
        return token
    return "[hidden]"


def redact(text: str) -> str:
    for pattern in SECRETS:
        text = pattern.sub("[hidden]", text)
    return LONG_TOKEN.sub(_hide_token, text)


def granted_arms() -> frozenset[str]:
    """The arms Atlas may search and speak from (ATLAS_BRAIN_ARMS), lowercased; {"*"} for all; empty if none."""
    raw = os.environ.get("ATLAS_BRAIN_ARMS", "").strip()
    if raw == "*":
        return frozenset({"*"})
    return frozenset(a.strip().lower() for a in raw.split(",") if a.strip())


def _day(value: str | None, name: str) -> float | None:
    """A YYYY-MM-DD date as milliseconds since 1970 (start of that day, UTC), or None."""
    if not value:
        return None
    try:
        return datetime.strptime(value.strip()[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000
    except ValueError as exc:
        raise ValueError(f"{name} must be a date like 2026-05-31") from exc


class BrainIndex:
    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path or os.environ.get("ATLAS_BRAIN_INDEX") or DEFAULT_PATH).expanduser()
        self._lock = threading.Lock()
        self._loaded_key = None
        self.notes: list[dict] = []
        self.passages: list[dict] = []
        self._text = ""
        self._starts: list[int] = []
        self._lengths: list[int] = []
        self._avg = 1.0

    def _load(self) -> None:
        """Read the index, or read it again if the file has changed since."""
        stat = self.path.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        with self._lock:
            if key == self._loaded_key:
                return
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("app") != "second-brain-index" or data.get("version") != 1:
                raise ValueError("not a Second Brain index (version 1)")
            notes, passages = data.get("notes") or [], data.get("passages") or []
            parts, starts, pos = [], [], 0
            for p in passages:
                part = f"{p.get('heading') or ''}\n{p.get('text') or ''}".lower()
                starts.append(pos)
                parts.append(part)
                pos += len(part) + 1
            self.notes, self.passages = notes, passages
            self._text = "\0".join(parts)  # one string to search, one separator between passages
            self._starts = starts
            self._lengths = [len(part) for part in parts]
            self._avg = (sum(self._lengths) / len(parts)) if parts else 1.0
            self._loaded_key = key

    def preload(self) -> threading.Thread:
        """Read the index in the background, so the first question doesn't wait for it."""

        def load() -> None:
            try:
                self._load()
                print(f"[brain] {len(self.passages)} passages from {len(self.notes)} notes ready", flush=True)
            except FileNotFoundError:
                print(f"[brain] No Second Brain index at {self.path}; search_brain will say so", flush=True)
            except Exception as exc:
                print(f"[brain] Index warning: {type(exc).__name__}: {exc}", flush=True)

        thread = threading.Thread(target=load, name="brain-index", daemon=True)
        thread.start()
        return thread

    def _counts(self, term: str) -> dict[int, int]:
        """Passage -> how many words in it start with term."""
        counts: dict[int, int] = {}
        text, starts = self._text, self._starts
        at = text.find(term)
        while at != -1:
            if at == 0 or not text[at - 1].isalnum():
                k = bisect.bisect_right(starts, at) - 1
                counts[k] = counts.get(k, 0) + 1
            at = text.find(term, at + len(term))
        return counts

    def search(self, query: str, limit: int = 5, after: str | None = None, before: str | None = None,
               arm: str | None = None, allowed: frozenset[str] | None = None) -> dict:
        allowed = granted_arms() if allowed is None else allowed
        if not allowed:
            return {"ok": False, "error": "Searching the Second Brain isn't switched on for this room."}
        if arm and "*" not in allowed and arm.strip().lower() not in allowed:
            return {"ok": False, "error": f"The {arm.strip()} part of the Second Brain isn't shared with Atlas."}
        try:
            self._load()
        except FileNotFoundError:
            return {
                "ok": False,
                "error": "The Second Brain index isn't on this device yet, so the notes can't be searched. "
                         f"It needs a copy of brain-index.json at {self.path}.",
            }
        except Exception as exc:
            return {"ok": False, "error": f"The Second Brain index on this device couldn't be read ({type(exc).__name__})."}
        terms = list(dict.fromkeys(t for t in WORD.findall(str(query or "").lower()) if len(t) > 1 and t not in STOPWORDS))
        if not terms:
            return {"ok": False, "error": "Give a few keywords to search for, such as 'wake word threshold'."}
        try:
            start, end = _day(after, "after"), _day(before, "before")
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if end is not None:
            end += 86_400_000  # through the end of that day
        want_arm = (arm or "").strip().lower()

        def note_ok(i: int) -> bool:
            note = self.notes[i] if 0 <= i < len(self.notes) else {}
            folder = str(note.get("folder", "")).lower()
            if "*" not in allowed and folder not in allowed:
                return False
            if want_arm and folder != want_arm:
                return False
            # a note counts if it was active at some point in the window: made before it ended, last
            # changed after it began
            if end is not None and (note.get("created") or 0) >= end:
                return False
            if start is not None and (note.get("updated") or note.get("created") or 0) < start:
                return False
            return True

        n = len(self.passages)
        per_term = [self._counts(t) for t in terms]
        idf = [math.log(1 + (n - len(c) + 0.5) / (len(c) + 0.5)) for c in per_term]
        k1, b = 1.2, 0.75
        scores: dict[int, float] = {}
        for p in set().union(*per_term):
            if not note_ok(self.passages[p].get("note", -1)):
                continue
            score, hits = 0.0, 0
            for j, counts in enumerate(per_term):
                f = counts.get(p, 0)
                if f:
                    hits += 1
                    score += idf[j] * f * (k1 + 1) / (f + k1 * (1 - b + b * self._lengths[p] / self._avg))
            # passages missing some of the words count half as much for each one missing
            scores[p] = score * 0.5 ** (len(terms) - hits)

        try:
            limit = max(1, min(MAX_RESULTS, int(limit or 5)))
        except (TypeError, ValueError):
            limit = 5
        results, per_note = [], {}
        for p in sorted(scores, key=scores.get, reverse=True):
            passage = self.passages[p]
            i = passage.get("note", -1)
            if per_note.get(i, 0) >= PER_NOTE:
                continue
            per_note[i] = per_note.get(i, 0) + 1
            results.append(self._result(passage, terms))
            if len(results) == limit:
                break
        answer = {"ok": True, "query": " ".join(terms), "matches": len(scores), "results": results}
        if not results:
            answer["note"] = "Nothing in the Second Brain matched. Try other words, or fewer."
        return answer

    def _result(self, passage: dict, terms: list[str]) -> dict:
        note = self.notes[passage.get("note", -1)] if 0 <= passage.get("note", -1) < len(self.notes) else {}
        when = note.get("updated") or note.get("created")
        return {
            "note": redact(note.get("title", "")),
            "arm": note.get("folder", ""),
            "last_changed": datetime.fromtimestamp(when / 1000, tz=timezone.utc).strftime("%Y-%m-%d") if when else "",
            "section": redact(passage.get("heading") or "") or "(opening)",
            "text": redact(snippet(passage.get("text") or "", terms)),
        }


def snippet(text: str, terms: list[str], size: int = SNIPPET) -> str:
    """Up to size characters of text around the first place one of the terms starts a word."""
    lower = text.lower()
    first = min((m.start() for t in terms for m in re.finditer(r"(?<![^\W_])" + re.escape(t), lower)), default=0)
    start = max(0, first - size // 4)
    if start:
        space = text.find(" ", start)
        start = space + 1 if 0 <= space < first else start
    end = min(len(text), start + size)
    if end < len(text):
        space = text.rfind(" ", start, end)
        end = space if space > start + size // 2 else end
    return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")


BRAIN = BrainIndex()


def search_brain_tool(allowed: frozenset[str]) -> dict:
    """The tool as offered to Realtime, naming the arms that are shared."""
    tool = json.loads(json.dumps(SEARCH_BRAIN_TOOL))
    if "*" not in allowed:
        tool["parameters"]["properties"]["arm"]["description"] = (
            "Only notes in this arm. Shared arms: " + ", ".join(sorted(allowed)) + "."
        )
    return tool


SEARCH_BRAIN_TOOL = {
    "type": "function",
    "name": "search_brain",
    "description": (
        "Search the user's Second Brain: their notes and past ChatGPT chats, as passages (each prompt they "
        "asked with its answer). Use it when they ask what they decided, worked on, asked, planned or were told "
        "before, such as 'what did I decide about the wake word?' or 'what was my bench in October?'. Pass a "
        "few specific keywords, not a sentence. If the results miss, search again with other words."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "A few keywords, such as 'wake word threshold'."},
            "arm": {
                "type": "string",
                "description": "Only notes in this arm (a top-level folder of the Second Brain), such as Fitness or Builds.",
            },
            "after": {"type": "string", "description": "Only notes active on or after this date, YYYY-MM-DD."},
            "before": {"type": "string", "description": "Only notes active on or before this date, YYYY-MM-DD."},
            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RESULTS, "description": "Passages to return (default 5)."},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

BRAIN_INSTRUCTIONS = (
    "Second Brain: when the user asks about their own past work, decisions, plans or conversations, call "
    "search_brain with a few keywords, and search again with other words if the passages miss. Answer from "
    "what it returns: what they decided or found, and roughly when (each passage has the date its note last "
    "changed). If nothing answers it, say you couldn't find it in their notes rather than guessing. Keep it "
    "spoken and short: never read passages out at length, and never read out anything marked [hidden]."
)
