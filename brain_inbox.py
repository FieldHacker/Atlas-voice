"""Notes the user dictates for their Second Brain: "note that...", "add to my brain...".

Each note is appended as one JSON line to ~/.config/atlas/brain-inbox.jsonl (or ATLAS_BRAIN_INBOX_FILE):
an id, the time with its UTC offset, the text and an optional title. The Second Brain update on the PC
copies the file over scp and files each new note in its Inbox as a proposal, which the user accepts into an
arm or discards there, so nothing joins their notes unreviewed. The PC remembers which ids it has fetched,
so this file is only ever appended to.

Off unless ATLAS_BRAIN_INBOX=1. A note that looks like it holds a credential is refused, not trimmed: the
terms memory refuses, or anything search_brain would hide.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path

from brain_search import redact
from conversation import SECRET_TERMS

DEFAULT_PATH = Path.home() / ".config" / "atlas" / "brain-inbox.jsonl"
MAX_TEXT = 2000  # characters; a spoken note is far shorter
MAX_TITLE = 100


def inbox_enabled() -> bool:
    """Whether the user has turned on Second Brain notes for this room (ATLAS_BRAIN_INBOX=1)."""
    return os.environ.get("ATLAS_BRAIN_INBOX", "").strip().lower() in ("1", "true", "yes", "on")


def holds_secret(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in SECRET_TERMS) or redact(text) != text


class BrainInbox:
    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path or os.environ.get("ATLAS_BRAIN_INBOX_FILE") or DEFAULT_PATH).expanduser()
        self._lock = threading.Lock()

    def add(self, text: str, title: str | None = None, now: datetime | None = None) -> dict:
        text = str(text or "").strip()
        title = " ".join(str(title or "").split())[:MAX_TITLE].rstrip()
        if not text:
            return {"ok": False, "error": "There's nothing to note."}
        if len(text) > MAX_TEXT:
            return {"ok": False, "error": f"That's too long for one note (over {MAX_TEXT} characters). Split it or shorten it."}
        if holds_secret(f"{title}\n{text}"):
            return {"ok": False, "error": "Atlas will not save passwords, keys or other secrets to the Second Brain."}

        when = (now or datetime.now().astimezone()).isoformat(timespec="seconds")
        entry = {"id": uuid.uuid4().hex, "time": when, "text": text}
        if title:
            entry["title"] = title
        data = memoryview((json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8"))
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                try:
                    while data:
                        data = data[os.write(fd, data):]
                    os.fsync(fd)
                finally:
                    os.close(fd)
        except OSError as exc:
            return {"ok": False, "error": f"The note couldn't be saved on the room device: {exc.strerror or exc}."}
        return {
            "ok": True,
            "saved": {"title": title or None, "time": when},
            "where": "the user's Second Brain inbox. They review it before it joins their notes.",
        }


INBOX = BrainInbox()

NOTE_TO_BRAIN_TOOL = {
    "type": "function",
    "name": "note_to_brain",
    "description": (
        "Save a note to the user's Second Brain. It waits in an inbox until they review it. Only when "
        "they explicitly ask to note something or add it to their brain or their notes, such as 'note that the "
        "printer needs a new nozzle' or 'add to my brain that the lab is closed Friday'. Facts about him for "
        "Atlas to remember in conversation go to remember_memory instead."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The note as full sentences in their words, keeping every detail they gave.",
            },
            "title": {"type": "string", "description": "A short title of a few words, if one is obvious."},
        },
        "required": ["text"],
        "additionalProperties": False,
    },
}

INBOX_INSTRUCTIONS = (
    "Second Brain notes: when the user explicitly asks you to note something, take a note, or add something to "
    "their brain or their notes, call note_to_brain with the note as full sentences, keeping every detail they gave. "
    "Never save a note they didn't ask for, and never put a password, code or other secret in one. Once it "
    "saves, confirm in a few words that it's in their Second Brain inbox; if it's refused, say why. When they say "
    "'remember that' about himself, that's remember_memory, not a note."
)
