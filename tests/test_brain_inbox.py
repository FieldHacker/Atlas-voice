import asyncio
import json
import os
import re
import stat
import tempfile
import threading
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import brain_inbox
import conversation
import conversation_runtime as runtime
from brain_inbox import BrainInbox


def session_payload():
    captured = {}

    async def update(*, session):
        captured["session"] = session

    asyncio.run(runtime.configure_realtime(types.SimpleNamespace(session=types.SimpleNamespace(update=update))))
    return captured["session"]


class BrainInboxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "atlas" / "brain-inbox.jsonl"
        self.inbox = BrainInbox(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def entries(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def test_each_note_is_one_line_in_the_format_the_pc_reads(self):
        evening = datetime(2026, 12, 4, 21, 30, tzinfo=timezone(timedelta(hours=-5)))
        first = self.inbox.add("The printer needs a new nozzle.", "  Printer   nozzle ", now=evening)
        second = self.inbox.add("Ask whether the lab is open over break.")
        self.assertTrue(first["ok"] and second["ok"])
        self.assertEqual(first["saved"], {"title": "Printer nozzle", "time": "2026-12-04T21:30:00-05:00"})

        a, b = self.entries()
        self.assertEqual(a, {"id": a["id"], "time": "2026-12-04T21:30:00-05:00",
                             "text": "The printer needs a new nozzle.", "title": "Printer nozzle"})
        self.assertNotIn("title", b)
        self.assertEqual(b["text"], "Ask whether the lab is open over break.")
        self.assertIsNotNone(datetime.fromisoformat(b["time"]).tzinfo)  # local time, with its offset
        for entry in (a, b):
            self.assertRegex(entry["id"], r"^[\w.-]{16,}$")  # the PC drops any other character from an id
        self.assertNotEqual(a["id"], b["id"])

    def test_the_file_is_readable_only_by_the_service_user(self):
        self.inbox.add("A note.")
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)

    def test_secrets_are_refused_not_saved(self):
        for text, title in (
            ("My school password is in the drawer.", None),
            ("Use sk-abcdefghijklmnopqrstuvwx for the test.", None),
            ("The card is 4111 1111 1111 1111.", None),
            ("Token Zx9Qw8Er7Ty6Ui5Op4As3Df2Gh1Jk0LmNb for the router.", None),
            ("Change it this weekend.", "Wi-Fi passcode"),
        ):
            result = self.inbox.add(text, title)
            self.assertFalse(result["ok"], text)
            self.assertIn("secrets", result["error"])
        self.assertFalse(self.path.exists())

    def test_memory_and_notes_refuse_the_same_terms(self):
        self.assertIs(brain_inbox.SECRET_TERMS, conversation.SECRET_TERMS)
        with patch.object(conversation, "call_core", side_effect=AssertionError("refused before the core")):
            for term in conversation.SECRET_TERMS:
                self.assertFalse(self.inbox.add(f"Reset the {term} for the lab account.")["ok"], term)
                refused = conversation.execute_tool("remember_memory", {"key": "lab", "value": f"{term} reset"})
                self.assertFalse(refused["ok"], term)
        self.assertFalse(self.path.exists())

    def test_empty_and_overlong_notes_are_refused(self):
        self.assertFalse(self.inbox.add("   ")["ok"])
        self.assertIn("too long", self.inbox.add("word " * 500)["error"])
        self.assertFalse(self.path.exists())
        saved = self.inbox.add("Short note.", "x" * 300)
        self.assertEqual(len(saved["saved"]["title"]), brain_inbox.MAX_TITLE)

    def test_notes_saved_at_the_same_time_stay_whole(self):
        threads = [threading.Thread(target=self.inbox.add, args=(f"Note {i}. " + "detail " * 60,)) for i in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        texts = sorted(entry["text"] for entry in self.entries())
        self.assertEqual(len(texts), 20)
        self.assertEqual(len({re.match(r"Note \d+", t).group(0) for t in texts}), 20)

    def test_a_write_failure_is_reported(self):
        blocker = Path(self.tmp.name) / "not-a-folder"
        blocker.write_text("")
        result = BrainInbox(blocker / "brain-inbox.jsonl").add("A note.")
        self.assertFalse(result["ok"])
        self.assertIn("couldn't be saved", result["error"])


class NoteToBrainToolTests(unittest.TestCase):
    def test_offered_only_when_notes_are_turned_on(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ATLAS_BRAIN_INBOX", None)
            self.assertNotIn("note_to_brain", [tool["name"] for tool in session_payload()["tools"]])
            self.assertNotIn("note_to_brain", runtime.build_instructions())
            refused = runtime.execute_tool("note_to_brain", {"text": "A note."})
            self.assertFalse(refused["ok"])
            self.assertIn("aren't switched on", refused["error"])
        with patch.dict(os.environ, {"ATLAS_BRAIN_INBOX": "1"}):
            names = [tool["name"] for tool in session_payload()["tools"]]
            self.assertEqual(names.count("note_to_brain"), 1)
            self.assertEqual(names[-1], "note_to_brain")
            self.assertIn(brain_inbox.INBOX_INSTRUCTIONS, runtime.build_instructions())
        self.assertEqual(brain_inbox.NOTE_TO_BRAIN_TOOL["parameters"]["required"], ["text"])

    def test_saves_on_the_room_device_without_the_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "brain-inbox.jsonl"
            with patch.object(runtime, "INBOX", BrainInbox(path)), \
                    patch.dict(os.environ, {"ATLAS_BRAIN_INBOX": "1"}), \
                    patch.object(runtime, "call_core", side_effect=AssertionError("notes must not call the core")), \
                    patch.object(conversation, "call_core", side_effect=AssertionError("notes must not call the core")):
                saved = runtime.execute_tool("note_to_brain", {"text": "The printer needs a new nozzle.", "title": "Nozzle"})
            self.assertTrue(saved["ok"])
            entry = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((entry["title"], entry["text"]), ("Nozzle", "The printer needs a new nozzle."))


if __name__ == "__main__":
    unittest.main()
