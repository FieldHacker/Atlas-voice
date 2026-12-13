import json
import os
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import brain_search
from brain_search import BrainIndex, redact, snippet


def ms(day):
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


NOTES = [
    {"title": "Wake word tuning", "path": "Builds/Wake word tuning.md", "folder": "Builds", "tags": [],
     "created": ms("2026-08-01"), "updated": ms("2026-08-20")},
    {"title": "College essays", "path": "College/College essays.md", "folder": "College", "tags": [],
     "created": ms("2026-10-01"), "updated": ms("2026-11-30")},
    {"title": "Bench press log", "path": "Fitness/Bench press log.md", "folder": "Fitness", "tags": [],
     "created": ms("2026-03-01"), "updated": ms("2026-04-01")},
]
PASSAGES = [
    {"note": 0, "section": -1, "heading": "", "text": "Notes on the room hub's wake word."},
    {"note": 0, "section": 0, "heading": "How do I lower the wake word threshold?",
     "text": "Set the threshold to 0.15 and re-arm after 0.3 seconds. The key is sk-abcdefghijklmnopqrstuvwx1234."},
    {"note": 0, "section": 1, "heading": "Misses at night", "text": "The threshold was too high for a quiet voice."},
    {"note": 0, "section": 2, "heading": "False wakes from the TV", "text": "Turned the TV down instead."},
    {"note": 1, "section": 0, "heading": "Review my essays", "text": "Both essays need a concrete ending."},
    {"note": 1, "section": 1, "heading": "Relay of the supplement", "text": "Say less about the relay team."},
    {"note": 2, "section": 0, "heading": "Bench in March", "text": "Bench press went up to 185 for five."},
]


def write_index(path, notes=NOTES, passages=PASSAGES):
    Path(path).write_text(json.dumps({"app": "second-brain-index", "version": 1, "owner": "Test", "built": 0,
                                      "notes": notes, "passages": passages}), encoding="utf-8")


class BrainSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "brain-index.json"
        write_index(self.path)
        self.brain = BrainIndex(self.path)
        self.grant = patch.dict(os.environ, {"ATLAS_BRAIN_ARMS": "*"})
        self.grant.start()

    def tearDown(self):
        self.grant.stop()
        self.tmp.cleanup()

    def test_only_the_arms_user_shares_are_searched(self):
        with patch.dict(os.environ, {"ATLAS_BRAIN_ARMS": "Builds, college"}):
            found = self.brain.search("bench essays wake", limit=8)
            self.assertEqual({r["arm"] for r in found["results"]}, {"Builds", "College"})
            refused = self.brain.search("bench", arm="Fitness")
            self.assertFalse(refused["ok"])
            self.assertIn("isn't shared", refused["error"])
        with patch.dict(os.environ, {"ATLAS_BRAIN_ARMS": ""}):
            fresh = BrainIndex(self.path)
            off = fresh.search("wake")
            self.assertFalse(off["ok"])
            self.assertIn("isn't switched on", off["error"])
            self.assertEqual(fresh.passages, [])               # nothing was even read

    def test_the_passage_with_every_word_comes_first(self):
        found = self.brain.search("wake word threshold")
        self.assertTrue(found["ok"])
        self.assertEqual(found["results"][0]["section"], "How do I lower the wake word threshold?")
        self.assertEqual(found["results"][0]["note"], "Wake word tuning")
        self.assertEqual(found["results"][0]["arm"], "Builds")
        self.assertEqual(found["results"][0]["last_changed"], "2026-08-20")

    def test_words_match_at_the_start_of_words_only(self):
        sections = [r["section"] for r in self.brain.search("essay")["results"]]
        self.assertIn("Review my essays", sections)       # "essay" starts "essays"
        found = self.brain.search("lay")
        self.assertEqual(found["results"], [])              # but "lay" is not the start of "relay"
        self.assertIn("note", found)

    def test_one_note_gives_at_most_two_passages(self):
        found = self.brain.search("wake threshold", limit=8)
        self.assertEqual(sum(1 for r in found["results"] if r["note"] == "Wake word tuning"), 2)

    def test_arm_and_date_filters(self):
        self.assertEqual({r["arm"] for r in self.brain.search("bench essays wake", limit=8, arm="fitness")["results"]}, {"Fitness"})
        notes = {r["note"] for r in self.brain.search("bench essays wake", limit=8, after="2026-09-01")["results"]}
        self.assertEqual(notes, {"College essays"})
        notes = {r["note"] for r in self.brain.search("bench essays wake", limit=8, before="2026-03-31")["results"]}
        self.assertEqual(notes, {"Bench press log"})
        bad = self.brain.search("bench", before="last March")
        self.assertFalse(bad["ok"])
        self.assertIn("date", bad["error"])

    def test_credentials_in_passages_never_reach_the_conversation(self):
        text = json.dumps(self.brain.search("re-arm seconds"))
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwx1234", text)
        self.assertIn("[hidden]", text)

    def test_missing_unreadable_and_empty_queries_say_so(self):
        missing = BrainIndex(Path(self.tmp.name) / "nope.json").search("wake")
        self.assertFalse(missing["ok"])
        self.assertIn("brain-index.json", missing["error"])
        other = Path(self.tmp.name) / "other.json"
        other.write_text('{"app": "something-else"}', encoding="utf-8")
        self.assertFalse(BrainIndex(other).search("wake")["ok"])
        broken = Path(self.tmp.name) / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        self.assertFalse(BrainIndex(broken).search("wake")["ok"])
        self.assertFalse(self.brain.search("what is the")["ok"])
        self.assertTrue(self.brain.search("wake", limit="many")["ok"])

    def test_a_new_copy_of_the_index_is_picked_up(self):
        self.assertEqual(self.brain.search("argon")["results"], [])
        write_index(self.path, passages=PASSAGES + [{"note": 2, "section": 1, "heading": "Argon purge", "text": "Three cycles."}])
        os.utime(self.path, ns=(time.time_ns(), time.time_ns() + 1_000_000_000))
        self.assertEqual(self.brain.search("argon")["results"][0]["section"], "Argon purge")

    def test_preload_reads_the_index_and_tolerates_a_missing_one(self):
        self.brain.preload().join(5)
        self.assertEqual(len(self.brain.passages), len(PASSAGES))
        BrainIndex(Path(self.tmp.name) / "nope.json").preload().join(5)

    def test_snippets_stay_short_and_start_near_the_match(self):
        text = "filler " * 300 + "the glovebox purge needs three cycles " + "more filler " * 300
        cut = snippet(text, ["glovebox"])
        self.assertLessEqual(len(cut), brain_search.SNIPPET + 2)
        self.assertIn("glovebox purge", cut)
        self.assertTrue(cut.startswith("…") and cut.endswith("…"))

    def test_redaction_keeps_ordinary_text_and_paths(self):
        self.assertEqual(redact("password: hunter22 then"), "[hidden] then")
        self.assertEqual(redact("card 4111 1111 1111 1111 x"), "card [hidden] x")
        self.assertEqual(redact("Bearer abcdefghijklmnop1234567890"), "[hidden]")
        kept = "Paths like /home/pi/atlas-room/wakeword/listener.py, 555-555-0123 and 2026-05-03 stay."
        self.assertEqual(redact(kept), kept)


if __name__ == "__main__":
    unittest.main()
