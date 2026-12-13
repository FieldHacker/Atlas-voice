import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import conversation

UNAVAILABLE = {"ok": False, "core_unavailable": True, "error": "Atlas core unavailable"}


class _FakeCore:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def __call__(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        return self.reply(name, arguments) if callable(self.reply) else dict(self.reply)


class OfflineMemorySyncTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name) / "atlas"
        patcher = patch.multiple(
            conversation,
            MEMORY_DIR=home,
            LEGACY_MEMORY_PATH=home / "memory.json",
            MEMORY_CACHE_PATH=home / "memory_cache.json",
            MEMORY_PENDING_PATH=home / "memory_pending.json",
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def use_core(self, reply):
        core = _FakeCore(reply)
        patcher = patch.object(conversation, "call_core", core)
        patcher.start()
        self.addCleanup(patcher.stop)
        return core

    def pending(self):
        return conversation._pending_ops()

    def test_offline_remember_is_cached_and_queued(self):
        self.use_core(UNAVAILABLE)
        result = conversation.execute_tool("remember_memory", {"key": "coffee", "value": "oat flat white"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["storage"], "offline_cache")
        self.assertIn("will be shared", result["warning"])
        self.assertEqual(conversation._local_cache(), {"coffee": "oat flat white"})
        self.assertEqual([(op["tool"], op["key"]) for op in self.pending()], [("remember_memory", "coffee")])

    def test_latest_offline_change_per_key_wins(self):
        self.use_core(UNAVAILABLE)
        conversation.execute_tool("remember_memory", {"key": "coffee", "value": "latte"})
        conversation.execute_tool("remember_memory", {"key": "city", "value": "Boston"})
        conversation.execute_tool("forget_memory", {"key": "coffee"})
        self.assertEqual(
            [(op["tool"], op["key"]) for op in self.pending()],
            [("remember_memory", "city"), ("forget_memory", "coffee")],
        )

    def test_replay_sends_changes_in_order_once_the_core_is_back(self):
        self.use_core(UNAVAILABLE)
        conversation.execute_tool("remember_memory", {"key": "city", "value": "Boston", "pinned": True})
        conversation.execute_tool("forget_memory", {"key": "coffee"})

        core = self.use_core({"ok": True})
        result = conversation.replay_pending_memory()
        self.assertEqual((result["sent"], result["remaining"]), (2, 0))
        self.assertEqual(
            core.calls,
            [
                ("remember_memory", {"key": "city", "value": "Boston", "pinned": True}),
                ("forget_memory", {"key": "coffee"}),
            ],
        )
        self.assertEqual(self.pending(), [])
        self.assertEqual(conversation.replay_pending_memory()["sent"], 0)

    def test_replay_stops_while_the_core_is_still_down(self):
        self.use_core(UNAVAILABLE)
        conversation.execute_tool("remember_memory", {"key": "a", "value": "1"})
        conversation.execute_tool("remember_memory", {"key": "b", "value": "2"})
        core = self.use_core(UNAVAILABLE)
        result = conversation.replay_pending_memory()
        self.assertEqual((result["sent"], result["remaining"]), (0, 2))
        self.assertEqual(len(core.calls), 1)

    def test_change_the_core_refuses_is_dropped(self):
        self.use_core(UNAVAILABLE)
        conversation.execute_tool("remember_memory", {"key": "wifi", "value": "guest network"})
        self.use_core({"ok": False, "error": "refused"})
        result = conversation.replay_pending_memory()
        self.assertEqual((result["dropped"], result["remaining"]), (["wifi"], 0))

    def test_online_change_supersedes_a_queued_offline_one(self):
        self.use_core(UNAVAILABLE)
        conversation.execute_tool("remember_memory", {"key": "coffee", "value": "latte"})
        self.use_core({"ok": True})
        conversation.execute_tool("remember_memory", {"key": "coffee", "value": "flat white"})
        self.assertEqual(self.pending(), [])

    def test_change_superseded_during_replay_is_not_sent(self):
        self.use_core(UNAVAILABLE)
        conversation.execute_tool("remember_memory", {"key": "a", "value": "old"})
        conversation.execute_tool("remember_memory", {"key": "b", "value": "old"})

        def core(name, arguments):
            if arguments["key"] == "a":
                # Meanwhile the user changes "b" in a live conversation.
                conversation._drop_pending("b")
            return {"ok": True}

        fake = self.use_core(core)
        conversation.replay_pending_memory()
        self.assertEqual([args["key"] for _, args in fake.calls], ["a"])

    def test_concurrent_cache_writes_keep_every_memory(self):
        import threading

        keys = [f"fact {i}" for i in range(40)]
        threads = [threading.Thread(target=conversation._cache_memory, args=(key, "value")) for key in keys]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(conversation._local_cache()), sorted(keys))

    def test_secret_like_memory_is_refused_locally(self):
        core = self.use_core(UNAVAILABLE)
        result = conversation.execute_tool("remember_memory", {"key": "garage passcode", "value": "1234"})
        self.assertFalse(result["ok"])
        self.assertEqual(core.calls, [])
        self.assertEqual(self.pending(), [])

    def test_finished_migration_merges_legacy_into_newer_cache(self):
        conversation.MEMORY_DIR.mkdir(parents=True)
        conversation.MEMORY_CACHE_PATH.write_text(json.dumps({"b": "new", "c": "offline"}))
        legacy_backup = conversation.LEGACY_MEMORY_PATH.with_name("memory.json.legacy")
        legacy_backup.write_text(json.dumps({"a": "legacy", "b": "old"}))

        with patch.object(conversation, "migrate_local_json", return_value={"ok": True, "migrated": True, "imported": 2, "refused": []}):
            conversation.migrate_legacy_memory()

        self.assertEqual(
            json.loads(conversation.MEMORY_CACHE_PATH.read_text()),
            {"a": "legacy", "b": "new", "c": "offline"},
        )


if __name__ == "__main__":
    unittest.main()
