import asyncio
import unittest
from unittest.mock import patch

import wakeword.listener as listener


class WakeHandoffTests(unittest.TestCase):
    def test_room_defaults_are_sensitive_and_fast_to_rearm(self):
        self.assertLessEqual(listener.THRESHOLD, 0.20)
        self.assertLessEqual(listener.REARM_SECONDS, 0.30)
        self.assertGreaterEqual(listener.HANDOFF_CHUNKS, 1)


class StandbyRefreshTests(unittest.TestCase):
    def test_scheduled_refresh_never_rotates_a_live_conversation(self):
        rotated_during_conversation = []

        class Warm:
            async def rotate(self):
                rotated_during_conversation.append(standby.in_conversation)

        standby = listener.Standby(Warm())

        async def scenario():
            with patch.object(listener.conversation, "WARM_REFRESH_SECONDS", 0.01):
                refresh = asyncio.create_task(listener.refresh_standby_session(standby))
                standby.in_conversation = True
                await asyncio.sleep(0.1)
                self.assertEqual(rotated_during_conversation, [])

                standby.in_conversation = False
                await asyncio.sleep(0.1)
                refresh.cancel()
                await asyncio.gather(refresh, return_exceptions=True)

        asyncio.run(scenario())
        self.assertTrue(rotated_during_conversation)
        self.assertNotIn(True, rotated_during_conversation)

    def test_offline_memory_sync_runs_in_the_background(self):
        calls = []

        def replay():
            calls.append("replay")
            raise RuntimeError("core exploded")

        async def scenario():
            with patch.object(listener.conversation, "replay_pending_memory", replay):
                task = listener.sync_offline_memory()
                await task

        asyncio.run(scenario())  # a failing sync is logged, never raised
        self.assertEqual(calls, ["replay"])

    def test_scheduled_refresh_becomes_the_ready_task(self):
        class Warm:
            async def rotate(self):
                return "fresh"

        standby = listener.Standby(Warm())

        async def scenario():
            task = standby.rotate()
            self.assertIs(standby.ready_task, task)
            return await standby.ready_task

        self.assertEqual(asyncio.run(scenario()), "fresh")


if __name__ == "__main__":
    unittest.main()
