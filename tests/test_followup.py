import unittest

from followup import RecentExchange


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class RecentExchangeTests(unittest.TestCase):
    def setUp(self):
        self.clock = _Clock()
        self.recent = RecentExchange(ttl_seconds=180, max_turns=4, clock=self.clock)

    def test_nothing_to_share_before_any_conversation(self):
        self.assertEqual(self.recent.wake_notes(), [])

    def test_recent_exchange_is_shared_on_the_next_wake(self):
        self.recent.conversation_ended([
            ("user", "What's the weather today?"),
            ("assistant", "Sunny and 72."),
        ])
        self.clock.now += 40
        notes = self.recent.wake_notes()
        self.assertEqual(len(notes), 1)
        self.assertIn("40 seconds ago", notes[0])
        self.assertIn("User: What's the weather today?", notes[0])
        self.assertIn("Atlas: Sunny and 72.", notes[0])

    def test_exchange_expires(self):
        self.recent.conversation_ended([("user", "Hi"), ("assistant", "Hello")])
        self.clock.now += 181
        self.assertEqual(self.recent.wake_notes(), [])
        # Expired turns are not resurrected by a later conversation.
        self.recent.conversation_ended([("user", "New topic")])
        self.assertNotIn("Hello", self.recent.wake_notes()[0])

    def test_follow_ups_chain_and_keep_only_the_latest_turns(self):
        self.recent.conversation_ended([("user", "one"), ("assistant", "two")])
        self.clock.now += 30
        self.recent.conversation_ended([("user", "three"), ("assistant", "four"), ("user", "five")])
        note = self.recent.wake_notes()[0]
        self.assertNotIn("User: one", note)
        for text in ("two", "three", "four", "five"):
            self.assertIn(text, note)

    def test_false_wake_does_not_extend_lifetime(self):
        self.recent.conversation_ended([("user", "Hi"), ("assistant", "Hello")])
        self.clock.now += 150
        self.recent.conversation_ended([])
        self.clock.now += 40
        self.assertEqual(self.recent.wake_notes(), [])

    def test_long_turns_are_clipped(self):
        self.recent.conversation_ended([("assistant", "word " * 500)])
        self.assertLess(len(self.recent.wake_notes()[0]), 700)

    def test_disabled_with_zero_ttl(self):
        recent = RecentExchange(ttl_seconds=0, clock=self.clock)
        recent.conversation_ended([("user", "Hi")])
        self.assertEqual(recent.wake_notes(), [])


if __name__ == "__main__":
    unittest.main()
