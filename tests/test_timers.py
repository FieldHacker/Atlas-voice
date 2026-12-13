import json
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import timers
from timers import (
    TimerAlarm,
    TimerManager,
    chime_pcm,
    describe_clock,
    describe_duration,
    reminder_deadline,
    wait_for_clock_sync,
)


class _Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class DescribeDurationTests(unittest.TestCase):
    def test_spoken_durations(self):
        self.assertEqual(describe_duration(45), "45 seconds")
        self.assertEqual(describe_duration(60), "1 minute")
        self.assertEqual(describe_duration(252), "4 minutes 12 seconds")
        self.assertEqual(describe_duration(3930), "1 hour 5 minutes")
        self.assertEqual(describe_duration(-3), "0 seconds")


class TimerManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "atlas" / "timers.json"
        self.finished = []

    def manager(self, clock=time.time):
        return TimerManager(self.finished.append, path=self.path, clock=clock)

    def save(self, *entries):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"timers": list(entries)}))

    def test_timer_rings_when_it_finishes(self):
        manager = self.manager()
        result = manager.start(1, "tea")
        self.assertTrue(result["ok"])
        self.assertEqual(result["timer"]["remaining"], "1 second")
        self.assertTrue(wait_for(lambda: self.finished == ["tea"]))

        snapshot = manager.snapshot()
        self.assertEqual(snapshot["running"], [])
        self.assertEqual(snapshot["recently_finished"][0]["label"], "tea")

    def test_unlabelled_timer_is_named_after_its_duration(self):
        manager = self.manager()
        self.assertEqual(manager.start(600)["timer"]["label"], "10 minutes")
        manager.cancel(cancel_all=True)

    def test_rejects_bad_durations_and_too_many_timers(self):
        manager = self.manager()
        for seconds in (0, 86_401, "ten", None):
            self.assertFalse(manager.start(seconds)["ok"], seconds)
        for _ in range(timers.MAX_TIMERS):
            self.assertTrue(manager.start(3600)["ok"])
        self.assertFalse(manager.start(3600)["ok"])
        manager.cancel(cancel_all=True)

    def test_list_is_sorted_by_time_remaining(self):
        clock = _Clock()
        manager = self.manager(clock)
        manager.start(900, "laundry")
        manager.start(300, "pasta")
        clock.now += 60
        running = manager.snapshot()["running"]
        self.assertEqual([t["label"] for t in running], ["pasta", "laundry"])
        self.assertEqual(running[0]["remaining"], "4 minutes")
        manager.cancel(cancel_all=True)

    def test_cancel_by_label_id_or_only_timer(self):
        manager = self.manager()
        pasta = manager.start(300, "Pasta")["timer"]["id"]
        manager.start(600, "laundry")

        self.assertFalse(manager.cancel()["ok"])  # two running: ambiguous
        self.assertEqual(manager.cancel("pasta")["cancelled"], ["Pasta"])
        self.assertFalse(manager.cancel(pasta)["ok"])
        self.assertEqual(manager.cancel()["cancelled"], ["laundry"])
        self.assertEqual(manager.cancel()["error"], "No timers or reminders are running.")

    def test_partial_label_match_and_ambiguity(self):
        manager = self.manager()
        manager.start(300, "pasta water")
        manager.start(600, "pasta sauce")
        result = manager.cancel("pasta")
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["running"]), 2)
        self.assertEqual(manager.cancel("sauce")["cancelled"], ["pasta sauce"])
        self.assertEqual(manager.cancel(cancel_all=True)["cancelled"], ["pasta water"])

    def test_cancelled_timer_never_rings(self):
        manager = self.manager()
        manager.start(1, "eggs")
        manager.cancel("eggs")
        time.sleep(1.2)
        self.assertEqual(self.finished, [])

    def test_running_timers_are_saved_privately(self):
        manager = self.manager()
        manager.start(600, "pizza")
        saved = json.loads(self.path.read_text())["timers"]
        self.assertEqual([t["label"] for t in saved], ["pizza"])
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        manager.cancel("pizza")
        self.assertEqual(json.loads(self.path.read_text())["timers"], [])

    def test_restore_resumes_running_timers(self):
        now = time.time()
        self.save({"id": "4", "label": "bread", "deadline": now + 600})
        manager = self.manager()
        self.assertEqual(manager.restore(), 1)
        running = manager.snapshot()["running"]
        self.assertEqual(running[0]["label"], "bread")
        self.assertAlmostEqual(running[0]["remaining_seconds"], 600, delta=2)
        # New timers do not reuse a restored id.
        self.assertEqual(manager.start(60)["timer"]["id"], "5")
        manager.cancel(cancel_all=True)

    def test_restore_rings_a_timer_that_came_due_during_a_restart(self):
        self.save({"id": "1", "label": "rice", "deadline": time.time() - 30})
        self.manager().restore()
        self.assertTrue(wait_for(lambda: self.finished == ["rice"]))

    def test_restore_reports_long_missed_timers_without_ringing(self):
        self.save(
            {"id": "1", "label": "roast", "deadline": time.time() - 3600 * 2},
            {"id": "2", "label": "broken"},
        )
        manager = self.manager()
        self.assertEqual(manager.restore(), 0)
        time.sleep(0.1)
        self.assertEqual(self.finished, [])
        self.assertEqual(json.loads(self.path.read_text())["timers"], [])


def local(year, month, day, hour=0, minute=0, second=0):
    return datetime(year, month, day, hour, minute, second).timestamp()


class ReminderTimeTests(unittest.TestCase):
    NOW = local(2026, 10, 23, 14, 0)  # a Friday afternoon

    def test_a_later_time_today(self):
        deadline, error = reminder_deadline("15:30", "", self.NOW)
        self.assertEqual(error, "")
        self.assertEqual(deadline, local(2026, 10, 23, 15, 30))

    def test_a_time_already_passed_today_means_tomorrow(self):
        deadline, _ = reminder_deadline("9:05", None, self.NOW)
        self.assertEqual(deadline, local(2026, 10, 24, 9, 5))

    def test_an_explicit_date(self):
        deadline, _ = reminder_deadline("08:00", "2026-10-30", self.NOW)
        self.assertEqual(deadline, local(2026, 10, 30, 8, 0))

    def test_bad_or_past_or_too_distant_times_are_refused(self):
        for time_text, date_text in (
            ("3pm", ""),
            ("24:00", ""),
            ("12:60", ""),
            (None, ""),
            ("10:00", "next friday"),
            ("10:00", "2026-10-22"),
            ("13:00", "2026-10-23"),
            ("10:00", "2027-01-01"),
        ):
            deadline, error = reminder_deadline(time_text, date_text, self.NOW)
            self.assertIsNone(deadline, (time_text, date_text))
            self.assertTrue(error)

    def test_spoken_times(self):
        self.assertEqual(describe_clock(local(2026, 10, 23, 15, 30), self.NOW), "3:30 PM")
        self.assertEqual(describe_clock(local(2026, 10, 24, 9, 0), self.NOW), "9:00 AM tomorrow")
        self.assertEqual(
            describe_clock(local(2026, 10, 30, 8, 0), self.NOW), "8:00 AM on Friday, October 30"
        )


class ClockSyncWaitTests(unittest.TestCase):
    def test_waits_until_the_clock_syncs(self):
        answers = iter([False, False, True])
        sleeps = []
        self.assertTrue(
            wait_for_clock_sync(synced=lambda: next(answers), timeout=60, sleep=sleeps.append)
        )
        self.assertEqual(len(sleeps), 2)

    def test_gives_up_after_the_timeout(self):
        self.assertFalse(
            wait_for_clock_sync(synced=lambda: False, timeout=0.05, poll=0.01, sleep=time.sleep)
        )


class ReminderManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "atlas" / "timers.json"
        self.finished = []

    def on_finish(self, label, reminder=None):
        self.finished.append((label, reminder))

    def manager(self, clock=time.time, synced=True):
        return TimerManager(
            self.on_finish, path=self.path, clock=clock, clock_synced=lambda: synced
        )

    def test_reminder_rings_with_its_message(self):
        # Two seconds ahead, rounded up to a whole minute by the HH:MM time,
        # so drive the clock instead: the reminder is due in about one second.
        start = datetime.now().replace(second=0, microsecond=0) + timedelta(minutes=1)
        clock = _Clock(start.timestamp() - 1)
        manager = self.manager(clock)
        result = manager.remind(start.strftime("%H:%M"), start.date().isoformat(), "Call  the dentist")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["reminder"]["message"], "Call the dentist")
        self.assertEqual(result["reminder"]["kind"], "reminder")
        self.assertTrue(wait_for(lambda: self.finished == [("Call the dentist", "Call the dentist")]))

    def test_reminders_are_listed_with_their_time_and_cancelled_like_timers(self):
        clock = _Clock(local(2026, 10, 23, 14, 0))
        manager = self.manager(clock)
        manager.start(600, "pasta")
        manager.remind("15:30", "", "move the car")
        running = manager.snapshot()["running"]
        self.assertEqual([t["kind"] for t in running], ["timer", "reminder"])
        self.assertEqual(running[1]["at"], "3:30 PM")
        self.assertEqual(manager.cancel("car")["cancelled"], ["move the car"])
        manager.cancel(cancel_all=True)

    def test_refused_until_the_clock_has_synced(self):
        result = self.manager(synced=False).remind("15:30", "", "move the car")
        self.assertFalse(result["ok"])
        self.assertIn("clock", result["error"])

    def test_needs_a_message_and_has_a_limit(self):
        manager = self.manager(_Clock(local(2026, 10, 23, 14, 0)))
        self.assertFalse(manager.remind("15:30", "", "  ")["ok"])
        for _ in range(timers.MAX_REMINDERS):
            self.assertTrue(manager.remind("15:30", "", "stretch")["ok"])
        self.assertFalse(manager.remind("15:30", "", "stretch")["ok"])
        # Reminders do not use up the timer allowance.
        self.assertTrue(manager.start(60)["ok"])
        manager.cancel(cancel_all=True)

    def test_reminders_survive_a_restart(self):
        clock = _Clock(local(2026, 10, 23, 14, 0))
        self.manager(clock).remind("15:30", "", "move the car")
        saved = json.loads(self.path.read_text())["timers"]
        self.assertEqual(saved[0]["kind"], "reminder")
        self.assertEqual(saved[0]["message"], "move the car")

        restored = self.manager(clock)
        self.assertEqual(restored.restore(), 1)
        self.assertEqual(restored.snapshot()["running"][0]["message"], "move the car")
        restored.cancel(cancel_all=True)

    def test_a_reminder_missed_while_offline_is_reported_once(self):
        clock = _Clock(local(2026, 10, 23, 14, 0))
        self.save_entries(
            {
                "id": "3",
                "label": "call home",
                "deadline": local(2026, 10, 23, 9, 0),
                "kind": "reminder",
                "message": "call home",
            }
        )
        manager = self.manager(clock)
        self.assertEqual(manager.restore(), 0)
        time.sleep(0.1)
        self.assertEqual(self.finished, [])
        self.assertEqual(manager.take_missed_reminders(), [{"message": "call home", "due": "9:00 AM"}])
        self.assertEqual(manager.take_missed_reminders(), [])

    def test_a_timer_set_before_the_restore_keeps_its_own_id(self):
        clock = _Clock(local(2026, 10, 23, 14, 0))
        self.save_entries({"id": "1", "label": "bread", "deadline": clock.now + 600})
        manager = self.manager(clock)
        manager.start(300, "tea")  # set while restore waited for the clock
        saved = json.loads(self.path.read_text())["timers"]
        self.assertEqual(sorted(t["label"] for t in saved), ["bread", "tea"])
        self.assertEqual(manager.restore(), 2)
        labels = {t["id"]: t["label"] for t in manager.snapshot()["running"]}
        self.assertEqual(sorted(labels.values()), ["bread", "tea"])
        self.assertEqual(len(labels), 2)
        manager.cancel(cancel_all=True)

    def save_entries(self, *entries):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"timers": list(entries)}))


class _Room:
    def __init__(self, accepts=True):
        self.accepts = accepts
        self.alerts = []
        self.notes = []

    def play_alert(self, pcm):
        if self.accepts:
            self.alerts.append(pcm)
        return self.accepts

    def add_note(self, text):
        self.notes.append(text)
        return True


class _Speaker:
    opened = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.frames = 0
        self.aborted = False
        _Speaker.opened.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def write(self, frame):
        assert len(frame) == 960 * 2
        self.frames += 1
        time.sleep(0.002)

    def abort(self):
        self.aborted = True


def make_runtime():
    _Speaker.opened = []
    return types.SimpleNamespace(
        DEVICE=0,
        SPEAKER_RATE=48000,
        SPEAKER_FRAME=960,
        output_gain_scale=lambda: 1.0,
        sd=types.SimpleNamespace(RawOutputStream=_Speaker),
    )


class TimerAlarmTests(unittest.TestCase):
    def test_rings_the_speaker_while_atlas_sleeps(self):
        alarm = TimerAlarm(make_runtime(), ring_seconds=0.2)
        alarm.ring("tea")
        self.assertEqual(len(_Speaker.opened), 1)
        self.assertGreater(_Speaker.opened[0].frames, 70)  # at least one full chime + gap

        notes = alarm.wake_notes()
        self.assertIn("'tea'", notes[0])
        self.assertEqual(alarm.wake_notes(), [])

    def test_waking_atlas_stops_the_ringing_before_the_conversation_starts(self):
        alarm = TimerAlarm(make_runtime(), ring_seconds=30)
        ringer = threading.Thread(target=alarm.ring, args=("pasta",))
        ringer.start()
        self.assertTrue(wait_for(lambda: _Speaker.opened and _Speaker.opened[0].frames > 5))

        started = time.monotonic()
        alarm.conversation_started(_Room())
        self.assertLess(time.monotonic() - started, 0.5)
        ringer.join(timeout=1)
        self.assertFalse(ringer.is_alive())
        self.assertTrue(_Speaker.opened[0].aborted)
        self.assertIn("'pasta'", alarm.wake_notes()[0])

    def test_during_a_conversation_the_chime_goes_through_the_room(self):
        alarm = TimerAlarm(make_runtime(), ring_seconds=30)
        room = _Room()
        alarm.conversation_started(room)
        alarm.ring("laundry")

        self.assertEqual(_Speaker.opened, [])
        self.assertEqual(len(room.alerts), 1)
        self.assertIn("'laundry'", room.notes[0])
        self.assertEqual(alarm.wake_notes(), [])

    def test_a_closing_conversation_hands_the_ring_to_the_speaker(self):
        alarm = TimerAlarm(make_runtime(), ring_seconds=0.05)
        alarm.conversation_started(_Room(accepts=False))
        threading.Timer(0.2, alarm.conversation_ended, args=([],)).start()

        started = time.monotonic()
        alarm.ring("bread")
        waited = time.monotonic() - started
        # It waited for the conversation to release the speaker, not the full timeout.
        self.assertGreaterEqual(waited, 0.2)
        self.assertLess(waited, 1.5)
        self.assertEqual(len(_Speaker.opened), 1)
        self.assertIn("'bread'", alarm.wake_notes()[0])

    def test_a_new_conversation_after_a_closing_one_gets_the_alert(self):
        alarm = TimerAlarm(make_runtime(), ring_seconds=30)
        alarm.conversation_started(_Room(accepts=False))
        fresh = _Room()

        def next_wake():
            alarm.conversation_ended([])
            alarm.conversation_started(fresh)

        threading.Timer(0.1, next_wake).start()
        alarm.ring("soup")
        self.assertEqual(_Speaker.opened, [])
        self.assertEqual(len(fresh.alerts), 1)

    def test_after_the_conversation_ends_rings_use_the_speaker_again(self):
        alarm = TimerAlarm(make_runtime(), ring_seconds=0.05)
        room = _Room()
        alarm.conversation_started(room)
        alarm.conversation_ended([])
        alarm.ring("rice")
        self.assertEqual(room.alerts, [])
        self.assertEqual(len(_Speaker.opened), 1)

    def test_a_reminder_that_rang_while_asleep_is_told_at_the_next_wake(self):
        skipped = [0.0]
        alarm = TimerAlarm(
            make_runtime(), ring_seconds=0.05, clock=lambda: time.monotonic() + skipped[0]
        )
        alarm.ring("call home", reminder="call home")
        skipped[0] = 30 * 60  # long after a timer's note would have expired
        notes = alarm.wake_notes()
        self.assertEqual(len(notes), 1)
        self.assertIn("call home (due 30 minutes ago)", notes[0])
        self.assertEqual(alarm.wake_notes(), [])

    def test_during_a_conversation_the_model_is_asked_to_say_the_reminder(self):
        alarm = TimerAlarm(make_runtime(), ring_seconds=30)
        room = _Room()
        alarm.conversation_started(room)
        alarm.ring("call home", reminder="call home")
        self.assertEqual(len(room.alerts), 1)
        self.assertIn("call home", room.notes[0])
        self.assertIn("Tell the user", room.notes[0])

    def test_chime_follows_volume_without_clipping(self):
        quiet = np.abs(np.frombuffer(chime_pcm(48000, 0.5), dtype=np.int16)).max()
        normal = np.abs(np.frombuffer(chime_pcm(48000, 1.0), dtype=np.int16)).max()
        loudest = np.abs(np.frombuffer(chime_pcm(48000, 10.0), dtype=np.int16)).max()
        self.assertLess(quiet, normal)
        self.assertLess(normal, loudest)
        self.assertLess(loudest, 32767)


if __name__ == "__main__":
    unittest.main()
