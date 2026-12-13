import asyncio
import types
import unittest
from unittest.mock import patch

import conversation_runtime as runtime


def session_payload():
    captured = {}

    async def update(*, session):
        captured["session"] = session

    asyncio.run(runtime.configure_realtime(types.SimpleNamespace(session=types.SimpleNamespace(update=update))))
    return captured["session"]


class SessionTests(unittest.TestCase):
    def test_semantic_turn_detection_with_barge_in(self):
        audio_input = session_payload()["audio"]["input"]
        self.assertEqual(
            audio_input["turn_detection"],
            {
                "type": "semantic_vad",
                "eagerness": runtime.SEMANTIC_EAGERNESS,
                "create_response": True,
                "interrupt_response": True,
            },
        )
        self.assertEqual(audio_input["noise_reduction"], {"type": "far_field"})
        self.assertEqual(audio_input["transcription"]["model"], runtime.TRANSCRIPTION_MODEL)

    def test_session_offers_every_room_tool_once(self):
        names = [tool["name"] for tool in session_payload()["tools"]]
        self.assertEqual(
            names,
            [
                "remember_memory",
                "search_memory",
                "forget_memory",
                "web_search",
                "connected_data",
                "get_current_time",
                "apple_calendar",
                "apple_calendar_create",
                "set_volume",
                "set_timer",
                "set_reminder",
                "list_timers",
                "cancel_timer",
            ],
        )

    def test_prompt_asks_for_a_short_acknowledgement_before_slow_tools(self):
        instructions = session_payload()["instructions"]
        self.assertIn(runtime.SLOW_TOOL_ACKNOWLEDGEMENT, instructions)
        offered = {tool["name"] for tool in session_payload()["tools"]}
        self.assertTrue(set(runtime.SLOW_TOOLS) <= offered)
        for fast in ("remember_memory", "search_memory", "forget_memory", "get_current_time"):
            self.assertNotIn(fast, runtime.SLOW_TOOLS)

    def test_prompt_matches_calendar_access(self):
        instructions = session_payload()["instructions"]
        self.assertNotIn("Apple Calendar access is read-only", instructions)
        self.assertIn("create new ones", instructions)
        self.assertIn("apple_calendar_create only after an explicit user request", instructions)


class _Stream:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def write(self, data):
        pass


class _ToolCallConn:
    """Realtime connection that asks for the clock once, then stays quiet."""

    def __init__(self):
        self.sent = []

        async def create_item(item):
            self.sent.append(("item.create", item))

        async def create_response():
            self.sent.append(("response.create", None))

        async def append_audio(audio):
            pass

        self.conversation = types.SimpleNamespace(item=types.SimpleNamespace(create=create_item))
        self.response = types.SimpleNamespace(create=create_response)
        self.input_audio_buffer = types.SimpleNamespace(append=append_audio)

    def __aiter__(self):
        return self._script()

    async def _script(self):
        yield types.SimpleNamespace(type="response.created", response=types.SimpleNamespace(id="r1"))
        yield types.SimpleNamespace(
            type="response.function_call_arguments.done",
            name="get_current_time",
            arguments="{}",
            call_id="c1",
            response_id="r1",
        )
        yield types.SimpleNamespace(
            type="response.done", response=types.SimpleNamespace(id="r1", status="completed")
        )
        await asyncio.Event().wait()


class RealRuntimeSmokeTest(unittest.TestCase):
    def test_a_tool_call_runs_through_the_real_runtime(self):
        conn = _ToolCallConn()
        fake_audio = types.SimpleNamespace(RawInputStream=_Stream, RawOutputStream=_Stream)
        with patch.multiple(runtime, sd=fake_audio, NORMAL_IDLE_SECONDS=0.3):
            asyncio.run(runtime.run_conversation(types.SimpleNamespace(connection=conn), initial_audio=[]))

        self.assertEqual([kind for kind, _ in conn.sent], ["item.create", "response.create"])
        self.assertIn('"ok": true', conn.sent[0][1]["output"])



class _ScriptConn:
    def __init__(self, events):
        self.events = events
        self.sent = []

        async def create_item(item):
            self.sent.append(item)

        async def noop(*args, **kwargs):
            pass

        self.conversation = types.SimpleNamespace(item=types.SimpleNamespace(create=create_item))
        self.response = types.SimpleNamespace(create=noop)
        self.input_audio_buffer = types.SimpleNamespace(append=noop)

    def __aiter__(self):
        return self._script()

    async def _script(self):
        for event in self.events:
            yield event
        await asyncio.Event().wait()


class FollowUpAcrossWakesTest(unittest.TestCase):
    def test_second_wake_gets_the_first_exchange(self):
        def ev(kind, **fields):
            return types.SimpleNamespace(type=kind, **fields)

        first = _ScriptConn([
            ev("input_audio_buffer.committed", item_id="u1"),
            ev("response.created", response=types.SimpleNamespace(id="r1")),
            ev("response.output_item.added", item=types.SimpleNamespace(type="message", id="a1")),
            ev("response.output_audio_transcript.done", item_id="a1", transcript="Sunny, 72 degrees."),
            ev("response.done", response=types.SimpleNamespace(id="r1", status="completed")),
            ev("conversation.item.input_audio_transcription.completed", item_id="u1", transcript="Weather today?"),
        ])
        second = _ScriptConn([])
        fake_audio = types.SimpleNamespace(RawInputStream=_Stream, RawOutputStream=_Stream)
        with patch.multiple(runtime, sd=fake_audio, NORMAL_IDLE_SECONDS=0.3, RECENT_EXCHANGE=runtime.RecentExchange()):
            for conn in (first, second):
                asyncio.run(runtime.run_conversation(types.SimpleNamespace(connection=conn), initial_audio=[]))

        self.assertEqual(first.sent, [])
        note = second.sent[0]["content"][0]["text"]
        self.assertIn("User: Weather today?", note)
        self.assertIn("Atlas: Sunny, 72 degrees.", note)



class VolumeToolTests(unittest.TestCase):
    def test_set_volume_changes_the_speech_scale(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            setting = runtime.VolumeSetting(Path(tmp) / "room_settings.json", default_gain=runtime.DEFAULT_OUTPUT_GAIN)
            with patch.object(runtime, "VOLUME", setting):
                self.assertIn("level 5 of 10", runtime.build_instructions())
                self.assertEqual(runtime.execute_tool("set_volume", {"change": "up"})["level"], 6)
                self.assertGreater(runtime.output_gain_scale(), 1.0)
                self.assertIn("level 6 of 10", runtime.build_instructions())



class TimerToolTests(unittest.TestCase):
    def test_timer_tools_go_to_the_room_timers(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            timers = runtime.TimerManager(lambda label: None, path=Path(tmp) / "timers.json")
            with patch.object(runtime, "TIMERS", timers):
                started = runtime.execute_tool("set_timer", {"duration_seconds": 300, "label": "pasta"})
                self.assertTrue(started["ok"])
                self.assertEqual(runtime.execute_tool("list_timers", {})["running"][0]["label"], "pasta")
                self.assertEqual(runtime.execute_tool("cancel_timer", {})["cancelled"], ["pasta"])
        self.assertIn("set_timer", runtime.build_instructions())

    def test_a_ringing_timer_is_mentioned_at_the_next_wake(self):
        alarm = runtime.TimerAlarm(runtime, ring_seconds=0)
        alarm._unacknowledged.append(("tea", None, alarm._clock()))
        with patch.object(runtime, "ALARM", alarm), patch.object(runtime, "RECENT_EXCHANGE", runtime.RecentExchange()):
            notes = runtime.wake_notes()
        self.assertEqual(len(notes), 1)
        self.assertIn("'tea'", notes[0])

    def test_reminder_tool_goes_to_the_room_timers(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            timers = runtime.TimerManager(
                lambda label, reminder=None: None,
                path=Path(tmp) / "timers.json",
                clock_synced=lambda: True,
            )
            with patch.object(runtime, "TIMERS", timers):
                result = runtime.execute_tool(
                    "set_reminder", {"time": "23:59", "message": "take the bins out"}
                )
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["reminder"]["message"], "take the bins out")
                listed = runtime.execute_tool("list_timers", {})["running"]
                self.assertEqual(listed[0]["kind"], "reminder")
                self.assertEqual(runtime.execute_tool("cancel_timer", {"timer": "bins"})["ok"], True)
        self.assertIn("set_reminder", runtime.build_instructions())

    def test_reminders_missed_while_offline_are_told_once_at_the_next_wake(self):
        timers = runtime.TimerManager(lambda label: None, path=None)
        timers._missed_reminders.append({"message": "call the dentist", "due": "9:00 AM"})
        alarm = runtime.TimerAlarm(runtime, ring_seconds=0)
        with patch.object(runtime, "TIMERS", timers), patch.object(runtime, "ALARM", alarm), patch.object(
            runtime, "RECENT_EXCHANGE", runtime.RecentExchange()
        ):
            notes = runtime.wake_notes()
            self.assertEqual(len(notes), 1)
            self.assertIn("call the dentist (was due 9:00 AM)", notes[0])
            self.assertEqual(runtime.wake_notes(), [])

    def test_saved_timers_are_restored_only_after_the_clock_syncs(self):
        import threading

        synced = threading.Event()
        restored = threading.Event()
        timers = runtime.TimerManager(lambda label: None, path=None)
        with patch.object(runtime, "TIMERS", timers), patch.object(
            timers, "restore", side_effect=lambda: restored.set() or 0
        ):
            thread = runtime.restore_timers(wait_for_clock=lambda: synced.wait(5) or True)
            self.assertFalse(restored.wait(0.1))
            synced.set()
            thread.join(timeout=2)
        self.assertTrue(restored.is_set())


class CalendarToolTests(unittest.TestCase):
    def test_calendar_tools_go_to_the_core(self):
        event = {"title": "Dinner", "start": "2026-08-21T19:00:00-04:00"}
        with patch.object(runtime, "call_core", return_value={"ok": True, "created": True}) as call_core:
            self.assertTrue(runtime.execute_tool("apple_calendar_create", event)["ok"])
            runtime.execute_tool("apple_calendar", {"start": "a", "end": "b"})
        self.assertEqual(
            [call.args for call in call_core.call_args_list],
            [("apple_calendar_create", event), ("apple_calendar", {"start": "a", "end": "b"})],
        )

    def test_offline_core_gives_a_clear_answer(self):
        offline = {"ok": False, "core_unavailable": True}
        with patch.object(runtime, "call_core", return_value=offline):
            self.assertIn("cannot be changed", runtime.execute_tool("apple_calendar_create", {})["error"])
            self.assertIn("temporarily unavailable", runtime.execute_tool("apple_calendar", {})["error"])

    def test_other_tools_use_the_shared_tools(self):
        result = runtime.execute_tool("get_current_time", {})
        self.assertTrue(result["ok"])
        self.assertIn("iso", result)


if __name__ == "__main__":
    unittest.main()


class BrainSearchToolTests(unittest.TestCase):
    def test_search_brain_is_offered_only_when_arms_are_shared(self):
        import os

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ATLAS_BRAIN_ARMS", None)
            self.assertNotIn("search_brain", [tool["name"] for tool in session_payload()["tools"]])
            self.assertNotIn("search_brain", runtime.build_instructions())
            self.assertIsNone(runtime.preload_brain())
            refused = runtime.execute_tool("search_brain", {"query": "wake word"})
            self.assertFalse(refused["ok"])
            self.assertIn("isn't switched on", refused["error"])
        with patch.dict(os.environ, {"ATLAS_BRAIN_ARMS": "Builds, Fitness"}):
            tools = session_payload()["tools"]
            self.assertEqual(tools[-1]["name"], "search_brain")
            self.assertIn("builds, fitness", tools[-1]["parameters"]["properties"]["arm"]["description"])
            self.assertIn("search_brain", runtime.build_instructions())

    def test_search_brain_runs_on_the_room_device(self):
        import json
        import tempfile
        from pathlib import Path

        import brain_search

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "brain-index.json"
            path.write_text(json.dumps({
                "app": "second-brain-index", "version": 1, "owner": "Test", "built": 0,
                "notes": [{"title": "Wake word tuning", "path": "Builds/Wake.md", "folder": "Builds", "tags": [],
                           "created": 1_785_000_000_000, "updated": 1_786_000_000_000}],
                "passages": [{"note": 0, "section": 0, "heading": "Lower the threshold", "text": "Use 0.15 and re-arm faster."}],
            }), encoding="utf-8")
            with patch.object(runtime, "BRAIN", brain_search.BrainIndex(path)), \
                    patch.dict("os.environ", {"ATLAS_BRAIN_ARMS": "Builds"}), \
                    patch.object(runtime, "call_core", side_effect=AssertionError("search_brain must not call the core")):
                found = runtime.execute_tool("search_brain", {"query": "threshold", "arm": "Builds"})
                self.assertIn("search_brain", runtime.build_instructions())
        self.assertTrue(found["ok"])
        self.assertEqual(found["results"][0]["section"], "Lower the threshold")
        self.assertEqual(brain_search.SEARCH_BRAIN_TOOL["parameters"]["required"], ["query"])
