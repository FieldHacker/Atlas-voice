import asyncio
import base64
import time
import types
import unittest

import conversation_behavior as behavior
import duplex_runtime


def ev(event_type, **fields):
    return types.SimpleNamespace(type=event_type, **fields)


def done_event(status="completed"):
    return ev("response.done", response=types.SimpleNamespace(status=status))


class _Stream:
    """Stands in for sounddevice streams so tests never touch the room device."""

    def __init__(self, *args, **kwargs):
        self.written = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def write(self, data):
        self.written.append(data)


def make_runtime(**overrides):
    runtime = types.SimpleNamespace(
        DEVICE=0,
        MIC_RATE=16000,
        MIC_FRAME=320,
        SPEAKER_RATE=48000,
        SPEAKER_FRAME=960,
        NORMAL_IDLE_SECONDS=0.3,
        QUESTION_IDLE_SECONDS=0.3,
        CONTINUE_IDLE_SECONDS=0.3,
        TERMINAL_IDLE_SECONDS=0.3,
        BUSY_IDLE_LIMIT_SECONDS=5.0,
        ECHO_GUARD_SECONDS=0.2,
        DEFAULT_OUTPUT_GAIN=0.78,
        MIN_OUTPUT_GAIN=0.28,
        MAX_OUTPUT_GAIN=1.0,
        AdaptiveVolume=behavior.AdaptiveVolume,
        apply_pcm16_gain=behavior.apply_pcm16_gain,
        pcm16_dbfs=behavior.pcm16_dbfs,
        idle_timeout_for_context=behavior.idle_timeout_for_context,
        sd=types.SimpleNamespace(RawInputStream=_Stream, RawOutputStream=_Stream),
        base=types.SimpleNamespace(resample_pcm16=lambda data, up, down: data),
        execute_tool=lambda name, arguments: {"ok": True},
        wake_notes=lambda: [],
        conversation_started=lambda room: None,
        output_gain_scale=lambda: 1.0,
        conversation_ended=lambda turns: None,
    )
    for name, value in overrides.items():
        setattr(runtime, name, value)
    return runtime


class _Conn:
    """Scripted Realtime connection that records what the runtime sends."""

    def __init__(self, events):
        self._events = events
        self.sent = []
        self.sent_at = {}
        self.consumed_at = {}

        def record(kind, payload):
            self.sent.append((kind, payload))
            self.sent_at.setdefault(kind, time.monotonic())

        async def create_item(item):
            record("item.create", item)

        async def create_response():
            record("response.create", None)

        async def cancel_response():
            record("response.cancel", None)

        async def append_audio(audio):
            self.sent.append(("audio", audio))

        self.conversation = types.SimpleNamespace(
            item=types.SimpleNamespace(create=create_item)
        )
        self.response = types.SimpleNamespace(
            create=create_response, cancel=cancel_response
        )
        self.input_audio_buffer = types.SimpleNamespace(append=append_audio)

    def __aiter__(self):
        return self._script()

    async def _script(self):
        for event in self._events:
            if isinstance(event, (int, float)):
                await asyncio.sleep(event)  # a pause between server events
                continue
            # When the runtime asks for an event is when it finished the last one.
            self.consumed_at.setdefault(event.type, time.monotonic())
            yield event
        # Stay connected; the runtime's idle watcher decides when to stop.
        await asyncio.Event().wait()

    def kinds(self):
        return [kind for kind, _ in self.sent if kind != "audio"]


def converse(runtime, conn):
    """Run one conversation; returns how long it lasted (not counting tool threads)."""
    warm = types.SimpleNamespace(connection=conn)

    async def timed():
        started = time.monotonic()
        await duplex_runtime.run_conversation(runtime, warm, initial_audio=[])
        return time.monotonic() - started

    return asyncio.run(timed())


def created(response_id):
    return ev("response.created", response=types.SimpleNamespace(id=response_id, status="in_progress"))


def finished(response_id, status="completed"):
    return ev("response.done", response=types.SimpleNamespace(id=response_id, status=status))


def call(name, response_id, call_id, arguments="{}"):
    return ev(
        "response.function_call_arguments.done",
        name=name,
        arguments=arguments,
        call_id=call_id,
        response_id=response_id,
    )


class DuplexToolCallTests(unittest.TestCase):
    def test_slow_tool_call_outlasts_listen_window(self):
        def slow_tool(name, arguments):
            time.sleep(0.8)  # longer than the 0.3 s listen window
            return {"ok": True, "answer": 42}

        runtime = make_runtime(execute_tool=slow_tool)
        conn = _Conn([
            ev("response.created"),
            ev(
                "response.function_call_arguments.done",
                name="web_search",
                arguments='{"query": "weather"}',
                call_id="call_1",
            ),
            done_event(),
        ])
        converse(runtime, conn)

        self.assertEqual(conn.kinds(), ["item.create", "response.create"])
        output = conn.sent[0][1]
        self.assertEqual(output["call_id"], "call_1")
        self.assertIn("42", output["output"])

    def test_one_response_follows_several_function_calls(self):
        runtime = make_runtime()
        conn = _Conn([
            ev("response.created"),
            ev("response.function_call_arguments.done", name="a", arguments="{}", call_id="1"),
            ev("response.function_call_arguments.done", name="b", arguments="{}", call_id="2"),
            done_event(),
        ])
        converse(runtime, conn)
        self.assertEqual(conn.kinds(), ["item.create", "item.create", "response.create"])

    def test_cancelled_response_does_not_request_another(self):
        runtime = make_runtime()
        conn = _Conn([
            ev("response.created"),
            ev("response.function_call_arguments.done", name="a", arguments="{}", call_id="1"),
            done_event("cancelled"),
        ])
        converse(runtime, conn)
        self.assertEqual(conn.kinds(), ["item.create"])

    def test_tool_exception_is_reported_to_the_model(self):
        def broken_tool(name, arguments):
            raise ValueError("bad limit")

        runtime = make_runtime(execute_tool=broken_tool)
        conn = _Conn([
            ev("response.created"),
            ev("response.function_call_arguments.done", name="search_memory", arguments="{}", call_id="1"),
            done_event(),
        ])
        converse(runtime, conn)
        self.assertEqual(conn.kinds(), ["item.create", "response.create"])
        self.assertIn('"ok": false', conn.sent[0][1]["output"])

    def test_stalled_response_is_capped(self):
        runtime = make_runtime(BUSY_IDLE_LIMIT_SECONDS=0.8)
        conn = _Conn([ev("response.created")])
        elapsed = converse(runtime, conn)
        self.assertGreaterEqual(elapsed, 0.8)
        self.assertLess(elapsed, 3.0)


class ToolsOffTheReceiveLoopTests(unittest.TestCase):
    """While a tool runs, Atlas must still hear the user ("never mind")."""

    def test_user_speech_is_handled_while_a_tool_runs(self):
        def slow_tool(name, arguments):
            time.sleep(2.0)
            return {"ok": True}

        runtime = make_runtime(execute_tool=slow_tool)
        conn = _Conn([
            created("r1"),
            call("web_search", "r1", "c1"),
            finished("r1"),
            0.1,
            ev("input_audio_buffer.speech_started"),  # "never mind"
            0.1,
            ev("input_audio_buffer.speech_stopped"),
            created("r2"),  # the server's reply to the new turn
            finished("r2"),
        ])
        lasted = converse(runtime, conn)

        heard_after = conn.consumed_at["input_audio_buffer.speech_started"] - conn.consumed_at["response.function_call_arguments.done"]
        self.assertLess(heard_after, 0.5)
        # The user moved on: the stale result is not read out, and the tool
        # no longer holds the conversation open.
        self.assertNotIn("response.create", conn.kinds())
        self.assertLess(lasted, 1.5)

    def test_result_that_lands_mid_sentence_is_not_answered_over_the_user(self):
        def tool(name, arguments):
            time.sleep(0.2)
            return {"ok": True, "answer": "sunny"}

        runtime = make_runtime(execute_tool=tool)
        conn = _Conn([
            created("r1"),
            call("web_search", "r1", "c1"),
            finished("r1"),
            ev("input_audio_buffer.speech_started"),
            0.6,  # the tool finishes while the user is still talking
            ev("input_audio_buffer.speech_stopped"),
            created("r2"),
            finished("r2"),
        ])
        converse(runtime, conn)
        self.assertEqual(conn.kinds(), ["item.create"])  # result delivered, not spoken over them
        self.assertIn("sunny", conn.sent[0][1]["output"])

    def test_answer_waits_for_the_calling_response_to_finish(self):
        runtime = make_runtime(execute_tool=lambda name, arguments: {"ok": True})
        conn = _Conn([
            created("r1"),
            call("get_current_time", "r1", "c1"),
            0.3,  # the instant tool is done long before the response is
            finished("r1"),
        ])
        converse(runtime, conn)
        self.assertEqual(conn.kinds(), ["item.create", "response.create"])
        self.assertGreaterEqual(conn.sent_at["response.create"], conn.consumed_at["response.done"])

    def test_new_question_does_not_wait_behind_an_abandoned_tool(self):
        def tool(name, arguments):
            if name == "web_search":
                time.sleep(2.0)
            return {"ok": True, "tool": name}

        runtime = make_runtime(execute_tool=tool)
        conn = _Conn([
            created("r1"),
            call("web_search", "r1", "c1"),
            finished("r1"),
            ev("input_audio_buffer.speech_started"),  # "never mind, what time is it?"
            ev("input_audio_buffer.speech_stopped"),
            created("r2"),
            call("get_current_time", "r2", "c2"),
            finished("r2"),
        ])
        converse(runtime, conn)

        outputs = [item["call_id"] for kind, item in conn.sent if kind == "item.create"]
        self.assertEqual(outputs[0], "c2")
        answered_after = conn.sent_at["response.create"] - conn.consumed_at["response.function_call_arguments.done"]
        self.assertLess(answered_after, 0.5)
        self.assertEqual(conn.kinds().count("response.create"), 1)  # only the new question is answered

    def test_spoken_acknowledgement_then_tool_still_gets_an_answer(self):
        def tool(name, arguments):
            time.sleep(0.3)
            return {"ok": True, "answer": "sunny"}

        runtime = make_runtime(execute_tool=tool)
        conn = _Conn([
            created("r1"),
            ev("response.output_audio.delta", delta=base64.b64encode(b"\x00\x10" * 960).decode()),  # "Let me check."
            ev("response.output_audio.done"),
            call("web_search", "r1", "c1"),
            finished("r1"),
        ])
        converse(runtime, conn)
        self.assertEqual(conn.kinds(), ["item.create", "response.create"])

    def test_calls_from_one_response_run_in_order(self):
        order = []

        def tool(name, arguments):
            if name == "first":
                time.sleep(0.3)
            order.append(name)
            return {"ok": True, "tool": name}

        runtime = make_runtime(execute_tool=tool)
        conn = _Conn([
            created("r1"),
            call("first", "r1", "c1"),
            call("second", "r1", "c2"),
            finished("r1"),
        ])
        converse(runtime, conn)
        self.assertEqual(order, ["first", "second"])
        outputs = [item["call_id"] for kind, item in conn.sent if kind == "item.create"]
        self.assertEqual(outputs, ["c1", "c2"])
        self.assertEqual(conn.kinds()[-1], "response.create")




class VolumeScaleTests(unittest.TestCase):
    def test_speech_gain_follows_the_volume_level(self):
        import numpy as np

        runtime = make_runtime(output_gain_scale=lambda: 0.5)
        speaker = []

        class Speaker(_Stream):
            def write(self, data):
                speaker.append(data)

        runtime.sd = types.SimpleNamespace(RawInputStream=_Stream, RawOutputStream=Speaker)
        conn = _Conn([
            created("r1"),
            ev("response.output_audio.delta", delta=base64.b64encode(np.full(960, 10000, dtype=np.int16).tobytes()).decode()),
            ev("response.output_audio.done"),
            finished("r1"),
        ])
        converse(runtime, conn)
        played = np.frombuffer(speaker[0], dtype=np.int16)
        self.assertAlmostEqual(int(played[0]), int(10000 * runtime.DEFAULT_OUTPUT_GAIN * 0.5), delta=1)



class RoomHandleTests(unittest.TestCase):
    """The runtime reaches a live conversation through the room handle (timers)."""

    def test_room_is_handed_over_before_the_speaker_opens(self):
        seen = []
        opened = []

        class Recording(_Stream):
            def __init__(self, *args, **kwargs):
                opened.append(self)

        runtime = make_runtime(
            conversation_started=lambda room: seen.append((room, len(opened))),
            sd=types.SimpleNamespace(RawInputStream=Recording, RawOutputStream=Recording),
        )
        converse(runtime, _Conn([]))
        room, streams_open = seen[0]
        self.assertEqual(streams_open, 0)
        self.assertTrue(room.closed)
        self.assertFalse(room.play_alert(b"\x00\x00"))

    def test_alerts_play_even_while_a_reply_is_discarded(self):
        rooms = []
        speaker = []

        class Speaker(_Stream):
            def write(self, data):
                speaker.append(data)

        runtime = make_runtime(
            conversation_started=rooms.append,
            sd=types.SimpleNamespace(RawInputStream=_Stream, RawOutputStream=Speaker),
        )
        alert = b"\x10\x00" * 960

        class Conn(_Conn):
            async def _script(self):
                yield created("r1")
                yield ev("response.output_audio.delta", delta=base64.b64encode(b"\x00\x20" * 960).decode())
                yield ev("input_audio_buffer.speech_started")  # barge-in: discard the reply
                rooms[0].play_alert(alert)
                rooms[0].add_note("The 'pasta' timer just finished.")
                await asyncio.sleep(0.1)
                yield ev("input_audio_buffer.speech_stopped")
                await asyncio.Event().wait()

        conn = Conn([])
        converse(runtime, conn)
        self.assertTrue(alert in speaker, "alert frame was not played")
        notes = [item for kind, item in conn.sent if kind == "item.create"]
        self.assertEqual(notes[0]["role"], "system")
        self.assertIn("pasta", notes[0]["content"][0]["text"])


class FollowUpContextTests(unittest.TestCase):
    def test_wake_notes_reach_the_model_before_buffered_speech(self):
        runtime = make_runtime(wake_notes=lambda: ["The user last asked about rain."])
        conn = _Conn([])
        warm = types.SimpleNamespace(connection=conn)
        asyncio.run(duplex_runtime.run_conversation(runtime, warm, initial_audio=[b"\x01\x00" * 320]))

        kind, item = conn.sent[0]
        self.assertEqual(kind, "item.create")
        self.assertEqual(item["role"], "system")
        self.assertIn("rain", item["content"][0]["text"])
        self.assertEqual(conn.sent[1][0], "audio")

    def test_no_note_when_there_is_nothing_to_carry(self):
        runtime = make_runtime()
        conn = _Conn([])
        converse(runtime, conn)
        self.assertEqual(conn.kinds(), [])

    def test_turns_are_reported_in_conversation_order(self):
        reported = []
        runtime = make_runtime(conversation_ended=reported.append)
        conn = _Conn([
            ev("input_audio_buffer.committed", item_id="user_1"),
            created("r1"),
            ev("response.output_item.added", item=types.SimpleNamespace(type="message", id="atlas_1")),
            ev("response.output_audio_transcript.done", item_id="atlas_1", transcript="It's 7 PM."),
            finished("r1"),
            # User transcription can finish after Atlas has already answered.
            ev("conversation.item.input_audio_transcription.completed", item_id="user_1", transcript="What time is it?"),
        ])
        converse(runtime, conn)
        self.assertEqual(reported, [[("user", "What time is it?"), ("assistant", "It's 7 PM.")]])

    def test_turns_are_reported_even_when_the_audio_device_fails(self):
        reported = []

        class Broken:
            def __init__(self, *args, **kwargs):
                raise OSError("device unavailable")

        runtime = make_runtime(
            conversation_ended=reported.append,
            sd=types.SimpleNamespace(RawInputStream=Broken, RawOutputStream=Broken),
        )
        with self.assertRaises(OSError):
            converse(runtime, _Conn([]))
        self.assertEqual(reported, [[]])


if __name__ == "__main__":
    unittest.main()
