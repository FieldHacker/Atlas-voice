"""The full-duplex conversation loop for Atlas room.

The Realtime receive loop must never block on physical speaker playback or on
tool calls. Audio is split into 20 ms frames and played by a separate worker,
and tools run in their own tasks, so server VAD events, function calls,
websocket pings, and cancellation events continue to be handled while Atlas is
speaking or working.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import time

from conversation_behavior import TurnLog

LOCAL_BARGE_CALIBRATION_SECONDS = 0.45
LOCAL_BARGE_MARGIN_DB = 8.0
LOCAL_BARGE_MIN_DBFS = -42.0
LOCAL_BARGE_FRAMES = 5  # about 100 ms at 20 ms frames


class AlertFrame(bytes):
    """Speaker frame that still plays while an interrupted response is discarded."""


class ActiveRoom:
    """Thread-safe handle the runtime uses to reach a live conversation (timers)."""

    def __init__(self, loop, speaker_queue, note_queue, frame_bytes: int) -> None:
        self._loop = loop
        self._speaker_queue = speaker_queue
        self._note_queue = note_queue
        self._frame_bytes = frame_bytes
        self.closed = False

    def play_alert(self, pcm: bytes) -> bool:
        """Queue PCM16 at the speaker rate; False once the conversation is ending."""
        return self._call(self._enqueue_alert, pcm)

    def add_note(self, text: str) -> bool:
        """Tell the model something happened, without prompting a reply."""
        return self._call(self._note_queue.put_nowait, text)

    def close(self) -> None:
        self.closed = True

    def _call(self, func, arg) -> bool:
        if self.closed:
            return False
        try:
            self._loop.call_soon_threadsafe(func, arg)
        except RuntimeError:
            return False
        return True

    def _enqueue_alert(self, pcm: bytes) -> None:
        for offset in range(0, len(pcm), self._frame_bytes):
            frame = pcm[offset : offset + self._frame_bytes]
            frame += b"\x00" * (self._frame_bytes - len(frame))
            self._speaker_queue.put_nowait(AlertFrame(frame))


def system_note(text: str) -> dict:
    return {
        "type": "message",
        "role": "system",
        "content": [{"type": "input_text", "text": text}],
    }


@contextlib.contextmanager
def _report_turns(conversation, turn_log: TurnLog, room: ActiveRoom):
    """Hand the runtime this wake's transcript however the conversation ends."""
    try:
        yield
    finally:
        room.close()
        try:
            conversation.conversation_ended(turn_log.turns())
        except Exception as exc:
            print(f"[followup] Could not record this conversation: {exc}", flush=True)


async def run_conversation(
    conversation,
    warm,
    wake_time=None,
    ready_task=None,
    initial_audio=None,
) -> None:
    """Run one wake's full-duplex conversation.

    `conversation` is the runtime module (conversation_runtime in production, a
    fake in tests) that provides the settings, audio streams and execute_tool.
    """
    if wake_time is None:
        wake_time = time.perf_counter()

    def log(message: str) -> None:
        elapsed = time.perf_counter() - wake_time
        print(f"[+{elapsed:7.3f}s] {message}", flush=True)

    log("Starting Atlas conversation")

    done = asyncio.Event()
    assistant_speaking = asyncio.Event()
    user_speaking = asyncio.Event()
    local_barge_event = asyncio.Event()
    mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=500)
    speaker_queue: asyncio.Queue[bytes | None] = asyncio.Queue()

    # Preserve the short local wake-word pre-roll. These are 16 kHz PCM16
    # frames captured around the actual wake detection and are only sent
    # after Atlas has explicitly awakened.
    for frame in initial_audio or []:
        if frame and not mic_queue.full():
            mic_queue.put_nowait(bytes(frame))

    last_activity = time.monotonic()
    last_speech_stop = None
    response_audio_started_at = None
    first_response_audio = True
    discard_response_audio = False
    last_user_transcript = ""
    last_assistant_transcript = ""
    current_idle_timeout = conversation.NORMAL_IDLE_SECONDS
    response_active = False
    response_count = 0
    latest_response_id = None
    response_numbers: dict[str, int] = {}
    # Function calls run off the receive loop, so barge-in and transcripts
    # are still handled while a tool works. Each response gets its own
    # worker: its calls run in order, and a new question never waits
    # behind a slow tool the user has already talked over.
    tool_queues: dict[str | None, asyncio.Queue] = {}
    tool_tasks: set[asyncio.Task] = set()
    # Per response that called tools: calls still running, whether (and
    # how) the response finished, and its number, used to tell whether a
    # newer response has already taken over from it.
    followups: dict[str | None, dict] = {}

    local_barge_frames = 0
    local_barge_pending = False
    assistant_echo_db: float | None = None

    volume = conversation.AdaptiveVolume(
        default_gain=conversation.DEFAULT_OUTPUT_GAIN,
        min_gain=conversation.MIN_OUTPUT_GAIN,
        max_gain=conversation.MAX_OUTPUT_GAIN,
    )

    def activity() -> None:
        nonlocal last_activity
        last_activity = time.monotonic()

    def recompute_idle_timeout() -> None:
        nonlocal current_idle_timeout
        current_idle_timeout = conversation.idle_timeout_for_context(
            last_user_transcript,
            last_assistant_transcript,
            normal_seconds=conversation.NORMAL_IDLE_SECONDS,
            question_seconds=conversation.QUESTION_IDLE_SECONDS,
            continue_seconds=conversation.CONTINUE_IDLE_SECONDS,
            terminal_seconds=conversation.TERMINAL_IDLE_SECONDS,
        )

    def clear_speaker_queue() -> int:
        cleared = 0
        while True:
            try:
                speaker_queue.get_nowait()
                cleared += 1
            except asyncio.QueueEmpty:
                return cleared

    loop = asyncio.get_running_loop()

    def enqueue_audio(data: bytes, level_db: float) -> None:
        nonlocal local_barge_frames
        nonlocal local_barge_pending
        nonlocal assistant_echo_db

        volume.observe(
            level_db,
            user_speaking=user_speaking.is_set(),
            assistant_speaking=assistant_speaking.is_set(),
        )

        # Server VAD is primary. This conservative local detector is a
        # fallback for conference-speaker/AEC paths where the server cannot
        # recognize user speech quickly enough while output is playing.
        if (
            assistant_speaking.is_set()
            and response_audio_started_at is not None
            and not local_barge_pending
        ):
            elapsed = time.monotonic() - response_audio_started_at
            if elapsed >= conversation.ECHO_GUARD_SECONDS:
                if elapsed < LOCAL_BARGE_CALIBRATION_SECONDS:
                    if assistant_echo_db is None:
                        assistant_echo_db = level_db
                    else:
                        assistant_echo_db = 0.82 * assistant_echo_db + 0.18 * level_db
                elif assistant_echo_db is not None:
                    threshold = max(
                        LOCAL_BARGE_MIN_DBFS,
                        assistant_echo_db + LOCAL_BARGE_MARGIN_DB,
                        volume.noise_floor_db + 12.0,
                    )
                    if level_db >= threshold:
                        local_barge_frames += 1
                    else:
                        local_barge_frames = max(0, local_barge_frames - 1)
                        assistant_echo_db = 0.97 * assistant_echo_db + 0.03 * level_db

                    if local_barge_frames >= LOCAL_BARGE_FRAMES:
                        local_barge_pending = True
                        local_barge_event.set()

        if not mic_queue.full():
            mic_queue.put_nowait(data)

    def mic_callback(indata, frames, time_info, status) -> None:
        del frames, time_info, status
        data = bytes(indata)
        level_db = conversation.pcm16_dbfs(data)
        try:
            loop.call_soon_threadsafe(enqueue_audio, data, level_db)
        except RuntimeError:
            pass

    turn_log = TurnLog()
    note_queue: asyncio.Queue[str] = asyncio.Queue()
    room = ActiveRoom(loop, speaker_queue, note_queue, conversation.SPEAKER_FRAME * 2)

    # A ringing timer must release the speaker before this conversation opens
    # its own streams on the same device.
    try:
        await asyncio.to_thread(conversation.conversation_started, room)
    except Exception as exc:
        log(f"Conversation start warning: {type(exc).__name__}: {exc}")

    with _report_turns(conversation, turn_log, room), conversation.sd.RawInputStream(
        device=conversation.DEVICE,
        samplerate=conversation.MIC_RATE,
        channels=1,
        dtype="int16",
        blocksize=conversation.MIC_FRAME,
        callback=mic_callback,
    ) as mic, conversation.sd.RawOutputStream(
        device=conversation.DEVICE,
        samplerate=conversation.SPEAKER_RATE,
        channels=1,
        dtype="int16",
        blocksize=conversation.SPEAKER_FRAME,
    ) as speaker:
        del mic
        log("Mic capture started")

        if ready_task is not None:
            if not ready_task.done():
                log("Standby session is still warming; buffering local audio")
            await ready_task

        conn = warm.connection
        if conn is None:
            log("No standby session available; connecting now")
            conn = await warm.rotate()

        log("Warm Realtime session acquired")

        # Hand over wake context (the recent exchange, for follow-ups) before
        # any buffered speech, so the model reads it ahead of the request.
        try:
            notes = [note for note in conversation.wake_notes() if note]
            if notes:
                await conn.conversation.item.create(item=system_note("\n\n".join(notes)))
                log(f"Shared {len(notes)} wake note(s) with Atlas")
        except Exception as exc:
            log(f"Wake note warning: {type(exc).__name__}: {exc}")

        buffered_seconds = mic_queue.qsize() * conversation.MIC_FRAME / conversation.MIC_RATE
        log(f"Atlas conversation ready | buffered audio={buffered_seconds:.2f}s")

        async def send_mic() -> None:
            try:
                while not done.is_set():
                    data = await mic_queue.get()

                    if (
                        assistant_speaking.is_set()
                        and response_audio_started_at is not None
                        and time.monotonic() - response_audio_started_at
                        < conversation.ECHO_GUARD_SECONDS
                    ):
                        continue

                    audio_24k = conversation.base.resample_pcm16(data, 3, 2)
                    await conn.input_audio_buffer.append(
                        audio=base64.b64encode(audio_24k).decode("ascii")
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log(f"Realtime mic sender failed: {exc}")
                done.set()

        async def play_speaker() -> None:
            nonlocal response_audio_started_at
            nonlocal first_response_audio
            try:
                while not done.is_set():
                    frame = await speaker_queue.get()
                    if frame is None:
                        assistant_speaking.clear()
                        response_audio_started_at = None
                        first_response_audio = True
                        activity()
                        log("Atlas audio playback finished")
                        continue

                    if discard_response_audio and not isinstance(frame, AlertFrame):
                        continue

                    await asyncio.to_thread(speaker.write, frame)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log(f"Speaker playback failed: {exc}")
                done.set()

        async def local_barge_watch() -> None:
            nonlocal discard_response_audio
            nonlocal response_audio_started_at
            nonlocal local_barge_frames
            nonlocal local_barge_pending
            nonlocal assistant_echo_db

            while not done.is_set():
                await local_barge_event.wait()
                local_barge_event.clear()

                if assistant_speaking.is_set():
                    discard_response_audio = True
                    cleared = clear_speaker_queue()
                    assistant_speaking.clear()
                    response_audio_started_at = None
                    activity()
                    log(
                        "Local barge-in fallback; cancelling Atlas response "
                        f"and clearing {cleared} queued audio frames"
                    )
                    try:
                        await conn.response.cancel()
                    except Exception as exc:
                        log(f"Local response cancel warning: {type(exc).__name__}")

                local_barge_frames = 0
                local_barge_pending = False
                assistant_echo_db = None

        def superseded(entry: dict) -> bool:
            # A newer response (normally the reply to the user's next turn)
            # has started, so this one's tool results no longer need a
            # spoken answer of their own.
            return response_count > entry["number"]

        async def maybe_follow_up(response_id: str | None) -> None:
            entry = followups.get(response_id)
            if entry is None or entry["pending"] or not entry["done"]:
                return
            del followups[response_id]
            if entry["status"] == "cancelled":
                return
            if user_speaking.is_set() or superseded(entry):
                log("Tool results arrived after the user moved on; not answering them aloud")
                return
            # Only now, with the calling response finished and nothing newer
            # active, can a response.create not collide with another one.
            await conn.response.create()

        async def run_tools(response_id: str | None, queue: asyncio.Queue) -> None:
            while not queue.empty():
                name, call_id, arguments = queue.get_nowait()
                try:
                    result = await asyncio.to_thread(conversation.execute_tool, name, arguments)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log(f"Tool {name} failed: {type(exc).__name__}: {exc}")
                    result = {"ok": False, "error": f"The {name} tool failed unexpectedly."}
                activity()

                # The model always gets the result, even if the user moved on.
                try:
                    await conn.conversation.item.create(
                        item={
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": json.dumps(result),
                        }
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log(f"Tool output for {name} was not delivered: {type(exc).__name__}")

                entry = followups.get(response_id)
                if entry is not None:
                    entry["pending"] -= 1
                await maybe_follow_up(response_id)
            # No await between the empty check and this, so a call that
            # arrives later starts a fresh worker instead of being lost.
            tool_queues.pop(response_id, None)

        def queue_tool_call(response_id: str | None, name: str, call_id: str, arguments: dict) -> None:
            queue = tool_queues.get(response_id)
            if queue is None:
                queue = tool_queues[response_id] = asyncio.Queue()
                task = asyncio.create_task(run_tools(response_id, queue))
                tool_tasks.add(task)
                task.add_done_callback(tool_tasks.discard)
            queue.put_nowait((name, call_id, arguments))

        async def receive() -> None:
            nonlocal last_speech_stop
            nonlocal response_audio_started_at
            nonlocal first_response_audio
            nonlocal discard_response_audio
            nonlocal last_user_transcript
            nonlocal last_assistant_transcript
            nonlocal local_barge_frames
            nonlocal local_barge_pending
            nonlocal assistant_echo_db
            nonlocal response_active
            nonlocal response_count
            nonlocal latest_response_id

            try:
                async for event in conn:
                    if event.type == "response.created":
                        response_active = True
                        response_count += 1
                        latest_response_id = getattr(getattr(event, "response", None), "id", None)
                        if latest_response_id:
                            response_numbers[latest_response_id] = response_count
                        discard_response_audio = False
                        first_response_audio = True
                        local_barge_frames = 0
                        local_barge_pending = False
                        assistant_echo_db = None

                    # Record each user and Atlas item when created, so the
                    # transcripts (which can finish out of order) slot back
                    # into conversation order.
                    elif event.type == "input_audio_buffer.committed":
                        turn_log.item_added(getattr(event, "item_id", ""))

                    elif event.type == "response.output_item.added":
                        item = getattr(event, "item", None)
                        if getattr(item, "type", None) == "message":
                            turn_log.item_added(getattr(item, "id", ""))

                    elif event.type == "input_audio_buffer.speech_started":
                        activity()
                        user_speaking.set()
                        volume.begin_user_turn()

                        if assistant_speaking.is_set() or not speaker_queue.empty():
                            discard_response_audio = True
                            cleared = clear_speaker_queue()
                            assistant_speaking.clear()
                            response_audio_started_at = None
                            local_barge_frames = 0
                            local_barge_pending = False
                            assistant_echo_db = None
                            log(
                                "Barge-in detected; Atlas yielded immediately "
                                f"and cleared {cleared} queued audio frames"
                            )
                        else:
                            log("Server VAD: speech started")

                    elif event.type == "input_audio_buffer.speech_stopped":
                        activity()
                        user_speaking.clear()
                        last_speech_stop = time.perf_counter()
                        new_gain, speech_db = volume.finish_user_turn()
                        if speech_db is None:
                            log(
                                "Server VAD: speech stopped | "
                                f"output gain={new_gain:.2f}"
                            )
                        else:
                            log(
                                "Server VAD: speech stopped | "
                                f"speech={speech_db:.1f} dBFS | "
                                f"output gain={new_gain:.2f}"
                            )

                    elif event.type in (
                        "conversation.item.input_audio_transcription.completed",
                        "conversation.item.input_audio_transcription.done",
                    ):
                        transcript = str(
                            getattr(event, "transcript", "") or ""
                        ).strip()
                        if transcript:
                            last_user_transcript = transcript
                            turn_log.transcript(getattr(event, "item_id", ""), "user", transcript)
                            recompute_idle_timeout()
                            log(f"User transcript: {transcript}")

                    elif event.type == "response.function_call_arguments.done":
                        activity()
                        try:
                            arguments = json.loads(event.arguments or "{}")
                        except json.JSONDecodeError:
                            arguments = {}

                        log(f"Tool call: {event.name}")
                        response_id = getattr(event, "response_id", None) or latest_response_id
                        entry = followups.setdefault(
                            response_id,
                            {
                                "pending": 0,
                                "done": False,
                                "status": None,
                                "number": response_numbers.get(response_id, response_count),
                            },
                        )
                        entry["pending"] += 1
                        queue_tool_call(response_id, event.name, event.call_id, arguments)

                    elif event.type == "response.output_audio.delta":
                        activity()
                        if discard_response_audio:
                            continue

                        gain = volume.output_gain * conversation.output_gain_scale()
                        if first_response_audio:
                            first_response_audio = False
                            response_audio_started_at = time.monotonic()
                            if last_speech_stop is not None:
                                response_latency = time.perf_counter() - last_speech_stop
                                log(
                                    "First response audio | "
                                    f"VAD->response={response_latency:.3f}s | "
                                    f"gain={gain:.2f}"
                                )
                            else:
                                log(
                                    "First response audio | "
                                    f"gain={gain:.2f}"
                                )

                        assistant_speaking.set()
                        audio_24k = base64.b64decode(event.delta)
                        audio_48k = conversation.base.resample_pcm16(audio_24k, 2, 1)
                        audio_48k = conversation.apply_pcm16_gain(
                            audio_48k, gain
                        )

                        # Queue 20 ms frames so interruption has at most one
                        # currently-playing frame of unavoidable latency.
                        frame_bytes = conversation.SPEAKER_FRAME * 2
                        for offset in range(0, len(audio_48k), frame_bytes):
                            frame = audio_48k[offset : offset + frame_bytes]
                            if len(frame) < frame_bytes:
                                frame += b"\x00" * (frame_bytes - len(frame))
                            speaker_queue.put_nowait(frame)

                    elif event.type == "response.output_audio.done":
                        speaker_queue.put_nowait(None)
                        activity()
                        log("Atlas audio generation finished")

                    elif event.type == "response.output_audio_transcript.done":
                        transcript = str(
                            getattr(event, "transcript", "") or ""
                        ).strip()
                        if transcript:
                            last_assistant_transcript = transcript
                            turn_log.transcript(getattr(event, "item_id", ""), "assistant", transcript)
                            recompute_idle_timeout()
                            log(
                                f"Atlas transcript: {transcript} | "
                                f"listen window={current_idle_timeout:.1f}s"
                            )

                    elif event.type == "response.done":
                        response_active = False
                        activity()
                        response = getattr(event, "response", None)
                        status = getattr(response, "status", None)
                        if status == "cancelled":
                            log("Realtime response cancelled")
                        response_id = getattr(response, "id", None)
                        entry = followups.get(response_id)
                        if entry is not None:
                            # A cancelled response means the user barged in;
                            # their new turn gets its own response.
                            entry["done"] = True
                            entry["status"] = status
                            await maybe_follow_up(response_id)

                    elif event.type == "error":
                        log(f"Realtime ERROR: {event}")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log(f"Realtime receiver failed: {exc}")
                done.set()

        async def idle_watch() -> None:
            while not done.is_set():
                await asyncio.sleep(0.25)
                if (
                    assistant_speaking.is_set()
                    or user_speaking.is_set()
                    or not speaker_queue.empty()
                ):
                    continue

                quiet_for = time.monotonic() - last_activity
                waiting_on_tools = any(
                    entry["pending"] and not superseded(entry) for entry in followups.values()
                )
                if waiting_on_tools or response_active:
                    # A slow tool call or a model still composing its answer
                    # is not silence; only give up if it has stalled. A tool
                    # the user has talked over no longer holds the line.
                    if quiet_for > conversation.BUSY_IDLE_LIMIT_SECONDS:
                        log(
                            "Conversation stalled waiting on a tool or response; "
                            f"returning to wake word after {quiet_for:.1f}s"
                        )
                        done.set()
                elif quiet_for > current_idle_timeout:
                    log(
                        "Conversation context idle; returning to wake word "
                        f"after {current_idle_timeout:.1f}s"
                    )
                    done.set()

        async def deliver_notes() -> None:
            while not done.is_set():
                text = await note_queue.get()
                activity()
                try:
                    await conn.conversation.item.create(item=system_note(text))
                    log(f"Room note: {text}")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log(f"Room note warning: {type(exc).__name__}: {exc}")

        tasks = [
            asyncio.create_task(send_mic()),
            asyncio.create_task(play_speaker()),
            asyncio.create_task(local_barge_watch()),
            asyncio.create_task(receive()),
            asyncio.create_task(idle_watch()),
            asyncio.create_task(deliver_notes()),
        ]

        await done.wait()
        # Refuse new alerts now: the speaker task is about to stop, so a timer
        # finishing during teardown must ring on its own instead.
        room.close()
        # A tool thread still running finishes on its own; its result is dropped.
        tasks.extend(tool_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    log("Atlas conversation ended")
