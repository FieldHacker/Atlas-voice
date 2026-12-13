import asyncio
from collections import deque
import os
import time

import sounddevice as sd
from openwakeword.model import Model

import conversation_runtime as conversation


SAMPLE_RATE = 16000
CHANNELS = 1
DEVICE = conversation.DEVICE  # ATLAS_AUDIO_DEVICE
CHUNK = 1280

# Room-friendly defaults. Environment variables remain authoritative so the
# wake model can be tuned without editing code.
THRESHOLD = float(os.getenv("ATLAS_WAKE_THRESHOLD", "0.18"))
REARM_SECONDS = float(os.getenv("ATLAS_WAKE_REARM_SECONDS", "0.25"))
HANDOFF_CHUNKS = max(1, int(os.getenv("ATLAS_WAKE_HANDOFF_CHUNKS", "2")))

MODEL_PATH = os.getenv(
    "ATLAS_WAKE_MODEL",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "hey_atlas.onnx"),
)


def wait_for_wake(model):
    print(
        f"Listening for 'Hey Atlas'... threshold={THRESHOLD:.2f} rearm={REARM_SECONDS:.2f}s",
        flush=True,
    )

    ignore_until = time.monotonic() + REARM_SECONDS
    handoff = deque(maxlen=HANDOFF_CHUNKS)

    with sd.InputStream(
        device=DEVICE,
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=CHUNK,
    ) as stream:
        while True:
            audio, overflowed = stream.read(CHUNK)
            del overflowed

            # Keep a very short local pre-roll. This audio never leaves the Pi
            # while Atlas sleeps; only the frames surrounding an actual wake are
            # handed to the active Realtime conversation.
            handoff.append(bytes(audio))

            prediction = model.predict(audio.flatten())
            score = float(prediction.get("hey_atlas", 0.0))

            if score >= THRESHOLD and time.monotonic() >= ignore_until:
                wake_time = time.perf_counter()
                initial_audio = list(handoff)
                print(
                    f"[+0.000s] HEY ATLAS DETECTED! score={score:.3f} "
                    f"handoff={len(initial_audio) * CHUNK / SAMPLE_RATE:.2f}s",
                    flush=True,
                )
                return wake_time, initial_audio


class Standby:
    """Track the warm session's pending rotation and whether it is in use."""

    def __init__(self, warm):
        self.warm = warm
        self.ready_task = None
        self.in_conversation = False

    def rotate(self):
        # A conversation awaits ready_task before taking warm.connection, so a
        # wake during a scheduled refresh picks up the new session rather than
        # the one the refresh is about to close.
        self.ready_task = asyncio.create_task(self.warm.rotate())
        return self.ready_task


async def refresh_standby_session(standby):
    while True:
        await asyncio.sleep(conversation.WARM_REFRESH_SECONDS)
        if standby.in_conversation:
            # Rotating now would close the socket the conversation is using,
            # and the post-conversation rotation replaces it anyway.
            continue
        try:
            await standby.rotate()
        except Exception as exc:
            print(
                f"[standby] Scheduled refresh failed: {exc}",
                flush=True,
            )


_background_tasks = set()


def sync_offline_memory():
    """Send memory changes saved while the core was offline, off the wake path."""

    async def sync():
        try:
            await asyncio.to_thread(conversation.replay_pending_memory)
        except Exception as exc:
            print(f"[memory] Offline sync warning: {exc}", flush=True)

    task = asyncio.create_task(sync())
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


async def run():
    print("Loading Hey Atlas model...", flush=True)

    model = Model(wakeword_model_paths=[MODEL_PATH])
    print("Hey Atlas model loaded.", flush=True)

    # Import the temporary room-only JSON memory into the shared indexed core.
    # If the core is offline this defers and resumes on the next restart.
    try:
        await asyncio.to_thread(conversation.migrate_legacy_memory)
    except Exception as exc:
        print(f"[memory] Startup migration warning: {exc}", flush=True)
    sync_offline_memory()
    try:
        conversation.restore_timers()
    except Exception as exc:
        print(f"[timers] Restore warning: {exc}", flush=True)
    try:
        conversation.preload_brain()
    except Exception as exc:
        print(f"[brain] Preload warning: {exc}", flush=True)

    warm = conversation.WarmRealtime()
    standby = Standby(warm)

    # Start connecting before the first wake phrase. The local wake listener
    # runs at the same time and continues sending no microphone audio to OpenAI.
    standby.rotate()
    refresh_task = asyncio.create_task(refresh_standby_session(standby))

    try:
        while True:
            # openWakeWord owns the microphone while Atlas sleeps. Run the
            # blocking detector off the asyncio loop so the warm socket can
            # maintain its connection in parallel.
            wake_time, initial_audio = await asyncio.to_thread(
                wait_for_wake,
                model,
            )

            standby.in_conversation = True
            try:
                await conversation.run_conversation(
                    warm,
                    wake_time=wake_time,
                    ready_task=standby.ready_task,
                    initial_audio=initial_audio,
                )
            except Exception as exc:
                print(
                    f"Conversation failed: {exc}",
                    flush=True,
                )
            finally:
                standby.in_conversation = False

            sync_offline_memory()

            # Prepare a brand-new empty-context session immediately while the
            # local wake-word listener resumes. This hides the network handshake
            # in idle time instead of making the user wait after saying Atlas.
            standby.rotate()

    finally:
        refresh_task.cancel()
        standby.ready_task.cancel()

        await asyncio.gather(
            refresh_task,
            standby.ready_task,
            return_exceptions=True,
        )
        await warm.close()


def main():
    asyncio.run(run())


if __name__ == "__main__":
    main()
