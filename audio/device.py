import os

import sounddevice as sd

_setting = os.getenv("ATLAS_AUDIO_DEVICE", "").strip()
DEVICE = int(_setting) if _setting.isdigit() else (_setting or None)

SAMPLE_RATE = 16000
CHANNELS = 1


def list_devices():
    print(sd.query_devices())


def record(seconds=5):
    print("Recording...")
    
    audio = sd.rec(
        int(seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        device=DEVICE,
    )

    sd.wait()

    print("Recording complete")
    return audio


def play(audio):
    sd.play(
        audio,
        samplerate=SAMPLE_RATE,
        device=DEVICE,
    )

    sd.wait()


if __name__ == "__main__":
    list_devices()
    audio = record(5)
    play(audio)
