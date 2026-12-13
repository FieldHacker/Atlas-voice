import sounddevice as sd
import numpy as np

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
        dtype="int16"
    )

    sd.wait()

    print("Recording complete")
    return audio


def play(audio):
    sd.play(
        audio,
        samplerate=SAMPLE_RATE
    )

    sd.wait()


if __name__ == "__main__":
    list_devices()
    audio = record(5)
    play(audio)
